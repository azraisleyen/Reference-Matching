"""Bounded foreground checks for already eligible detections.

No detector, tracker, memory admission or additional geometry is hidden here.
"""

from time import perf_counter
import numpy as np
from ..proposals.boxes import iou
from .support import ReferenceAppearance, mask_bounds


class ObjectSupportGate:
    def __init__(self, config, features, segmenter, device="cpu", clock=perf_counter):
        self.config, self.features, self.segmenter = config, features, segmenter
        self.device, self.clock = device, clock
        self.appearance = None

    def sync(self):
        if self.device == "mps":
            import torch

            torch.mps.synchronize()
        elif self.device == "cuda":
            import torch

            torch.cuda.synchronize()

    def timed(self, function):
        self.sync()
        start = self.clock()
        value = function()
        self.sync()
        return value, (self.clock() - start) * 1000

    def prepare(self, reference, mask, warmup=False):
        self.appearance = ReferenceAppearance.from_mask(self.features.features(reference), mask)
        if warmup:
            try:
                self.segmenter.set_image(reference)
                self.segmenter.predict(box=mask_bounds(mask))
                self.sync()
            finally:
                self.segmenter.clear_image()

    def check(self, selected, crops, proposals, prepared, cancel=lambda: False):
        if self.appearance is None:
            raise RuntimeError("Prepare object support reference first")
        self.sync()
        start = self.clock()
        checks, used, seen = [], 0, set()
        for pair in selected:
            index = pair.pair.candidate_index
            if index in seen:
                continue
            seen.add(index)
            check = dict(candidate_index=index, status="not_checked")
            if cancel():
                check["status"] = "cancelled"
            elif used >= self.config.max_candidates:
                check["status"] = "candidate_budget_exhausted"
            elif (self.clock() - start) * 1000 >= self.config.max_extra_ms:
                check["status"] = "time_budget_exhausted"
            else:
                image = crops[index]
                a, b, _, _ = prepared[index][1]
                x1, y1, x2, y2 = proposals[index].bbox_xyxy
                box = (
                    max(0, x1 - a),
                    max(0, y1 - b),
                    min(image.shape[1], x2 - a),
                    min(image.shape[0], y2 - b),
                )
                before = getattr(self.features, "extraction_count", 0)
                features, feature_ms = self.timed(lambda: self.features.features(image))
                extra_features = getattr(self.features, "extraction_count", 0) - before
                used += 1
                try:
                    _, encode_ms = self.timed(lambda: self.segmenter.set_image(image))
                    masks, decode_ms = self.timed(lambda: self.segmenter.predict(box=box))
                    if (
                        not len(masks.quality_scores)
                        or not np.isfinite(masks.quality_scores).all()
                        or len(masks.masks) != len(masks.quality_scores)
                    ):
                        raise ValueError("Invalid mask alternatives")
                    # Fixed before validation: choose mask quality, not the most
                    # target-like fragment. Semantic scores must not select their own evidence.
                    selected_mask = int(np.argmax(masks.quality_scores))
                    support = self.appearance.score(features, masks.masks[selected_mask])
                    local_bbox = support.pop("suggested_bbox")
                    check.update(
                        support,
                        selected_mask=selected_mask,
                        mask_quality=float(masks.quality_scores[selected_mask]),
                        suggested_bbox_xyxy=None
                        if local_bbox is None
                        else [
                            local_bbox[0] + a,
                            local_bbox[1] + b,
                            local_bbox[2] + a,
                            local_bbox[3] + b,
                        ],
                        mask_box_agreement=iou(box, local_bbox) if local_bbox else 0.0,
                        spatial_ms=feature_ms,
                        spatial_model_calls=extra_features,
                        segmentation_encode_ms=encode_ms,
                        segmentation_decode_ms=decode_ms,
                        image_embedding_bytes=self.segmenter.image_embedding_bytes,
                    )
                finally:
                    self.segmenter.clear_image()
            checks.append(check)
        self.sync()
        return dict(
            mode=self.config.mode,
            keep_verified_on_budget=self.config.keep_verified_on_budget,
            candidates=checks,
            segmentation_calls=used,
            spatial_model_calls=sum(c.get("spatial_model_calls", 0) for c in checks),
            elapsed_ms=(self.clock() - start) * 1000,
            max_candidates=self.config.max_candidates,
            max_extra_ms=self.config.max_extra_ms,
        )

    def close(self):
        self.segmenter.clear_image()
        self.appearance = None


def apply_support_filter(eligible, result):
    if result["mode"] != "filter":
        return eligible
    statuses = {"supported"}
    if result.get("keep_verified_on_budget"):
        # These already passed identity and geometry. Preserve the original status
        # so the memory guard still rejects every unchecked candidate.
        statuses.update(("candidate_budget_exhausted", "time_budget_exhausted"))
    retained = {c["candidate_index"] for c in result["candidates"] if c["status"] in statuses}
    return [v for v in eligible if v.pair.candidate_index in retained]
