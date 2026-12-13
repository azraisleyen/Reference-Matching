"""One causal inference engine for CLI/UI and static/dynamic experiments."""

from dataclasses import asdict, replace
from collections.abc import Callable, Iterable
from .config import Config
from .tracking.controller import TrackController
from .core.interfaces import ProposalGenerator, FeatureEncoder, LocalMatcher, GeometricVerifier
from .outputs.recorder import Recorder
from time import perf_counter
from pathlib import Path
import numpy as np
from .core.errors import safe_error
from .core.types import FrameRecord, Prediction, ReferenceEntry, VerifiedPair
from .proposals.boxes import crop
from .matching.retrieval import retrieve
from .matching.orientation import rotate_crop, restore_matches
from .matching.scheduler import initial_pairs, retry_attempts
from .matching.dense import DenseVerificationBackend
from .decision.engine import choose, choose_all
from .decision.identity import identity_gate, dense_identity_gate, box_iou
from .core.types import Proposal, Detection
from .tracking.multiple import InstanceTracks
from .memory.instances import InstanceMemory
from .memory.dynamic import DynamicReferenceMemory
from .memory.policies import select_anchor_geometry
from .memory.static import StaticReferenceMemory
from .evaluation.profiler import Profiler
from .segmentation.masks import load_reference_mask, audit_geometry
from .segmentation.gate import ObjectSupportGate, apply_support_filter
from .outputs.recorder import file_hash


class Pipeline:
    def __init__(
        self,
        config: Config,
        proposals: ProposalGenerator,
        encoder: FeatureEncoder,
        matcher: LocalMatcher,
        verifier: GeometricVerifier,
        device: str = "cpu",
        object_segmenter=None,
    ) -> None:
        self.config = config
        self.proposals = proposals
        self.encoder = encoder
        self.matcher = matcher
        self.verifier = verifier
        self.device = device
        self.reference_mask = None
        self.object_segmenter = object_segmenter

    def verify_reference(self, matches, reference, candidate_shape):
        mask = self.reference_mask if reference.memory_id == "R0" else None
        return audit_geometry(
            matches, reference.crop_image.shape, candidate_shape, self.verifier, mask
        )

    def reference_view(self, image: np.ndarray) -> np.ndarray:
        box = self.config.reference.bbox_xyxy
        if box is None:
            return image
        a, b, c, d = box
        if c > image.shape[1] or d > image.shape[0]:
            raise ValueError("Reference box exceeds image bounds")
        return image[b:d, a:c].copy()

    def prepare_reference(self, image: np.ndarray) -> dict:
        prepare = getattr(self.proposals, "prepare_reference", None)
        return prepare(self.reference_view(image)) if prepare else {}

    def run(
        self,
        frames: Iterable[FrameRecord],
        reference_image: np.ndarray,
        reference_id: str,
        recorder: Recorder,
        cancel: Callable[[], bool] = lambda: False,
        progress: Callable[[dict], None] = lambda p: None,
    ) -> str:
        prepare_timer = perf_counter()
        recorder.manifest["proposal_reference_context"] = self.prepare_reference(reference_image)
        Profiler(self.device).sync()
        recorder.manifest.setdefault(
            "proposal_reference_prepare_ms", (perf_counter() - prepare_timer) * 1000
        )
        self.reference_mask = None
        if self.config.reference.mask_path:
            path = str(Path(self.config.reference.mask_path).expanduser().resolve())
            self.reference_mask = load_reference_mask(
                path, reference_image.shape, self.config.reference.bbox_xyxy
            )
            recorder.manifest["reference_mask"] = dict(
                path=path,
                sha256=file_hash(path),
                foreground_fraction=float(self.reference_mask.mean()),
                bytes=self.reference_mask.nbytes,
                geometry_policy="audit_only",
                object_support_mode=self.config.object_support.mode,
                memory_guard=self.config.memory.require_foreground_anchor,
            )
        reference_image = self.reference_view(reference_image)
        anchor_timer = perf_counter()
        anchor = ReferenceEntry(
            "R0",
            "anchor",
            None,
            None,
            None,
            reference_image,
            self.encoder.encode([reference_image])[0],
        )
        recorder.manifest["reference_encoding_ms"] = (perf_counter() - anchor_timer) * 1000
        memory_type = (
            DynamicReferenceMemory if self.config.mode == "dynamic" else StaticReferenceMemory
        )
        memory = memory_type(anchor, self.config.memory)
        multiple = self.config.detections.multiple
        instances = InstanceTracks(self.config.tracking) if multiple else None
        if multiple and self.config.mode == "dynamic":
            memory = InstanceMemory(memory)
        recorder.manifest["detection_schema_version"] = 2
        recorder.manifest["multiple_instances"] = multiple
        recorder.events(memory.drain_events())
        dense = (
            DenseVerificationBackend(
                self.encoder, self.config.patch_verification, self.config.geometry
            )
            if self.config.patch_verification.enabled
            else None
        )
        object_gate = None
        if self.config.object_support.mode in ("audit", "filter"):
            from .segmentation.edgetam import EdgeTamSegmenter

            timer = perf_counter()
            segmenter = self.object_segmenter or EdgeTamSegmenter(self.device)
            feature_provider = dense or DenseVerificationBackend(
                self.encoder, self.config.patch_verification, self.config.geometry
            )
            object_gate = ObjectSupportGate(
                self.config.object_support, feature_provider, segmenter, self.device
            )
            try:
                object_gate.prepare(reference_image, self.reference_mask, self.config.warmup)
                Profiler(self.device).sync()
            except Exception:
                object_gate.close()
                raise
            recorder.manifest["object_support"] = dict(
                model=getattr(segmenter, "provenance", {}),
                prepare_ms=(perf_counter() - timer) * 1000,
                selection="highest_mask_quality",
                decision="foreground_cosine > background_cosine",
                localization="diagnostic_only",
                config=self.config.object_support.model_dump(),
            )
        counts = {"FOUND": 0, "TRACKED": 0, "NOT_FOUND": 0, "ERROR": 0}
        track = (
            TrackController(self.config.tracking)
            if self.config.tracking.enabled and not multiple
            else None
        )
        try:
            for frame in frames:
                if cancel():
                    return "cancelled"
                profiler = Profiler(self.device)
                profiler.values["decode_ms"] = frame.decode_ms
                start = perf_counter()
                refs = memory.active(frame.frame_index)
                lookup = {r.memory_id: r for r in refs}
                prediction = Prediction(
                    frame.frame_index,
                    frame.source_frame_index,
                    frame.timestamp_sec,
                    frame.width,
                    frame.height,
                    "NOT_FOUND",
                    reference_id,
                    active_reference_count=len(refs),
                )
                entry = None
                anchor_cosine = None
                memory_updates = []
                active_ids = set()
                motion_estimates = []
                try:
                    propagated = False
                    estimate = None
                    track_embedding = None
                    if instances:
                        with profiler.measure("tracking_ms"):
                            motion_estimates = instances.predict(frame.image, frame.timestamp_sec)
                    if track:
                        with profiler.measure("tracking_ms"):
                            estimate = track.predict(frame.image, frame.timestamp_sec)
                            if estimate.reliable:
                                track_crop, _ = crop(
                                    frame.image, estimate.bbox, self.config.proposals.crop_padding
                                )
                                track_embedding = self.encoder.encode([track_crop])[0]
                                propagated, similarity = track.can_propagate(
                                    estimate, track_embedding, frame.timestamp_sec
                                )
                                prediction.tracking["appearance_cosine"] = similarity
                                # Complete independent consecutive identity checks before
                                # allowing propagation; tracking must not starve bank admission.
                                if self.config.tracking.mode == "verify":
                                    propagated = False
                                    prediction.tracking["verification_trigger"] = (
                                        "verify_each_frame"
                                    )
                                if memory.pending is not None:
                                    propagated = False
                                    prediction.tracking["verification_trigger"] = (
                                        "memory_confirmation"
                                    )
                            if propagated:
                                prediction.status = "TRACKED"
                                prediction.bbox_xyxy = estimate.bbox
                                prediction.decision_reason = (
                                    "temporal_propagation_not_identity_detection"
                                )
                    if track:
                        prediction.tracking["state_before_verification"] = track.state
                        prediction.tracking["verification_trigger"] = prediction.tracking.get(
                            "verification_trigger", track.last_reason
                        )
                    if not propagated:
                        with profiler.measure("proposal_ms"):
                            proposals = list(self.proposals.propose(frame.image))
                            if (
                                estimate
                                and estimate.reliable
                                and len(proposals) < self.config.proposals.max_proposals
                                and not any(
                                    box_iou(p.bbox_xyxy, estimate.bbox)
                                    >= self.config.tracking.proposal_duplicate_iou
                                    for p in proposals
                                )
                            ):
                                proposals.append(
                                    Proposal(
                                        max((p.proposal_id for p in proposals), default=-1) + 1,
                                        estimate.bbox,
                                        "temporal_motion_proposal",
                                    )
                                )
                            for motion in motion_estimates:
                                if len(proposals) >= self.config.proposals.max_proposals:
                                    break
                                if not any(
                                    box_iou(p.bbox_xyxy, motion.bbox)
                                    >= self.config.tracking.proposal_duplicate_iou
                                    for p in proposals
                                ):
                                    proposals.append(
                                        Proposal(
                                            max((p.proposal_id for p in proposals), default=-1) + 1,
                                            motion.bbox,
                                            "temporal_motion_proposal",
                                        )
                                    )
                            prepared = [
                                crop(frame.image, p.bbox_xyxy, self.config.proposals.crop_padding)
                                for p in proposals
                            ]
                            crops = [item[0] for item in prepared]
                            prediction.proposals = [
                                dict(candidate_index=i, **asdict(p), crop_bounds=prepared[i][1])
                                for i, p in enumerate(proposals)
                            ]
                            prediction.proposal_diagnostics = dict(
                                getattr(self.proposals, "last_diagnostics", {})
                            )
                        prediction.candidate_count = len(proposals)
                        verified = []
                        if crops:
                            with profiler.measure("dinov3_ms"):
                                embeddings = self.encoder.encode(crops)
                            if instances:
                                instances.associate(proposals, embeddings)
                            with profiler.measure("retrieval_ms"):
                                retrieval = retrieve(
                                    embeddings,
                                    refs,
                                    self.config.retrieval,
                                    diversify_candidates=multiple,
                                )
                                pairs = retrieval.pairs
                                prediction.retrieval_candidates = [
                                    asdict(pair) for pair in retrieval.candidate_best_matches
                                ]
                                if retrieval.candidate_best_matches:
                                    prediction.dino_cosine = retrieval.candidate_best_matches[
                                        0
                                    ].cosine
                            prediction.decision_reason = (
                                "no_visual_match" if not pairs else "geometry_rejected"
                            )

                            def admissible(item):
                                if (
                                    not item.geometry.accepted
                                    or item.pair.cosine < self.config.retrieval.detect_min_cosine
                                ):
                                    return False
                                if item.method == "dino_patch":
                                    return dense_identity_gate(
                                        item.pair, lookup[item.pair.memory_id], self.config.tracking
                                    )[0]
                                if instances and self.config.tracking.enabled:
                                    idx = item.pair.candidate_index
                                    return instances.identity(
                                        item.pair,
                                        proposals[idx],
                                        embeddings[idx],
                                        anchor,
                                        lookup[item.pair.memory_id],
                                    )[0]
                                if track is None:
                                    return True
                                idx = item.pair.candidate_index
                                return identity_gate(
                                    item.pair,
                                    proposals[idx],
                                    embeddings[idx],
                                    anchor,
                                    track,
                                    estimate,
                                    lookup[item.pair.memory_id],
                                )[0]

                            def needs_more():
                                accepted_indices = {
                                    v.pair.candidate_index for v in verified if admissible(v)
                                }
                                return (
                                    any(p.candidate_index not in accepted_indices for p in pairs)
                                    if multiple
                                    else not accepted_indices
                                )

                            first_pairs = initial_pairs(
                                pairs, self.config.retrieval, self.config.geometry
                            )
                            if multiple:
                                limit = max(
                                    len({p.candidate_index for p in pairs}),
                                    self.config.retrieval.max_geometry_pairs
                                    - self.config.geometry.reserved_rotation_calls,
                                )
                                first_pairs = pairs[:limit]
                            for pair in first_pairs:
                                ref = lookup[pair.memory_id]
                                with profiler.measure("efficientloftr_ms"):
                                    matches = self.matcher.match(
                                        ref.crop_image, crops[pair.candidate_index]
                                    )
                                with profiler.measure("ransac_ms"):
                                    evidence = self.verify_reference(
                                        matches, ref, crops[pair.candidate_index].shape
                                    )

                                verified.append(VerifiedPair(pair, evidence))
                            if dense is not None and needs_more():
                                # R0 evidence helps acquisition; bank views remain available.
                                dense_pairs = sorted(
                                    (
                                        p
                                        for p in pairs
                                        if p.cosine >= self.config.retrieval.detect_min_cosine
                                        and dense_identity_gate(
                                            p, lookup[p.memory_id], self.config.tracking
                                        )[0]
                                    ),
                                    key=lambda p: (p.memory_id != "R0", -p.cosine),
                                )
                                for pair in dense_pairs:
                                    if multiple and any(
                                        v.pair.candidate_index == pair.candidate_index
                                        and admissible(v)
                                        for v in verified
                                    ):
                                        continue
                                    if len(verified) >= self.config.retrieval.max_geometry_pairs:
                                        break
                                    with profiler.measure("dense_matching_ms"):
                                        evidence = dense.verify(
                                            lookup[pair.memory_id].crop_image,
                                            crops[pair.candidate_index],
                                            **(
                                                {"reference_mask": self.reference_mask}
                                                if pair.memory_id == "R0"
                                                and self.reference_mask is not None
                                                else {}
                                            ),
                                        )
                                    verified.append(
                                        VerifiedPair(pair, evidence, method="dino_patch")
                                    )
                                    if not needs_more():
                                        break
                            # Original candidate pairs have priority. Retries spend the SAME
                            # total LoFTR-call budget, not an additional per-pair budget.
                            if needs_more():
                                attempts = retry_attempts(verified, self.config.geometry)
                                seen_attempts = set()
                                for pair, degrees in attempts:
                                    key = (pair.candidate_index, pair.memory_id, degrees)
                                    if key in seen_attempts or (
                                        multiple
                                        and any(
                                            v.pair.candidate_index == pair.candidate_index
                                            and admissible(v)
                                            for v in verified
                                        )
                                    ):
                                        continue
                                    seen_attempts.add(key)
                                    if len(verified) >= self.config.retrieval.max_geometry_pairs:
                                        break
                                    ref = lookup[pair.memory_id]
                                    original = crops[pair.candidate_index]
                                    with profiler.measure("efficientloftr_ms"):
                                        rotated = rotate_crop(original, degrees)
                                        matches = restore_matches(
                                            self.matcher.match(ref.crop_image, rotated),
                                            original.shape,
                                            rotated.shape,
                                            degrees,
                                        )
                                    with profiler.measure("ransac_ms"):
                                        evidence = self.verify_reference(
                                            matches, ref, original.shape
                                        )
                                    verified.append(VerifiedPair(pair, evidence, degrees))
                                    if not needs_more():
                                        break
                        with profiler.measure("decision_ms"):
                            eligible = [
                                v
                                for v in verified
                                if v.method != "dino_patch"
                                or dense_identity_gate(
                                    v.pair, lookup[v.pair.memory_id], self.config.tracking
                                )[0]
                            ]
                            if track:
                                eligible = []
                                identity_evidence = []
                                for item in verified:
                                    if not item.geometry.accepted:
                                        continue
                                    idx = item.pair.candidate_index
                                    accepted, evidence = identity_gate(
                                        item.pair,
                                        proposals[idx],
                                        embeddings[idx],
                                        anchor,
                                        track,
                                        estimate,
                                        lookup[item.pair.memory_id],
                                    )
                                    if item.method == "dino_patch":
                                        accepted, dense_evidence = dense_identity_gate(
                                            item.pair,
                                            lookup[item.pair.memory_id],
                                            self.config.tracking,
                                        )
                                        evidence.update(dense_evidence)
                                    identity_evidence.append(evidence)
                                    if accepted:
                                        eligible.append(item)
                                prediction.tracking["identity_checks"] = identity_evidence
                            if instances:
                                eligible = [v for v in verified if admissible(v)]
                                identity_evidence = []
                                for item in verified:
                                    if not item.geometry.accepted:
                                        continue
                                    idx = item.pair.candidate_index
                                    if item.method == "dino_patch":
                                        _, evidence = dense_identity_gate(
                                            item.pair,
                                            lookup[item.pair.memory_id],
                                            self.config.tracking,
                                        )
                                    elif self.config.tracking.enabled:
                                        _, evidence = instances.identity(
                                            item.pair,
                                            proposals[idx],
                                            embeddings[idx],
                                            anchor,
                                            lookup[item.pair.memory_id],
                                        )
                                    else:
                                        evidence = dict(
                                            candidate_index=idx, support="geometry_only"
                                        )
                                    identity_evidence.append(
                                        dict(
                                            **evidence,
                                            method=item.method,
                                            associated_instance_id=instances.assignments.get(idx),
                                        )
                                    )
                                prediction.tracking["identity_checks"] = identity_evidence
                        if object_gate and eligible:
                            with profiler.measure("object_support_ms"):
                                provisional = choose_all(
                                    eligible,
                                    proposals,
                                    self.config.retrieval.detect_min_cosine,
                                    self.config.detections.nms_iou,
                                )
                                prediction.object_support = object_gate.check(
                                    provisional, crops, proposals, prepared, cancel
                                )
                                eligible = apply_support_filter(eligible, prediction.object_support)
                        with profiler.measure("decision_ms"):
                            winners = (
                                choose_all(
                                    eligible,
                                    proposals,
                                    self.config.retrieval.detect_min_cosine,
                                    self.config.detections.nms_iou,
                                )
                                if multiple
                                else []
                            )
                            prediction.detections = [
                                Detection(
                                    v.pair.candidate_index,
                                    proposals[v.pair.candidate_index].bbox_xyxy,
                                    v.pair.memory_id,
                                    v.pair.cosine,
                                    v.geometry,
                                    method=v.method,
                                )
                                for v in winners
                            ]
                            winner = choose(
                                eligible, proposals, self.config.retrieval.detect_min_cosine
                            )
                            prediction.verified_pairs = [asdict(v) for v in verified]
                            if verified:
                                strongest = verified[0]
                                prediction.dino_cosine = strongest.pair.cosine
                                prediction.geometry = strongest.geometry
                            if not winner and any(v.geometry.accepted for v in verified):
                                prediction.decision_reason = (
                                    "geometry_passed_below_visual_threshold"
                                )
                            if (
                                (track or instances)
                                and not eligible
                                and any(v.geometry.accepted for v in verified)
                            ):
                                prediction.decision_reason = "identity_unconfirmed"
                            if (
                                not winner
                                and prediction.object_support.get("mode") == "filter"
                                and prediction.object_support.get("candidates")
                            ):
                                prediction.decision_reason = "object_support_unconfirmed"
                            if winner:
                                pair = winner.pair
                                index = pair.candidate_index
                                prediction.matched_candidate_index = index
                                prediction.status = "FOUND"
                                prediction.bbox_xyxy = proposals[index].bbox_xyxy
                                prediction.matched_memory_id = pair.memory_id
                                prediction.dino_cosine = pair.cosine
                                prediction.geometry = winner.geometry
                                prediction.anchor_geometry = select_anchor_geometry(
                                    verified, index, self.config.memory
                                )
                                prediction.decision_reason = "visual_and_geometry_passed"
                                if self.config.mode == "dynamic":
                                    anchor_cosine = float(
                                        np.clip(embeddings[index] @ anchor.embedding, -1, 1)
                                    )
                                    entry = ReferenceEntry(
                                        "",
                                        "dynamic",
                                        frame.source_frame_index,
                                        frame.timestamp_sec,
                                        prediction.bbox_xyxy,
                                        crops[index],
                                        embeddings[index],
                                        pair.memory_id,
                                        created_at_frame=frame.frame_index,
                                    )
                    if instances:
                        with profiler.measure("tracking_ms"):
                            active_ids = instances.confirm(
                                prediction.detections,
                                frame.image,
                                embeddings if prediction.detections else None,
                                frame.timestamp_sec,
                            )
                        if prediction.detections:
                            prediction.instance_id = prediction.detections[0].instance_id
                        attempted = {
                            v["pair"]["candidate_index"] for v in prediction.verified_pairs
                        }
                        prediction.proposal_diagnostics["unverified_candidate_indices"] = [
                            v["candidate_index"]
                            for v in prediction.retrieval_candidates
                            if v["candidate_index"] not in attempted
                        ]
                        prediction.tracking.update(
                            effective_mode="verify",
                            state=("TRACKING" if active_ids else "SEARCHING")
                            if self.config.tracking.enabled
                            else "disabled",
                            active_instance_ids=sorted(active_ids),
                            temporal_context=instances.context.diagnostics(),
                            verification_trigger="multi_instance_search",
                        )
                        if self.config.mode == "dynamic":
                            memory.prune(active_ids)
                            for detection in prediction.detections:
                                idx = detection.candidate_index
                                observation = replace(
                                    prediction,
                                    detections=[],
                                    instance_id=detection.instance_id,
                                    matched_candidate_index=idx,
                                    bbox_xyxy=detection.bbox_xyxy,
                                    matched_memory_id=detection.matched_memory_id,
                                    dino_cosine=detection.dino_cosine,
                                    geometry=detection.geometry,
                                    anchor_geometry=select_anchor_geometry(
                                        verified, idx, self.config.memory
                                    ),
                                )
                                view = ReferenceEntry(
                                    "",
                                    "dynamic",
                                    frame.source_frame_index,
                                    frame.timestamp_sec,
                                    detection.bbox_xyxy,
                                    crops[idx],
                                    embeddings[idx],
                                    detection.matched_memory_id,
                                    created_at_frame=frame.frame_index,
                                )
                                cosine = float(np.clip(embeddings[idx] @ anchor.embedding, -1, 1))
                                pending = memory.confirmation_reference(observation, view, cosine)
                                used = len(prediction.verified_pairs) + sum(
                                    d.memory_confirmation_attempted for d in prediction.detections
                                )
                                if (
                                    pending is not None
                                    and used < self.config.retrieval.max_geometry_pairs
                                ):
                                    with profiler.measure("memory_verification_ms"):
                                        matches = self.matcher.match(
                                            pending.crop_image, view.crop_image
                                        )
                                        observation.memory_confirmation = self.verifier.verify(
                                            matches, pending.crop_image.shape, view.crop_image.shape
                                        )
                                    observation.memory_confirmation_attempted = True
                                    detection.memory_confirmation = observation.memory_confirmation
                                    detection.memory_confirmation_attempted = True
                                memory_updates.append((observation, view, cosine))
                    if track:
                        if prediction.status == "FOUND":
                            track.confirm(
                                frame.image,
                                prediction.bbox_xyxy,
                                embeddings[index],
                                frame.timestamp_sec,
                            )
                        elif prediction.status != "TRACKED":
                            conflicting = prediction.decision_reason == "identity_unconfirmed"
                            if (
                                self.config.tracking.mode == "propagate"
                                and estimate
                                and track.defer(
                                    estimate, track_embedding, frame.timestamp_sec, conflicting
                                )
                            ):
                                prediction.status = "TRACKED"
                                prediction.bbox_xyxy = estimate.bbox
                                prediction.tracking["verification_failure"] = (
                                    prediction.decision_reason
                                )
                                prediction.decision_reason = (
                                    "inconclusive_verification_bounded_hold"
                                )
                            else:
                                track.reject()
                        prediction.tracking.update(
                            state=track.state,
                            reason=track.last_reason,
                            last_verified_sec=track.verified_at,
                            last_verification_attempt_sec=track.last_attempt_at,
                            unverified_age_sec=(
                                frame.timestamp_sec - track.verified_at
                                if track.verified_at is not None
                                else None
                            ),
                            diagnostics=estimate.diagnostics if estimate else {},
                        )
                    if (
                        not multiple
                        and self.config.mode == "dynamic"
                        and prediction.status == "FOUND"
                    ):
                        pending = memory.confirmation_reference(prediction, entry, anchor_cosine)
                        if (
                            pending is not None
                            and len(prediction.verified_pairs)
                            < self.config.retrieval.max_geometry_pairs
                        ):
                            with profiler.measure("memory_verification_ms"):
                                matches = self.matcher.match(pending.crop_image, entry.crop_image)
                                prediction.memory_confirmation = self.verifier.verify(
                                    matches, pending.crop_image.shape, entry.crop_image.shape
                                )
                            prediction.memory_confirmation_attempted = True
                except Exception as exc:
                    prediction.status = "ERROR"
                    prediction.bbox_xyxy = None
                    prediction.detections = []
                    memory_updates = []
                    if instances:
                        instances.confirm([], frame.image, None, frame.timestamp_sec)
                        instances.context.clear("runtime_error")
                        prediction.tracking.update(
                            state="SEARCHING" if self.config.tracking.enabled else "disabled",
                            active_instance_ids=[],
                            temporal_context=instances.context.diagnostics(),
                        )
                    prediction.decision_reason = safe_error(exc)
                    recorder.log(
                        "frame_error", frame_index=frame.frame_index, error=safe_error(exc)
                    )
                # Prediction is committed before any memory update. Its duration excludes memory/recording.
                prediction.processing_ms = (perf_counter() - start) * 1000 + frame.decode_ms
                recorder.prediction(prediction)
                with profiler.measure("memory_ms"):
                    if self.config.mode == "dynamic":
                        if multiple:
                            for observation, view, cosine in memory_updates:
                                memory.update(observation, view, cosine)
                            memory.prune(active_ids if prediction.status != "ERROR" else set())
                        else:
                            memory.update(prediction, entry, anchor_cosine)
                recorder.events(memory.drain_events())
                profiler.values["total_frame_ms"] = (
                    perf_counter() - start
                ) * 1000 + frame.decode_ms
                recorder.csv(
                    "frame_timings.csv", dict(frame_index=frame.frame_index, **profiler.values)
                )
                recorder.csv(
                    "resource_usage.csv",
                    dict(
                        frame_index=frame.frame_index,
                        **profiler.resources(memory),
                        tracking_array_bytes=instances.array_bytes()
                        if instances
                        else track.array_bytes()
                        if track
                        else 0,
                    ),
                )
                counts[prediction.status] += 1
                recorder.save_manifest()
                progress(
                    dict(
                        processed_frames=frame.frame_index + 1,
                        counts=counts.copy(),
                        active_references=len(memory.entries),
                        last_frame_ms=profiler.values["total_frame_ms"],
                        device=self.device,
                        stage_timings_ms=profiler.values.copy(),
                        candidate_count=prediction.candidate_count,
                        detection_count=len(prediction.detections)
                        if multiple
                        else int(prediction.status == "FOUND"),
                    )
                )
                if prediction.status == "ERROR":
                    # Stop on model/runtime failures; do not manufacture subsequent NOT_FOUND records.
                    raise RuntimeError(prediction.decision_reason)
            return "completed"
        finally:
            if object_gate:
                object_gate.close()
            self.reference_mask = None
            memory.reset()
            recorder.events(memory.drain_events())
