"""Anchor-controlled admission without additional, hidden geometry calls."""

import cv2
import numpy as np


def select_anchor_geometry(verified, candidate_index, config):
    """Reuse only accepted R0 evidence belonging to the winning candidate."""
    evidence = [
        v.geometry
        for v in verified
        if v.pair.candidate_index == candidate_index
        and v.pair.memory_id == "R0"
        and v.geometry.accepted
        and v.method == "efficientloftr"
    ]
    return max(
        evidence,
        key=lambda g: (
            g.num_inliers >= config.memory_min_inliers
            and g.inlier_ratio >= config.memory_min_inlier_ratio,
            g.num_inliers,
            g.inlier_ratio,
        ),
        default=None,
    )


def foreground_anchor_evidence(prediction, config):
    """Use existing fine R0 evidence for this box, independent of the winner."""
    choices = []
    for item in getattr(prediction, "verified_pairs", ()):
        pair = item["pair"]
        if (
            pair["memory_id"] != "R0"
            or pair["candidate_index"] != getattr(prediction, "matched_candidate_index", None)
            or item.get("method", "efficientloftr") != "efficientloftr"
        ):
            continue
        audit = item["geometry"].get("diagnostics", {}).get("reference_foreground")
        if audit:
            choices.append(audit["geometry"])
    if not choices:
        return None

    def sufficient(g):
        return (
            g["accepted"]
            and g["num_inliers"] >= config.memory_min_inliers
            and g["inlier_ratio"] >= config.memory_min_inlier_ratio
        )

    best = max(choices, key=lambda g: (sufficient(g), g["num_inliers"], g["inlier_ratio"]))
    return {**best, "memory_support_sufficient": bool(sufficient(best))}


class MemoryAdmissionPolicy:
    def __init__(self, config):
        self.config = config

    def evaluate(self, prediction, entry, anchor_cosine, references=()):
        c = self.config
        evidence = {"anchor_cosine": anchor_cosine, "dino_cosine": prediction.dino_cosine}
        if prediction.status == "TRACKED":
            evidence["failed_gate"] = "tracking_is_not_identity_evidence"
            return "REJECTED_LOW_CONFIDENCE", evidence
        if prediction.status != "FOUND" or entry is None:
            evidence["failed_gate"] = "not_found_or_missing_entry"
            return "REJECTED_LOW_CONFIDENCE", evidence
        object_check = next(
            (
                item
                for item in getattr(prediction, "object_support", {}).get("candidates", [])
                if item["candidate_index"] == getattr(prediction, "matched_candidate_index", None)
            ),
            None,
        )
        if object_check:
            evidence["object_support"] = object_check
        if c.require_object_support and not (
            object_check and object_check["status"] == "supported"
        ):
            evidence["failed_gate"] = "object_support_required"
            return "REJECTED_OBJECT_SUPPORT", evidence
        foreground = foreground_anchor_evidence(prediction, c)
        if foreground is not None:
            evidence["reference_foreground"] = foreground
        if c.require_foreground_anchor and not (
            foreground and foreground["memory_support_sufficient"]
        ):
            evidence["failed_gate"] = "foreground_anchor_required"
            return "REJECTED_FOREGROUND", evidence
        bridge = self.trusted_parent(prediction, references)
        if prediction.dino_cosine < c.memory_min_cosine or (
            bridge is None and (anchor_cosine is None or anchor_cosine < c.anchor_min_cosine)
        ):
            evidence.update(
                failed_gate="similarity",
                required_cosine=c.memory_min_cosine,
                required_anchor_cosine=c.anchor_min_cosine,
            )
            return "REJECTED_LOW_CONFIDENCE", evidence
        anchor_geometry = prediction.anchor_geometry if c.use_verified_anchor else None
        if (
            c.anchor_only_admission
            and bridge is None
            and prediction.matched_memory_id != "R0"
            and (anchor_geometry is None or not anchor_geometry.accepted)
        ):
            evidence["failed_gate"] = "anchor_geometry_required"
            return "REJECTED_GEOMETRY", evidence
        if c.reject_border_boxes and prediction.bbox_xyxy is not None:
            x1, y1, x2, y2 = prediction.bbox_xyxy
            # Account for Florence's quantized image-border coordinates.
            mx, my = max(2, prediction.width * 0.002), max(2, prediction.height * 0.002)
            if x1 <= mx or y1 <= my or x2 >= prediction.width - mx or y2 >= prediction.height - my:
                evidence["failed_gate"] = "border_truncated_candidate"
                return "REJECTED_QUALITY", evidence
        # The pipeline supplies R0 evidence for the winning candidate only.
        # Do not borrow geometry from a different box or make an extra matcher call.
        g = anchor_geometry if c.anchor_only_admission and anchor_geometry else prediction.geometry
        if bridge is not None:
            g, parent, depth = bridge
            evidence.update(
                lineage_depth=depth + 1, parent_id=parent.memory_id, admission_path="trusted_parent"
            )
        else:
            rooted = prediction.matched_memory_id == "R0" or (
                c.anchor_only_admission and anchor_geometry is not None
            )
            evidence.update(
                lineage_depth=1 if rooted else None,
                parent_id="R0" if rooted else prediction.matched_memory_id,
                admission_path="anchor" if rooted else "legacy_unrooted",
            )
        dense = g and g.diagnostics.get("backend") == "dino_patch"
        if dense and not (c.confirm_patch_admission and prediction.matched_memory_id == "R0"):
            evidence["failed_gate"] = "dense_evidence_requires_fine_confirmation"
            return "REJECTED_GEOMETRY", evidence
        evidence["requires_temporal_geometry"] = bool(dense)
        evidence["geometry_reference"] = (
            parent.memory_id
            if bridge
            else (
                "R0"
                if anchor_geometry and c.anchor_only_admission
                else prediction.matched_memory_id
            )
        )
        if g:
            evidence.update(
                num_inliers=g.num_inliers,
                inlier_ratio=g.inlier_ratio,
                required_inliers=c.memory_min_inliers,
                required_inlier_ratio=c.memory_min_inlier_ratio,
            )
        if (
            not g
            or not g.accepted
            or g.num_inliers < c.memory_min_inliers
            or g.inlier_ratio < c.memory_min_inlier_ratio
        ):
            evidence["failed_gate"] = "geometry_support"
            return "REJECTED_GEOMETRY", evidence
        variance = float(
            cv2.Laplacian(cv2.cvtColor(entry.crop_image, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()
        )
        evidence.update(
            laplacian_variance=variance, num_inliers=g.num_inliers, inlier_ratio=g.inlier_ratio
        )
        if (
            min(entry.crop_image.shape[:2]) < c.min_crop_side
            or not np.isfinite(variance)
            or variance < c.min_laplacian_variance
        ):
            evidence["failed_gate"] = "crop_quality"
            return "REJECTED_QUALITY", evidence
        return None, evidence

    def trusted_parent(self, prediction, references):
        """Only existing fine evidence for the selected box; no self-certified chains."""
        if (
            self.config.admission_policy != "trusted_views"
            or prediction.matched_candidate_index is None
        ):
            return None
        from ..core.types import GeometryEvidence

        lookup = {r.memory_id: r for r in references if r.created_at_frame < prediction.frame_index}
        choices = []
        for v in prediction.verified_pairs:
            pair = v["pair"]
            parent = lookup.get(pair["memory_id"])
            if (
                pair["candidate_index"] != prediction.matched_candidate_index
                or v.get("method", "efficientloftr") != "efficientloftr"
                or pair["cosine"]
                < max(self.config.memory_min_cosine, self.config.trusted_parent_min_cosine)
                or parent is None
                or parent.origin != "dynamic"
            ):
                continue
            depth = parent.acceptance_evidence.get("lineage_depth")
            if not isinstance(depth, int) or not 1 <= depth < self.config.max_lineage_depth:
                continue
            g = GeometryEvidence(**v["geometry"])
            if (
                g.accepted
                and g.num_inliers >= self.config.memory_min_inliers
                and g.inlier_ratio >= self.config.memory_min_inlier_ratio
            ):
                choices.append((g, parent, depth))
        return min(choices, key=lambda x: (x[2], -x[0].num_inliers), default=None)
