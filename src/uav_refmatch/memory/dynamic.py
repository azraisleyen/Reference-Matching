from dataclasses import replace
from .base import ReferenceMemory
from .policies import MemoryAdmissionPolicy
from ..core.types import MemoryEvent
from ..proposals.boxes import iou


class DynamicReferenceMemory(ReferenceMemory):
    def __init__(self, anchor, config):
        super().__init__(anchor, config)
        self.policy = MemoryAdmissionPolicy(config)
        self.last_accepted = -config.cooldown_frames
        self.next_id = 1

    def reset(self):
        super().reset()
        self.last_accepted = -self.config.cooldown_frames
        self.next_id = 1

    def update(self, prediction, entry=None, anchor_cosine=None):
        c = self.config

        def event(kind, reason, new_id=None, evidence=None):
            self.events.append(
                MemoryEvent(
                    prediction.frame_index,
                    prediction.timestamp_sec,
                    kind,
                    prediction.matched_memory_id,
                    new_id,
                    reason,
                    len(self.entries),
                    evidence or {},
                )
            )

        rejected, evidence = self.policy.evaluate(
            prediction, entry, anchor_cosine, self.active(prediction.frame_index)
        )
        if rejected:
            self.pending = None
            event(rejected, "admission_gate_failed", evidence=evidence)
            return
        if prediction.frame_index - self.last_accepted < c.cooldown_frames:
            self.pending = None
            event("REJECTED_COOLDOWN", "cooldown", evidence=evidence)
            return
        entry = self.freeze(entry)
        nearest = max(self.entries, key=lambda ref: float(entry.embedding @ ref.embedding))
        duplicate = float(entry.embedding @ nearest.embedding)
        evidence.update(nearest_reference_id=nearest.memory_id, nearest_reference_cosine=duplicate)
        if duplicate >= c.duplicate_cosine:
            self.pending = None
            event(
                "REJECTED_DUPLICATE",
                "embedding_duplicate",
                evidence={**evidence, "duplicate_cosine": duplicate},
            )
            return
        count = 1
        if self.pending:
            previous, previous_count = self.pending
            if (
                previous.created_at_frame == prediction.frame_index - 1
                and float(previous.embedding @ entry.embedding) >= c.confirmation_cosine
                and (not c.confirm_patch_admission or self.associated(previous, entry))
            ):
                count = previous_count + 1
        if evidence.get("requires_temporal_geometry"):
            g = prediction.memory_confirmation
            evidence["temporal_source_frame"] = (
                self.pending[0].created_at_frame if self.pending else None
            )
            if count > 1 and (
                not prediction.memory_confirmation_attempted
                or g is None
                or not g.accepted
                or g.num_inliers < c.memory_min_inliers
                or g.inlier_ratio < c.memory_min_inlier_ratio
            ):
                count = 1
            evidence["temporal_geometry"] = (
                None
                if g is None
                else {
                    "accepted": g.accepted,
                    "num_inliers": g.num_inliers,
                    "inlier_ratio": g.inlier_ratio,
                }
            )
            evidence["confirmation_attempted"] = prediction.memory_confirmation_attempted
        if count < max(
            c.confirmation_frames, 2 if evidence.get("requires_temporal_geometry") else 1
        ):
            self.pending = (entry, count)
            event(
                "PENDING",
                "awaiting_consecutive_confirmation",
                evidence={**evidence, "confirmation_count": count},
            )
            return
        self.pending = None
        if len(self.entries) >= c.capacity + 1:
            removed = self.entries.pop(1)
            self.events.append(
                MemoryEvent(
                    prediction.frame_index,
                    prediction.timestamp_sec,
                    "EVICTED",
                    removed.memory_id,
                    None,
                    "fifo_capacity",
                    len(self.entries),
                    {"evicted_created_at_frame": removed.created_at_frame},
                )
            )
        memory_id = f"mem_{self.next_id:04d}"
        self.next_id += 1
        entry = replace(
            entry,
            memory_id=memory_id,
            matched_parent_id=evidence.get("parent_id", entry.matched_parent_id),
            acceptance_evidence={**evidence, "confirmation_count": count},
            quality_metadata={"laplacian_variance": evidence["laplacian_variance"]},
        )
        self.entries.append(entry)
        self.last_accepted = prediction.frame_index
        event("ACCEPTED", "validated_view_admitted", memory_id, entry.acceptance_evidence)

    def associated(self, previous, entry):
        return (
            previous.source_bbox_xyxy is not None
            and entry.source_bbox_xyxy is not None
            and iou(previous.source_bbox_xyxy, entry.source_bbox_xyxy)
            >= self.config.confirmation_min_iou
        )

    def confirmation_reference(self, prediction, entry, anchor_cosine):
        """Quarantine is never returned by active(); budgeted fine check requested separately."""
        if not self.config.confirm_patch_admission or self.pending is None or entry is None:
            return None
        rejected, evidence = self.policy.evaluate(
            prediction, entry, anchor_cosine, self.active(prediction.frame_index)
        )
        if rejected or not evidence.get("requires_temporal_geometry"):
            return None
        previous, _ = self.pending
        if (
            previous.created_at_frame != prediction.frame_index - 1
            or float(previous.embedding @ entry.embedding) < self.config.confirmation_cosine
            or not self.associated(previous, entry)
        ):
            return None
        return previous
