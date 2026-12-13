"""Bounded, dormant identity context; never a proposal or verification shortcut."""

from dataclasses import dataclass
import numpy as np
from ..proposals.boxes import iou


@dataclass(frozen=True)
class DormantContext:
    instance_id: int
    bbox: np.ndarray
    embedding: np.ndarray
    verified_at: float

    @property
    def array_bytes(self):
        return self.bbox.nbytes + self.embedding.nbytes

    @property
    def payload_bytes(self):
        # Numeric payload, including timestamp and ID; not Python allocator overhead.
        return self.array_bytes + 16


class TemporalContextStore:
    def __init__(self, config):
        self.config = config
        self.entries: dict[int, DormantContext] = {}
        self.events: list[dict] = []
        self.timestamp = None

    def begin(self, timestamp):
        if not np.isfinite(timestamp):
            raise ValueError("Temporal context requires a finite timestamp")
        if timestamp != self.timestamp:
            self.events = []
        if self.timestamp is not None and timestamp < self.timestamp:
            self.clear("non_monotonic_time")
        self.timestamp = timestamp
        for ident, item in list(self.entries.items()):
            if timestamp - item.verified_at >= self.config.context_retention_sec:
                self._remove(ident, "expired")

    def _remove(self, ident, reason):
        del self.entries[ident]
        self.events.append(dict(event=reason, instance_id=ident))

    def clear(self, reason="reset"):
        for ident in list(self.entries):
            self._remove(ident, reason)

    def remember(self, ident, bbox, embedding, verified_at):
        if (
            self.config.context_retention_sec == 0
            or not 0 <= self.timestamp - verified_at < self.config.context_retention_sec
        ):
            return
        box = np.array(bbox, dtype=np.float32, copy=True)
        vector = np.array(embedding, dtype=np.float32, copy=True)
        box.flags.writeable = vector.flags.writeable = False
        self.entries[ident] = DormantContext(ident, box, vector, verified_at)
        self.events.append(dict(event="retained", instance_id=ident))
        while self.payload_bytes > self.config.context_byte_budget:
            oldest = min(self.entries, key=lambda i: (self.entries[i].verified_at, i))
            self._remove(oldest, "budget_evicted")

    def match(self, detections, embeddings):
        """Only independently accepted detections enter this one-to-one association."""
        edges = []
        for detection in detections:
            index = detection.candidate_index
            for ident, item in self.entries.items():
                overlap = iou(detection.bbox_xyxy, item.bbox)
                similarity = float(np.clip(embeddings[index] @ item.embedding, -1, 1))
                if (
                    overlap >= self.config.association_min_iou
                    and similarity >= self.config.appearance_min_cosine
                ):
                    edges.append((-overlap, -similarity, index, ident))
        result, used = {}, set()
        for overlap, similarity, index, ident in sorted(edges):
            if index not in result and ident not in used:
                result[index] = dict(
                    instance_id=ident,
                    candidate_index=index,
                    association_iou=float(-overlap),
                    appearance_cosine=-similarity,
                    age_sec=float(self.timestamp - self.entries[ident].verified_at),
                )
                used.add(ident)
        return result

    def restore(self, evidence):
        del self.entries[evidence["instance_id"]]
        self.events.append(dict(event="reassociated", **evidence))

    @property
    def payload_bytes(self):
        return sum(e.payload_bytes for e in self.entries.values())

    def diagnostics(self):
        return dict(
            retained_count=len(self.entries),
            payload_bytes=self.payload_bytes,
            events=list(self.events),
        )
