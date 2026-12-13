"""Per-instance motion contexts; every frame is searched and independently verified."""

import numpy as np
from types import SimpleNamespace
from .controller import TrackController
from .context import TemporalContextStore
from ..proposals.boxes import iou
from ..decision.identity import identity_gate


class InstanceTracks:
    def __init__(self, config):
        self.config = config
        self.tracks = {}
        self.boxes = {}
        self.estimates = {}
        self.assignments = {}
        self.next_id = 1
        self.last_verified = {}
        self.context = TemporalContextStore(config)

    def predict(self, image, timestamp):
        self.context.begin(timestamp)
        self.estimates = {}
        if self.config.enabled:
            self.estimates = {i: t.predict(image, timestamp) for i, t in self.tracks.items()}
        return [e for e in self.estimates.values() if e.reliable]

    def associate(self, proposals, embeddings):
        edges = []
        for index, p in enumerate(proposals):
            for ident, t in self.tracks.items():
                e = self.estimates.get(ident)
                box = e.bbox if e and e.reliable else self.boxes[ident]
                overlap = iou(p.bbox_xyxy, box)
                sim = float(np.clip(embeddings[index] @ t.embedding, -1, 1))
                if (
                    overlap >= self.config.association_min_iou
                    and sim >= self.config.appearance_min_cosine
                ):
                    edges.append((-overlap, -sim, index, ident))
        self.assignments = {}
        used = set()
        for _, _, index, ident in sorted(edges):
            if index not in self.assignments and ident not in used:
                self.assignments[index] = ident
                used.add(ident)

    def identity(self, pair, proposal, embedding, anchor, reference):
        ident = self.assignments.get(pair.candidate_index)
        context = self.tracks.get(ident, SimpleNamespace(config=self.config, embedding=None))
        estimate = self.estimates.get(ident)
        return identity_gate(pair, proposal, embedding, anchor, context, estimate, reference)

    def confirm(self, detections, image, embeddings, timestamp):
        self.context.begin(timestamp)
        restored = self.context.match(
            [d for d in detections if self.assignments.get(d.candidate_index) not in self.tracks],
            embeddings,
        )
        active = set()
        for d in detections:
            ident = self.assignments.get(d.candidate_index)
            if ident is None:
                evidence = restored.get(d.candidate_index)
                if evidence is not None:
                    ident = evidence["instance_id"]
                    self.context.restore(evidence)
                else:
                    ident = self.next_id
                    self.next_id += 1
            if ident not in self.tracks:
                self.tracks[ident] = (
                    TrackController(self.config)
                    if self.config.enabled
                    else SimpleNamespace(embedding=None)
                )
            t = self.tracks[ident]
            if self.config.enabled:
                t.confirm(image, d.bbox_xyxy, embeddings[d.candidate_index], timestamp)
            else:
                t.embedding = embeddings[d.candidate_index].copy()
            self.boxes[ident] = d.bbox_xyxy
            self.last_verified[ident] = timestamp
            d.instance_id = ident
            active.add(ident)
        for ident in list(self.tracks):
            if ident not in active:
                self.context.remember(
                    ident,
                    self.boxes[ident],
                    self.tracks[ident].embedding,
                    self.last_verified[ident],
                )
                if self.config.enabled:
                    self.tracks[ident].reject()
                del self.tracks[ident]
                del self.boxes[ident]
                del self.last_verified[ident]
        return active

    def array_bytes(self):
        return sum(
            t.array_bytes() if self.config.enabled else t.embedding.nbytes
            for t in self.tracks.values()
        ) + sum(e.array_bytes for e in self.context.entries.values())
