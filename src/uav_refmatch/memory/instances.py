"""Shared appearance bank with instance-local pending confirmation and cooldown."""


class InstanceMemory:
    def __init__(self, bank):
        self.bank = bank
        self.contexts = {}

    @property
    def entries(self):
        return self.bank.entries

    @property
    def pending(self):
        return None  # Multiple mode never propagates without verification.

    def active(self, frame):
        return self.bank.active(frame)

    def drain_events(self):
        return self.bank.drain_events()

    def _activate(self, ident):
        self.bank.pending, self.bank.last_accepted = self.contexts.get(
            ident, (None, -self.bank.config.cooldown_frames)
        )

    def confirmation_reference(self, prediction, entry, anchor_cosine):
        self._activate(prediction.instance_id)
        return self.bank.confirmation_reference(prediction, entry, anchor_cosine)

    def update(self, prediction, entry, anchor_cosine):
        self._activate(prediction.instance_id)
        from dataclasses import replace

        start = len(self.bank.events)
        self.bank.update(prediction, entry, anchor_cosine)
        for i in range(start, len(self.bank.events)):
            event = self.bank.events[i]
            self.bank.events[i] = replace(
                event, evidence={**event.evidence, "instance_id": prediction.instance_id}
            )
        self.contexts[prediction.instance_id] = (self.bank.pending, self.bank.last_accepted)

    def prune(self, active_ids):
        self.contexts = {i: v for i, v in self.contexts.items() if i in active_ids}
        self.bank.pending = None

    def usage(self):
        # Count each pending crop once, independently of the last activated context.
        entries = self.entries + [v[0][0] for v in self.contexts.values() if v[0] is not None]
        return dict(
            active_reference_count=len(self.entries),
            pending_count=sum(v[0] is not None for v in self.contexts.values()),
            image_bytes=sum(e.crop_image.nbytes for e in entries),
            embedding_bytes=sum(e.embedding.nbytes for e in entries),
        )

    def reset(self):
        self.contexts.clear()
        self.bank.reset()
