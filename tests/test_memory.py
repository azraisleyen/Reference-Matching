from dataclasses import replace
import numpy as np
import pytest
from uav_refmatch.config import Memory
from uav_refmatch.memory.dynamic import DynamicReferenceMemory
from uav_refmatch.memory.static import StaticReferenceMemory


def advance(memory, prediction, entry, frame):
    memory.update(
        replace(prediction, frame_index=frame), replace(entry, created_at_frame=frame), 0.85
    )


def test_static_never_updates(anchor, found, entry):
    memory = StaticReferenceMemory(anchor, Memory())
    for i in range(10):
        advance(memory, found, entry, i)
    assert len(memory.entries) == 1 and memory.pending is None
    assert not memory.anchor.embedding.flags.writeable


def test_pending_causality(anchor, found, entry):
    memory = DynamicReferenceMemory(anchor, Memory())
    advance(memory, found, entry, 0)
    assert memory.pending and len(memory.entries) == 1
    advance(memory, found, entry, 1)
    assert len(memory.entries) == 2
    assert len(memory.active(1)) == 1 and len(memory.active(2)) == 2
    assert {"PENDING", "ACCEPTED"} <= {e.event_type for e in memory.events}


def test_capacity_fifo_pinned(anchor, found, entry):
    memory = DynamicReferenceMemory(
        anchor, Memory(capacity=2, confirmation_frames=1, cooldown_frames=0, duplicate_cosine=0.999)
    )
    for i, angle in enumerate([0.0, 1.0, 2.0, 3.0]):
        vector = np.array(
            [0.85, 0.5267827 * np.cos(angle), 0.5267827 * np.sin(angle)], dtype=np.float32
        )
        advance(memory, found, replace(entry, embedding=vector), i)
    assert [e.memory_id for e in memory.entries] == ["R0", "mem_0003", "mem_0004"]
    assert sum(e.event_type == "EVICTED" for e in memory.events) == 2


@pytest.mark.parametrize("status", ["NOT_FOUND", "ERROR"])
def test_not_found_clears_pending(anchor, found, entry, status):
    memory = DynamicReferenceMemory(anchor, Memory())
    advance(memory, found, entry, 0)
    memory.update(replace(found, status=status), None, None)
    assert memory.pending is None and len(memory.entries) == 1


def test_duplicate(anchor, found, entry):
    memory = DynamicReferenceMemory(anchor, Memory(confirmation_frames=1, cooldown_frames=0))
    advance(memory, found, entry, 0)
    advance(memory, found, entry, 1)
    assert len(memory.entries) == 2 and memory.events[-1].event_type == "REJECTED_DUPLICATE"


def test_anchor_gate_is_separate_from_found(anchor, found, entry):
    memory = DynamicReferenceMemory(anchor, Memory())
    memory.update(found, entry, 0.6)
    assert found.status == "FOUND" and len(memory.entries) == 1
    assert memory.events[-1].event_type == "REJECTED_LOW_CONFIDENCE"


def test_quality_gate(anchor, found, entry):
    memory = DynamicReferenceMemory(anchor, Memory())
    memory.update(found, replace(entry, crop_image=np.zeros((64, 64, 3), np.uint8)), 0.85)
    assert memory.events[-1].event_type == "REJECTED_QUALITY"


def test_geometry_gate(anchor, found, entry):
    memory = DynamicReferenceMemory(anchor, Memory())
    memory.update(replace(found, geometry=replace(found.geometry, num_inliers=8)), entry, 0.85)
    assert memory.events[-1].event_type == "REJECTED_GEOMETRY"


def test_cooldown_reset_new_video(anchor, found, entry):
    memory = DynamicReferenceMemory(anchor, Memory(confirmation_frames=1))
    advance(memory, found, entry, 0)
    advance(memory, found, entry, 1)
    assert memory.events[-1].event_type == "REJECTED_COOLDOWN"
    memory.reset()
    assert len(memory.entries) == 1 and memory.pending is None
    assert memory.events[-1].event_type == "RESET"
    other = DynamicReferenceMemory(anchor, Memory())
    assert len(other.entries) == 1


def test_pending_not_bbox_iou(anchor, found, entry):
    memory = DynamicReferenceMemory(anchor, Memory())
    advance(memory, found, entry, 0)
    advance(memory, replace(found, bbox_xyxy=(200, 200, 264, 264)), entry, 1)
    assert len(memory.entries) == 2


def test_pending_nonconsecutive_restarts(anchor, found, entry):
    memory = DynamicReferenceMemory(anchor, Memory())
    advance(memory, found, entry, 0)
    advance(memory, found, entry, 3)
    assert len(memory.entries) == 1 and memory.pending[1] == 1


def test_anchor_only_admission_does_not_change_detection(anchor, found, entry):
    memory = DynamicReferenceMemory(anchor, Memory(anchor_only_admission=True))
    prediction = replace(found, matched_memory_id="mem_0001")
    memory.update(prediction, entry, 0.85)
    assert prediction.status == "FOUND"
    assert len(memory.entries) == 1
    assert memory.events[-1].evidence["failed_gate"] == "anchor_geometry_required"


def test_border_detection_is_not_admitted_when_enabled(anchor, found, entry):
    memory = DynamicReferenceMemory(anchor, Memory(reject_border_boxes=True))
    memory.update(found, entry, 0.85)
    assert found.status == "FOUND"
    assert memory.events[-1].evidence["failed_gate"] == "border_truncated_candidate"
    assert memory.pending is None


def test_memory_rejection_reports_actual_similarity_gate(anchor, found, entry):
    memory = DynamicReferenceMemory(anchor, Memory())
    memory.update(replace(found, dino_cosine=0.6), entry, 0.6)
    evidence = memory.events[-1].evidence
    assert evidence["failed_gate"] == "similarity"
    assert evidence["required_cosine"] == 0.8
    assert evidence["required_anchor_cosine"] == 0.75


def test_patch_quarantine_requires_real_temporal_geometry(anchor, found, entry):
    c = Memory(confirm_patch_admission=True, confirmation_frames=1, cooldown_frames=0)
    m = DynamicReferenceMemory(anchor, c)
    g = replace(found.geometry, diagnostics={"backend": "dino_patch"})
    e = replace(entry, source_bbox_xyxy=found.bbox_xyxy)
    p = replace(found, geometry=g)
    m.update(p, e, 0.85)
    assert len(m.active(1)) == 1
    p = replace(p, frame_index=1)
    e = replace(e, created_at_frame=1)
    assert m.confirmation_reference(p, e, 0.85) is not None
    m.update(p, e, 0.85)  # No available verification budget is not evidence.
    assert len(m.entries) == 1
    p = replace(
        p, frame_index=2, memory_confirmation=found.geometry, memory_confirmation_attempted=True
    )
    m.update(p, replace(e, created_at_frame=2), 0.85)
    assert len(m.entries) == 2
    assert len(m.active(2)) == 1
    assert m.entries[-1].acceptance_evidence["temporal_geometry"]["accepted"]


@pytest.mark.parametrize("change", ["gap", "box", "weak", "tracked"])
def test_quarantine_cannot_promote_unrelated_or_weak_observations(anchor, found, entry, change):
    m = DynamicReferenceMemory(anchor, Memory(confirm_patch_admission=True))
    g = replace(found.geometry, diagnostics={"backend": "dino_patch"})
    e = replace(entry, source_bbox_xyxy=found.bbox_xyxy)
    p = replace(found, geometry=g)
    m.update(p, e, 0.85)
    p = replace(p, frame_index=1, memory_confirmation=found.geometry)
    e = replace(e, created_at_frame=1)
    if change == "gap":
        p, e = replace(p, frame_index=3), replace(e, created_at_frame=3)
    if change == "box":
        e = replace(e, source_bbox_xyxy=(100, 100, 164, 164))
    if change == "weak":
        p = replace(p, memory_confirmation=replace(found.geometry, num_inliers=3))
    if change == "tracked":
        p = replace(p, status="TRACKED")
    m.update(p, e, 0.85)
    assert len(m.entries) == 1


@pytest.mark.parametrize(
    "failure", [None, "wrong_box", "depth", "future", "coarse", "untrusted", "weak"]
)
def test_trusted_view_requires_bounded_causal_same_candidate_fine_evidence(
    anchor, found, entry, failure
):
    from dataclasses import asdict
    from uav_refmatch.core.types import Pair, VerifiedPair

    m = DynamicReferenceMemory(
        anchor,
        Memory(
            admission_policy="trusted_views",
            anchor_only_admission=True,
            confirmation_frames=1,
            cooldown_frames=0,
        ),
    )
    parent = replace(
        entry, memory_id="mem_0001", created_at_frame=0, acceptance_evidence={"lineage_depth": 1}
    )
    v = VerifiedPair(Pair(0, "mem_0001", 0.9), found.geometry)
    if failure == "wrong_box":
        v = replace(v, pair=Pair(1, "mem_0001", 0.9))
    if failure == "depth":
        parent = replace(parent, acceptance_evidence={"lineage_depth": 2})
    if failure == "future":
        parent = replace(parent, created_at_frame=1)
    if failure == "coarse":
        v = replace(v, method="dino_patch")
    if failure == "untrusted":
        parent = replace(parent, acceptance_evidence={})
    if failure == "weak":
        v = replace(v, geometry=replace(found.geometry, num_inliers=3))
    m.entries.append(parent)
    p = replace(
        found,
        frame_index=1,
        matched_memory_id="mem_0001",
        matched_candidate_index=0,
        verified_pairs=[asdict(v)],
    )
    e = replace(entry, embedding=np.array([0.4, 0, 0.916515], dtype=np.float32), created_at_frame=1)
    m.update(p, e, 0.4)
    assert len(m.entries) == (3 if failure is None else 2)
    if failure is None:
        assert m.entries[-1].acceptance_evidence["lineage_depth"] == 2
        assert m.entries[-1].matched_parent_id == "mem_0001"


@pytest.mark.parametrize("budget, admitted", [(2, False), (3, True)])
def test_temporal_memory_verification_shares_pipeline_budget(tmp_path, budget, admitted):
    import json
    from uav_refmatch.config import Config
    from uav_refmatch.core.types import Proposal, FrameRecord, GeometryEvidence, LocalMatches
    from uav_refmatch.features.spatial import SpatialFeatures
    from uav_refmatch.outputs.recorder import Recorder
    from uav_refmatch.pipeline import Pipeline

    class Proposals:
        def propose(self, image):
            return [Proposal(0, (10, 10, 90, 90), "test")]

    class Encoder:
        def encode(self, images):
            return np.array(
                [[1.0, 0.0] if im.shape[0] == 100 else [0.85, 0.5267827] for im in images],
                dtype=np.float32,
            )

        def encode_spatial(self, image, size):
            return SpatialFeatures(np.eye(16, dtype=np.float32), (4, 4), image.shape[:2])

    class Matcher:
        def __init__(self):
            self.calls = 0

        def match(self, a, b):
            self.calls += 1
            n = 20 if a.shape == b.shape else 0
            return LocalMatches(np.zeros((n, 2)), np.zeros((n, 2)), np.ones(n))

    class Verifier:
        def verify(self, matches, *args):
            return (
                GeometryEvidence(20, 20, 1.0, 0.0, 0.5, True, True, "geometry_passed")
                if len(matches.confidence)
                else GeometryEvidence()
            )

    c = Config(
        warmup=False,
        patch_verification={"enabled": True},
        retrieval={"max_geometry_pairs": budget},
        memory={"confirm_patch_admission": True},
    )
    matcher = Matcher()
    pipe = Pipeline(c, Proposals(), Encoder(), matcher, Verifier(), "cpu")
    image = np.random.default_rng(1).integers(0, 256, (100, 100, 3), dtype=np.uint8)
    rec = Recorder(tmp_path, c)
    pipe.run([FrameRecord(i, i, i / 10, 100, 100, image) for i in range(2)], image, "target", rec)
    rows = list(map(json.loads, (rec.path / "predictions.jsonl").read_text().splitlines()))
    events = list(map(json.loads, (rec.path / "memory_events.jsonl").read_text().splitlines()))
    assert all(p["status"] == "FOUND" for p in rows)
    assert all(
        len(p["verified_pairs"]) + int(p["memory_confirmation_attempted"]) <= budget for p in rows
    )
    assert matcher.calls == 2 + int(admitted)
    assert any(e["event_type"] == "ACCEPTED" for e in events) == admitted


def test_legacy_bank_admission_cannot_forge_anchor_lineage(anchor, found, entry):
    m = DynamicReferenceMemory(anchor, Memory(confirmation_frames=1))
    m.update(replace(found, matched_memory_id="legacy"), entry, 0.85)
    assert m.entries[-1].acceptance_evidence["lineage_depth"] is None
    assert m.entries[-1].matched_parent_id == "legacy"
