"""One query, multiple independently verified instances; test doubles, not accuracy claims."""

import csv
import json
import numpy as np
import pytest
from uav_refmatch.config import Config, Retrieval
from uav_refmatch.core.types import (
    FrameRecord,
    Proposal,
    GeometryEvidence,
    Pair,
    VerifiedPair,
    ReferenceEntry,
)
from uav_refmatch.decision.engine import choose_all
from uav_refmatch.features.spatial import SpatialFeatures
from uav_refmatch.matching.retrieval import retrieve
from uav_refmatch.outputs.recorder import Recorder
from uav_refmatch.outputs.video_renderer import draw_annotations
from uav_refmatch.pipeline import Pipeline


class Proposals:
    def __init__(self):
        self.calls = 0

    def propose(self, image):
        self.calls += 1
        boxes = [
            Proposal(0, (10, 10, 70, 70), "test"),
            Proposal(1, (110, 10, 170, 70), "test"),
            Proposal(2, (80, 10, 100, 30), "test"),
        ]
        return boxes if self.calls % 2 else list(reversed(boxes))


class Encoder:
    def encode(self, images):
        vectors = []
        for im in images:
            if im.shape[1] == 200:
                vectors.append([1, 0, 0])
            elif im.shape[0] == 20:
                vectors.append([-1, 0, 0])
            elif im[0, 0, 0] == 12:
                vectors.append([0.85, 0.5267827, 0])
            else:
                vectors.append([0.85, 0, 0.5267827])
        return np.array(vectors, dtype=np.float32)

    def encode_spatial(self, image, size):
        return SpatialFeatures(np.eye(16, dtype=np.float32), (4, 4), image.shape[:2])


class Matcher:
    def __init__(self):
        self.calls = 0

    def match(self, *args):
        self.calls += 1
        return None


class Verifier:
    def __init__(self, accepted=True):
        self.accepted = accepted

    def verify(self, *args):
        return GeometryEvidence(
            40,
            30,
            0.75,
            0.0,
            0.5,
            True,
            self.accepted,
            "geometry_passed" if self.accepted else "insufficient_matches",
        )


def scene():
    im = np.random.default_rng(3).integers(0, 256, (100, 200, 3), dtype=np.uint8)
    im[10, 10, 0] = 12
    im[10, 110, 0] = 34
    return im


@pytest.mark.parametrize("tracking", [False, True])
def test_two_instances_outputs_memory_and_stable_ids(tmp_path, tracking):
    c = Config(
        warmup=False,
        detections={"multiple": True},
        proposals={"crop_padding": 0},
        retrieval={"max_geometry_pairs": 4},
        memory={"cooldown_frames": 0},
        tracking={"enabled": tracking, "mode": "propagate"},
    )
    rec = Recorder(tmp_path, c)
    proposals = Proposals()
    matcher = Matcher()
    im = scene()
    pipe = Pipeline(c, proposals, Encoder(), matcher, Verifier())
    pipe.run([FrameRecord(i, i, i / 10, 200, 100, im) for i in range(3)], im, "one_query", rec)
    rec.finish("completed")
    rows = list(map(json.loads, (rec.path / "predictions.jsonl").read_text().splitlines()))
    assert proposals.calls == 3  # Existing tracks cannot suppress discovery of other objects.
    assert all(len(p["detections"]) == 2 and p["status"] == "FOUND" for p in rows)
    assert all(p["target_reference_id"] == "one_query" for p in rows)
    identities = [{tuple(d["bbox_xyxy"]): d["instance_id"] for d in p["detections"]} for p in rows]
    assert identities[0] == identities[1] == identities[2]
    assert len(set(identities[0].values())) == 2
    assert all(
        len(p["verified_pairs"]) + sum(d["memory_confirmation_attempted"] for d in p["detections"])
        <= 4
        for p in rows
    )
    events = list(map(json.loads, (rec.path / "memory_events.jsonl").read_text().splitlines()))
    accepted = [e for e in events if e["event_type"] == "ACCEPTED"]
    assert len(accepted) == 2 and {e["evidence"]["instance_id"] for e in accepted} == {1, 2}
    assert rows[-1]["active_reference_count"] == 3
    table = list(csv.DictReader((rec.path / "detections.csv").open()))
    assert len(table) == 6 and {row["instance_id"] for row in table} == {"1", "2"}
    summary = json.loads((rec.path / "summary.json").read_text())
    assert summary["counts"]["FOUND"] == 3 and summary["detected_instances"] == 6
    assert summary["max_detections_per_frame"] == 2
    pixels = draw_annotations(np.zeros_like(im), rows[0], overlay=False)
    assert tuple(pixels[10, 10]) == (0, 255, 0) and tuple(pixels[10, 110]) == (0, 255, 0)


def test_patch_fallback_continues_after_first_instance_passes(tmp_path):
    c = Config(
        warmup=False,
        detections={"multiple": True},
        proposals={"crop_padding": 0},
        retrieval={"max_geometry_pairs": 4},
        geometry={
            "model": "affine",
            "reserved_rotation_calls": 2,
            "candidate_rotation_fallbacks": [-45, 45],
        },
        patch_verification={"enabled": True},
        memory={"confirm_patch_admission": True},
    )
    rec = Recorder(tmp_path, c)
    matcher = Matcher()
    im = scene()
    Pipeline(c, Proposals(), Encoder(), matcher, Verifier(False)).run(
        [FrameRecord(i, i, i / 10, 200, 100, im) for i in range(2)], im, "query", rec
    )
    rows = list(map(json.loads, (rec.path / "predictions.jsonl").read_text().splitlines()))
    assert all(len(p["detections"]) == 2 for p in rows)
    assert all(len(p["verified_pairs"]) == 4 for p in rows)
    assert all(not d["memory_confirmation_attempted"] for p in rows for d in p["detections"])
    assert matcher.calls == 4


def test_overlap_dedup_keeps_distinct_instances():
    g = GeometryEvidence(accepted=True)
    p = [
        Proposal(0, (0, 0, 50, 50), "t"),
        Proposal(1, (2, 2, 52, 52), "t"),
        Proposal(2, (100, 0, 150, 50), "t"),
    ]
    v = [
        VerifiedPair(Pair(0, "R0", 0.9), g),
        VerifiedPair(Pair(0, "mem_1", 0.95), g),
        VerifiedPair(Pair(1, "R0", 0.8), g),
        VerifiedPair(Pair(2, "R0", 0.85), g),
    ]
    assert [x.pair.candidate_index for x in choose_all(v, p, 0.7, 0.5)] == [0, 2]


def test_retrieval_covers_boxes_before_memory_duplicates(texture):
    refs = [
        ReferenceEntry(
            str(i), "anchor", None, None, None, texture, np.array([1.0, 0.0], dtype=np.float32)
        )
        for i in range(4)
    ]
    result = retrieve(
        np.array([[1.0, 0.0], [0.85, 0.5267827]], dtype=np.float32),
        refs,
        Retrieval(max_geometry_pairs=2),
        diversify_candidates=True,
    )
    assert {p.candidate_index for p in result.pairs} == {0, 1}


def test_pending_confirmation_cannot_transfer_between_instances(anchor, found, entry):
    from dataclasses import replace
    from uav_refmatch.config import Memory
    from uav_refmatch.memory.dynamic import DynamicReferenceMemory
    from uav_refmatch.memory.instances import InstanceMemory

    m = InstanceMemory(DynamicReferenceMemory(anchor, Memory()))
    m.update(replace(found, instance_id=1), entry, 0.85)
    m.update(replace(found, frame_index=1, instance_id=2), replace(entry, created_at_frame=1), 0.85)
    assert len(m.entries) == 1
    m.prune({2})
    assert set(m.contexts) == {2} and m.usage()["pending_count"] == 1
    m.update(replace(found, frame_index=2, instance_id=2), replace(entry, created_at_frame=2), 0.85)
    assert len(m.entries) == 2


def test_shared_budget_reports_unverified_candidates(tmp_path):
    c = Config(
        warmup=False,
        mode="static",
        detections={"multiple": True},
        proposals={"crop_padding": 0},
        retrieval={"max_geometry_pairs": 1},
    )
    rec = Recorder(tmp_path, c)
    im = scene()
    Pipeline(c, Proposals(), Encoder(), Matcher(), Verifier()).run(
        [FrameRecord(0, 0, 0, 200, 100, im)], im, "query", rec
    )
    rec.finish("completed")
    row = json.loads((rec.path / "predictions.jsonl").read_text())
    assert len(row["detections"]) == len(row["verified_pairs"]) == 1
    assert row["instance_id"] == row["detections"][0]["instance_id"]
    assert set(row["proposal_diagnostics"]["unverified_candidate_indices"]) == {1, 2}


def test_empty_frame_clears_pending_and_does_not_emit_stale_boxes(tmp_path):
    class InterruptedProposals(Proposals):
        def propose(self, image):
            boxes = super().propose(image)
            return [] if self.calls == 2 else boxes

    c = Config(
        warmup=False,
        detections={"multiple": True},
        proposals={"crop_padding": 0},
        tracking={"enabled": True},
    )
    rec = Recorder(tmp_path, c)
    im = scene()
    Pipeline(c, InterruptedProposals(), Encoder(), Matcher(), Verifier()).run(
        [FrameRecord(i, i, i * 10.0, 200, 100, im) for i in range(3)], im, "query", rec
    )
    rec.finish("completed")
    rows = list(map(json.loads, (rec.path / "predictions.jsonl").read_text().splitlines()))
    assert [len(p["detections"]) for p in rows] == [2, 0, 2]
    assert rows[1]["status"] == "NOT_FOUND" and rows[1]["bbox_xyxy"] is None
    assert {d["instance_id"] for d in rows[0]["detections"]}.isdisjoint(
        {d["instance_id"] for d in rows[2]["detections"]}
    )
    events = list(map(json.loads, (rec.path / "memory_events.jsonl").read_text().splitlines()))
    assert not any(e["event_type"] == "ACCEPTED" for e in events)
    table = list(csv.DictReader((rec.path / "detections.csv").open()))
    assert len(table) == 5 and table[2]["detection_count"] == "0" and table[2]["x_min"] == ""


@pytest.mark.parametrize("mode", ["static", "dynamic"])
@pytest.mark.parametrize("tracking", [False, True])
def test_context_does_not_change_decisions_calls_or_pending_memory(tmp_path, mode, tracking):
    class BriefFailure(Verifier):
        def __init__(self):
            self.calls = 0

        def verify(self, *args):
            self.calls += 1
            self.accepted = self.calls not in (3, 4)
            return super().verify(*args)

    runs = []
    for retention in (0, 1):
        c = Config(
            warmup=False,
            mode=mode,
            detections={"multiple": True},
            proposals={"crop_padding": 0},
            tracking={"context_retention_sec": retention, "enabled": tracking, "backend": "flow"},
        )
        rec = Recorder(tmp_path, c)
        im = scene()
        matcher = Matcher()
        Pipeline(c, Proposals(), Encoder(), matcher, BriefFailure()).run(
            [FrameRecord(i, i, i / 10, 200, 100, im) for i in range(3)], im, "query", rec
        )
        rec.finish("completed")
        ps = list(map(json.loads, (rec.path / "predictions.jsonl").read_text().splitlines()))
        assert [len(p["detections"]) for p in ps] == [2, 0, 2]
        assert matcher.calls == 6
        if retention:
            assert {d["instance_id"] for d in ps[0]["detections"]} == {
                d["instance_id"] for d in ps[2]["detections"]
            }
            summary = json.loads((rec.path / "summary.json").read_text())
            assert summary["temporal_context"]["events"]["reassociated"] == 2
        ev = list(map(json.loads, (rec.path / "memory_events.jsonl").read_text().splitlines()))
        assert not any(e["event_type"] == "ACCEPTED" for e in ev)
        runs.append(
            [
                (
                    p["status"],
                    [(d["bbox_xyxy"], d["geometry"], d["dino_cosine"]) for d in p["detections"]],
                )
                for p in ps
            ]
        )
    assert runs[0] == runs[1]


def test_frame_error_clears_dormant_context_and_reports_reset(tmp_path):
    class FailingProposals(Proposals):
        def propose(self, image):
            if self.calls == 2:
                raise RuntimeError("expected test error")
            return super().propose(image)

    class MissAfterFirst(Verifier):
        def __init__(self):
            self.calls = 0

        def verify(self, *args):
            self.calls += 1
            self.accepted = self.calls <= 2
            return super().verify(*args)

    c = Config(
        warmup=False,
        detections={"multiple": True},
        tracking={"context_retention_sec": 1},
        proposals={"crop_padding": 0},
    )
    rec = Recorder(tmp_path, c)
    im = scene()
    with pytest.raises(RuntimeError, match="expected test error"):
        Pipeline(c, FailingProposals(), Encoder(), Matcher(), MissAfterFirst()).run(
            [FrameRecord(i, i, i / 10, 200, 100, im) for i in range(3)], im, "query", rec
        )
    rec.finish("failed")
    rows = list(map(json.loads, (rec.path / "predictions.jsonl").read_text().splitlines()))
    assert rows[1]["tracking"]["temporal_context"]["retained_count"] == 2
    assert rows[2]["status"] == "ERROR"
    context = rows[2]["tracking"]["temporal_context"]
    assert context["retained_count"] == 0
    assert len(context["events"]) == 2
    assert all(e["event"] == "runtime_error" for e in context["events"])
