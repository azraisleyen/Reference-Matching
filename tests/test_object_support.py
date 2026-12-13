"""Budget, identity and coordinate boundaries for optional object support."""

from dataclasses import replace
import json
import numpy as np
import pytest
from PIL import Image
from uav_refmatch.config import Config, ObjectSupport, Memory, load_config
from uav_refmatch.core.types import Pair, VerifiedPair, GeometryEvidence, Proposal, FrameRecord
from uav_refmatch.features.spatial import SpatialFeatures
from uav_refmatch.segmentation.support import occupancy, pool, ReferenceAppearance, mask_bounds
from uav_refmatch.segmentation.edgetam import MaskProposals
from uav_refmatch.segmentation.gate import ObjectSupportGate, apply_support_filter
from uav_refmatch.memory.policies import MemoryAdmissionPolicy


def features(shape=(4, 4)):
    return SpatialFeatures(np.eye(4, dtype=np.float32), (2, 2), shape)


def test_soft_occupancy_preserves_thin_off_center_structure():
    mask = np.zeros((4, 4), bool)
    mask[:, 0] = True
    weights = occupancy(mask, features())
    assert weights.tolist() == [0.5, 0, 0.5, 0]
    descriptor = pool(features().descriptors, weights)
    assert np.allclose(descriptor, [2**-0.5, 0, 2**-0.5, 0])
    assert mask_bounds(mask) == (0, 0, 1, 4)


def test_foreground_and_background_are_separate_and_empty_is_not_supported():
    mask = np.zeros((4, 4), bool)
    mask[:2] = True
    appearance = ReferenceAppearance.from_mask(features(), mask)
    assert appearance.score(features(), mask)["margin"] == pytest.approx(1)
    assert appearance.score(features(), ~mask)["status"] == "background_like"
    assert appearance.score(features(), np.zeros_like(mask))["status"] == "empty_mask"
    assert not appearance.foreground.flags.writeable
    with pytest.raises(ValueError):
        ReferenceAppearance.from_mask(features(), np.ones_like(mask))
    with pytest.raises(ValueError):
        ReferenceAppearance.from_mask(features(), np.zeros_like(mask))
    with pytest.raises(ValueError):
        occupancy(np.ones((3, 4), bool), features())


@pytest.mark.parametrize("weights", [[0, 0, 0, 0], [-1, 1, 0, 0], [float("nan"), 1, 1, 1]])
def test_invalid_weights_fail_closed(weights):
    with pytest.raises(ValueError):
        pool(features().descriptors, weights)


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


class Features:
    extraction_count = 0

    def __init__(self, clock):
        self.clock = clock

    def features(self, image):
        self.extraction_count += 1
        self.clock.now += 0.02
        return features(image.shape[:2])


class Segmenter:
    provenance = {"model_id": "TEST_DOUBLE"}
    image_embedding_bytes = 32
    calls = 0
    image = None

    def __init__(self, clock=None, positive=True, fail=False):
        self.clock = clock or Clock()
        self.positive, self.fail = positive, fail

    def set_image(self, image):
        self.image = image
        self.clock.now += 0.03

    def predict(self, box=None):
        self.calls += 1
        if self.fail:
            raise RuntimeError("test_segmentation_error")
        self.clock.now += 0.02
        m = np.zeros(self.image.shape[:2], bool)
        m[: len(m) // 2] = True
        return MaskProposals(
            np.stack([m, ~m]), np.array([0.9, 0.1] if self.positive else [0.1, 0.9])
        )

    def clear_image(self):
        self.image = None


def setup_gate(config, positive=True, fail=False):
    clock = Clock()
    f = Features(clock)
    s = Segmenter(clock, positive, fail)
    gate = ObjectSupportGate(config, f, s, clock=clock)
    mask = np.zeros((4, 4), bool)
    mask[:2] = True
    gate.prepare(np.zeros((4, 4, 3), np.uint8), mask)
    g = GeometryEvidence(accepted=True)
    selected = [VerifiedPair(Pair(i, "R0", 0.9), g) for i in range(2)]
    crops = [np.zeros((4, 4, 3), np.uint8) for _ in range(2)]
    proposals = [Proposal(i, (10, 20, 14, 24), "test") for i in range(2)]
    prepared = [(c, (10, 20, 14, 24)) for c in crops]
    return gate, selected, crops, proposals, prepared


@pytest.mark.parametrize(
    "config,reason",
    [
        (
            ObjectSupport(mode="filter", max_candidates=1, max_extra_ms=1000),
            "candidate_budget_exhausted",
        ),
        (ObjectSupport(mode="filter", max_candidates=2, max_extra_ms=50), "time_budget_exhausted"),
    ],
)
def test_count_and_time_budget_do_not_certify_unchecked_candidates(config, reason):
    gate, selected, crops, proposals, prepared = setup_gate(config)
    result = gate.check(selected, crops, proposals, prepared)
    assert [c["status"] for c in result["candidates"]] == ["supported", reason]
    assert result["segmentation_calls"] == 1 and result["spatial_model_calls"] == 1
    assert result["candidates"][0]["suggested_bbox_xyxy"] == [10, 20, 14, 22]
    assert apply_support_filter(selected, result) == selected[:1]
    assert gate.segmenter.image is None


def test_audit_cannot_change_decisions_and_quality_not_semantics_selects_mask():
    gate, selected, crops, proposals, prepared = setup_gate(
        ObjectSupport(mode="audit"), positive=False
    )
    result = gate.check(selected, crops, proposals, prepared)
    assert all(c["status"] == "background_like" for c in result["candidates"])
    assert apply_support_filter(selected, result) is selected
    assert result["segmentation_calls"] == 2
    assert all(c["selected_mask"] == 1 for c in result["candidates"])


def test_failure_and_cancel_release_state_and_do_not_fallback_to_support():
    gate, selected, crops, proposals, prepared = setup_gate(ObjectSupport(mode="filter"), fail=True)
    with pytest.raises(RuntimeError, match="test_segmentation_error"):
        gate.check(selected, crops, proposals, prepared)
    assert gate.segmenter.image is None
    result = gate.check(selected, crops, proposals, prepared, cancel=lambda: True)
    assert result["segmentation_calls"] == 0
    assert apply_support_filter(selected, result) == []
    gate.close()
    assert gate.appearance is None


def test_memory_guard_uses_only_current_candidate_support(found, entry):
    config = Memory(require_object_support=True)
    p = replace(
        found,
        matched_candidate_index=0,
        object_support={
            "candidates": [
                {"candidate_index": 1, "status": "supported"},
                {"candidate_index": 0, "status": "time_budget_exhausted"},
            ]
        },
    )
    assert MemoryAdmissionPolicy(config).evaluate(p, entry, 0.9)[0] == "REJECTED_OBJECT_SUPPORT"
    p = replace(p, object_support={"candidates": [{"candidate_index": 0, "status": "supported"}]})
    assert MemoryAdmissionPolicy(config).evaluate(p, entry, 0.9)[0] is None
    assert p.status == "FOUND"


def test_configuration_requires_reviewed_mask_and_verified_tracking():
    with pytest.raises(ValueError, match="reference.mask_path"):
        Config(object_support={"mode": "audit"})
    with pytest.raises(ValueError, match="memory guard"):
        Config(memory={"require_object_support": True})
    with pytest.raises(ValueError, match="verified tracking"):
        Config(
            reference={"mask_path": "mask.png"},
            object_support={"mode": "filter"},
            tracking={"enabled": True},
        )


def test_auto_support_resolves_per_run_before_recording(tmp_path, monkeypatch, texture):
    from test_frame_sampler import make_video
    from uav_refmatch.outputs.recorder import file_hash
    from uav_refmatch.service import run_experiment

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    path = tmp_path / "default.yaml"
    path.write_text("object_support:\n  mode: auto\n  reviewed_masks_dir: masks\n")
    config = load_config(path)
    video, photo = tmp_path / "sample.mp4", tmp_path / "reference.png"
    make_video(video, count=4)
    Image.fromarray(texture).save(photo)
    masks = tmp_path / "masks"
    masks.mkdir()
    mask = masks / f"{file_hash(photo)}.png"
    binary = np.zeros(texture.shape[:2], np.uint8)
    binary[: len(binary) // 2] = 255
    Image.fromarray(binary).save(mask)

    def recorded():
        run = run_experiment(video, photo, config, tmp_path / "runs", cancel=lambda: True)
        return load_config(run / "resolved_config.yaml")

    first = recorded()
    assert first.object_support.mode == "filter" and first.memory.require_object_support
    assert first.reference.mask_path == str(mask)
    assert first.object_support.keep_verified_on_budget
    Image.fromarray(255 - texture).save(photo)
    second = recorded()
    assert second.object_support.mode == "off" and not second.memory.require_object_support
    assert not second.reference.mask_path
    assert config.object_support.mode == "auto" and not config.reference.mask_path


@pytest.mark.parametrize(
    "mode,positive,status",
    [("audit", False, "FOUND"), ("filter", True, "FOUND"), ("filter", False, "NOT_FOUND")],
)
@pytest.mark.parametrize("multiple", [False, True])
def test_pipeline_support_changes_only_eligible_decisions(
    tmp_path, texture, mode, positive, status, multiple
):
    from test_pipeline import Encoder, Matcher, Proposals
    from uav_refmatch.geometry.verifier import AffineRansacVerifier
    from uav_refmatch.pipeline import Pipeline
    from uav_refmatch.outputs.recorder import Recorder

    class SpatialEncoder(Encoder):
        def encode_spatial(self, image, size):
            return features(image.shape[:2])

    mask = np.zeros((64, 64), np.uint8)
    mask[:32] = 255
    path = tmp_path / "mask.png"
    Image.fromarray(mask).save(path)
    config = Config(
        warmup=False,
        reference={"mask_path": str(path)},
        object_support={"mode": mode},
        detections={"multiple": multiple},
    )
    matcher, segmenter = Matcher(), Segmenter(positive=positive)
    rec = Recorder(tmp_path / "runs", config)
    engine = Pipeline(
        config,
        Proposals(),
        SpatialEncoder(),
        matcher,
        AffineRansacVerifier(config.geometry),
        object_segmenter=segmenter,
    )
    outcome = engine.run([FrameRecord(0, 0, 0, 64, 64, texture)], texture, "t", rec)
    rec.finish(outcome)
    row = json.loads((rec.path / "predictions.jsonl").read_text())
    assert row["status"] == status
    assert matcher.calls == 1 and segmenter.calls == 1
    assert row["object_support"]["segmentation_calls"] == 1
    assert segmenter.image is None
    if status == "NOT_FOUND":
        assert not row["detections"] and row["bbox_xyxy"] is None
        assert row["decision_reason"] == "object_support_unconfirmed"
    summary = json.loads((rec.path / "summary.json").read_text())
    assert summary["object_support"]["segmentation_calls"] == 1
    assert "object_support_ms" in summary["mean_timings_ms"]


@pytest.mark.parametrize("budget,keep,expected", [(1, False, 1), (2, False, 2), (1, True, 2)])
def test_filter_verifies_multiple_instances_with_shared_budget(tmp_path, budget, keep, expected):
    from test_multiple import Proposals, Encoder, Verifier, scene
    from test_pipeline import Matcher
    from uav_refmatch.pipeline import Pipeline
    from uav_refmatch.outputs.recorder import Recorder

    class SpatialEncoder(Encoder):
        def encode_spatial(self, image, size):
            return features(image.shape[:2])

    image = scene()
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[: len(mask) // 2] = 255
    path = tmp_path / "mask.png"
    Image.fromarray(mask).save(path)
    config = Config(
        warmup=False,
        reference={"mask_path": str(path)},
        object_support={
            "mode": "filter",
            "max_candidates": budget,
            "max_extra_ms": 5000,
            "keep_verified_on_budget": keep,
        },
        detections={"multiple": True},
        proposals={"crop_padding": 0},
    )
    segmenter = Segmenter()
    recorder = Recorder(tmp_path / "run", config)
    engine = Pipeline(
        config, Proposals(), SpatialEncoder(), Matcher(), Verifier(), object_segmenter=segmenter
    )
    result = engine.run([FrameRecord(0, 0, 0, 200, 100, image)], image, "one_query", recorder)
    recorder.finish(result)
    assert result == "completed"
    row = json.loads((recorder.path / "predictions.jsonl").read_text())
    assert len(row["detections"]) == expected
    assert len(row["object_support"]["candidates"]) == 2
    assert row["object_support"]["segmentation_calls"] == budget
    assert len({d["instance_id"] for d in row["detections"]}) == expected
    if budget == 1:
        assert row["object_support"]["candidates"][1]["status"] == "candidate_budget_exhausted"
