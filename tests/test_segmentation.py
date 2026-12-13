"""Foreground diagnostics cannot become an identity shortcut or an extra model call."""

from dataclasses import asdict, replace
from types import SimpleNamespace
import json
import numpy as np
import pytest
from PIL import Image
from uav_refmatch.config import Config, Geometry, Memory
from uav_refmatch.core.types import LocalMatches, FrameRecord
from uav_refmatch.geometry.verifier import AffineRansacVerifier
from uav_refmatch.memory.policies import MemoryAdmissionPolicy
from uav_refmatch.segmentation.masks import load_reference_mask, point_membership, audit_geometry
from uav_refmatch.segmentation.edgetam import EdgeTamSegmenter


def test_mask_coordinates_and_box_are_not_rescaled(tmp_path):
    a = np.zeros((40, 60), np.uint8)
    a[10:20, 20:30] = 255
    path = tmp_path / "mask.png"
    Image.fromarray(a).save(path)
    m = load_reference_mask(path, (40, 60, 3), (15, 5, 40, 30))
    assert m.shape == (25, 25) and m[5:15, 5:15].all()
    assert m.sum() == 100 and not m.flags.writeable
    points = np.array([[5, 5], [4.9, 5], [-0.1, 6], [25, 6], [np.nan, 6]])
    assert point_membership(m, points).tolist() == [True, False, False, False, False]
    with pytest.raises(ValueError, match="height and width"):
        load_reference_mask(path, (60, 40, 3))
    with pytest.raises(ValueError, match="excludes"):
        load_reference_mask(path, a.shape, (0, 0, 5, 5))


@pytest.mark.parametrize(
    "mask",
    [
        np.zeros((10, 10), np.uint8),
        np.full((10, 10), 127, np.uint8),
        np.zeros((10, 10, 3), np.uint8),
    ],
)
def test_invalid_mask_rejected(tmp_path, mask):
    path = tmp_path / "mask.png"
    Image.fromarray(mask).save(path)
    with pytest.raises(ValueError):
        load_reference_mask(path, (10, 10, 3))


def test_audit_preserves_detection_and_reports_background_support():
    points = np.array([[x, y] for x in [10, 25, 40, 55] for y in [10, 25, 40, 55]], np.float32)
    m = LocalMatches(points, points.copy(), np.ones(16))
    verifier = AffineRansacVerifier(Geometry())
    mask = np.zeros((64, 64), bool)
    mask[:2, :2] = True
    original = verifier.verify(m, (64, 64), (64, 64))
    audited = audit_geometry(m, (64, 64), (64, 64), verifier, mask)
    assert original.accepted and audited.accepted
    assert replace(audited, diagnostics=original.diagnostics) == original
    assert audited.diagnostics["reference_foreground"]["retained_matches"] == 0
    assert not audited.diagnostics["reference_foreground"]["geometry"]["accepted"]


def recorded_pair(evidence, candidate=0, reference="R0", method="efficientloftr", passed=True):
    g = asdict(evidence)
    g["diagnostics"]["reference_foreground"] = {
        "geometry": asdict(replace(evidence, accepted=passed))
    }
    return dict(
        pair=dict(candidate_index=candidate, memory_id=reference, cosine=0.9),
        method=method,
        geometry=g,
    )


def test_memory_foreground_guard_uses_same_box_anchor_not_winner(found, entry, evidence):
    policy = MemoryAdmissionPolicy(Memory(require_foreground_anchor=True))
    p = replace(
        found,
        matched_candidate_index=0,
        matched_memory_id="mem_0001",
        verified_pairs=[recorded_pair(evidence)],
    )
    rejected, detail = policy.evaluate(p, entry, 0.9)
    assert rejected is None and detail["reference_foreground"]["memory_support_sufficient"]
    assert p.status == "FOUND"  # no mutation of the detection


@pytest.mark.parametrize(
    "pair_args",
    [dict(candidate=1), dict(reference="mem_0001"), dict(method="dino_patch"), dict(passed=False)],
)
def test_guard_cannot_borrow_other_instance_or_bank_or_patch_evidence(
    found, entry, evidence, pair_args
):
    policy = MemoryAdmissionPolicy(Memory(require_foreground_anchor=True))
    p = replace(
        found, matched_candidate_index=0, verified_pairs=[recorded_pair(evidence, **pair_args)]
    )
    rejected, detail = policy.evaluate(p, entry, 0.9)
    assert rejected == "REJECTED_FOREGROUND"
    assert detail["failed_gate"] == "foreground_anchor_required"


def test_guard_missing_evidence_and_configuration(found, entry):
    assert (
        MemoryAdmissionPolicy(Memory(require_foreground_anchor=True)).evaluate(found, entry, 0.9)[0]
        == "REJECTED_FOREGROUND"
    )
    with pytest.raises(ValueError, match="requires reference.mask_path"):
        Config(memory=Memory(require_foreground_anchor=True))


def test_adapter_requires_image_and_checks_prompts_before_model_call():
    s = EdgeTamSegmenter.__new__(EdgeTamSegmenter)
    s.clear_image()
    assert s.image_embedding_bytes == 0
    with pytest.raises(RuntimeError, match="set_image"):
        s.predict([0, 0, 10, 10])
    s.embeddings = [SimpleNamespace(numel=lambda: 10, element_size=lambda: 4)]
    s.image_size = (10, 10)
    assert s.image_embedding_bytes == 40
    for kw in [
        dict(box=[0, 0, 11, 10]),
        dict(points=[[2, 2]], labels=[0]),
        dict(points=[[float("nan"), 2]], labels=[1]),
        dict(points=[[10, 1]], labels=[1]),
        dict(labels=[1]),
    ]:
        with pytest.raises(ValueError):
            s.predict(**kw)
    s.clear_image()
    assert s.embeddings is None and s.image_size is None


@pytest.mark.parametrize("multiple", [False, True])
def test_pipeline_audit_and_guard_keep_model_budget_and_detections(tmp_path, texture, multiple):
    from test_pipeline import Encoder, Matcher, Proposals
    from uav_refmatch.pipeline import Pipeline
    from uav_refmatch.outputs.recorder import Recorder

    mask = np.zeros((64, 64), np.uint8)
    mask[:2, :2] = 255
    path = tmp_path / "mask.png"
    Image.fromarray(mask).save(path)
    outputs = []
    for mode in ["off", "audit", "guard"]:
        config = Config(
            warmup=False,
            reference={"mask_path": str(path) if mode != "off" else None},
            memory={"require_foreground_anchor": mode == "guard"},
            detections={"multiple": multiple},
        )
        matcher = Matcher()
        rec = Recorder(tmp_path / mode, config)
        engine = Pipeline(
            config, Proposals(), Encoder(), matcher, AffineRansacVerifier(config.geometry)
        )
        status = engine.run([FrameRecord(0, 0, 0, 64, 64, texture)], texture, "ref", rec)
        rec.finish(status)
        row = json.loads((rec.path / "predictions.jsonl").read_text())
        events = [
            json.loads(line) for line in (rec.path / "memory_events.jsonl").read_text().splitlines()
        ]
        assert row["status"] == "FOUND" and matcher.calls == 1
        assert engine.reference_mask is None
        if mode != "off":
            assert "reference_foreground" in row["verified_pairs"][0]["geometry"]["diagnostics"]
            summary = json.loads((rec.path / "summary.json").read_text())
            assert summary["reference_foreground_audit"]["baseline_passed_foreground_failed"] == 1
        assert any(
            e["event_type"] == ("REJECTED_FOREGROUND" if mode == "guard" else "PENDING")
            for e in events
        )
        outputs.append(row["bbox_xyxy"])
    assert outputs[0] == outputs[1] == outputs[2]
