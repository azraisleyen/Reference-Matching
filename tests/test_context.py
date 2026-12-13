import numpy as np
import pytest
from uav_refmatch.config import Tracking
from uav_refmatch.core.types import Detection, GeometryEvidence, Pair, Proposal, ReferenceEntry
from uav_refmatch.tracking.multiple import InstanceTracks
from uav_refmatch.tracking.context import TemporalContextStore


def detection(i, x):
    return Detection(i, (x, 10, x + 40, 50), "R0", 0.8, GeometryEvidence(accepted=True))


def observations(tracks, timestamp, detections, embeddings):
    tracks.predict(None, timestamp)  # Tracking disabled: no image/model work.
    tracks.associate(
        [Proposal(i, d.bbox_xyxy, "test") for i, d in enumerate(detections)], embeddings
    )
    return tracks.confirm(detections, None, embeddings, timestamp)


@pytest.mark.parametrize("same_appearance", [False, True])
def test_reassociation_preserves_two_ids_without_keeping_tracker_or_image(same_appearance):
    t = InstanceTracks(Tracking(context_retention_sec=1))
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    if same_appearance:
        vectors[1] = vectors[0]
    first = [detection(0, 10), detection(1, 110)]
    observations(t, 0.0, first, vectors)
    observations(t, 0.1, [], np.empty((0, 2)))
    assert not t.tracks and len(t.context.entries) == 2
    later = [detection(0, 112), detection(1, 12)]
    observations(t, 0.3, later, vectors[::-1])
    assert [d.instance_id for d in later] == [2, 1]
    assert not t.context.entries
    assert all(e["event"] == "reassociated" for e in t.context.events)


def test_retained_appearance_never_opens_identity_gate():
    t = InstanceTracks(Tracking(context_retention_sec=1, acquisition_anchor_min_cosine=0.8))
    vector = np.array([[1.0, 0.0]], dtype=np.float32)
    observations(t, 0, [detection(0, 10)], vector)
    observations(t, 0.1, [], np.empty((0, 2)))
    t.predict(None, 0.2)
    p = Proposal(0, (10, 10, 50, 50), "test")
    t.associate([p], vector)
    anchor = ReferenceEntry(
        "R0", "anchor", None, None, None, np.zeros((8, 8, 3)), np.array([0.0, 1.0])
    )
    accepted, evidence = t.identity(Pair(0, "R0", 0.1), p, vector[0], anchor, anchor)
    assert not accepted and evidence["support"] == "none"
    # Merely seeing a similar rejected candidate cannot consume/refresh context.
    t.confirm([], None, None, 0.2)
    assert t.context.entries[1].verified_at == 0


def test_expiry_uses_last_verification_and_does_not_refresh_on_misses():
    t = InstanceTracks(Tracking(context_retention_sec=0.5))
    v = np.array([[1.0, 0.0]], dtype=np.float32)
    observations(t, 0, [detection(0, 10)], v)
    for stamp in (0.1, 0.2, 0.4, 0.5):
        observations(t, stamp, [], np.empty((0, 2)))
    assert not t.context.entries
    later = [detection(0, 10)]
    observations(t, 0.6, later, v)
    assert later[0].instance_id == 2


@pytest.mark.parametrize(
    "box,vector", [((100, 10, 140, 50), [1.0, 0.0]), ((10, 10, 50, 50), [0.0, 1.0])]
)
def test_position_or_appearance_mismatch_creates_new_identity(box, vector):
    t = InstanceTracks(Tracking(context_retention_sec=1))
    observations(t, 0, [detection(0, 10)], np.array([[1.0, 0.0]]))
    observations(t, 0.1, [], np.empty((0, 2)))
    d = detection(0, 10)
    d.bbox_xyxy = box
    observations(t, 0.2, [d], np.array([vector]))
    assert d.instance_id == 2 and 1 in t.context.entries


def test_global_byte_budget_and_timestamp_reset():
    c = Tracking(context_retention_sec=1, context_byte_budget=3104)
    store = TemporalContextStore(c)
    store.begin(0.1)
    v = np.ones(768, dtype=np.float32) / np.sqrt(768)
    for i in range(100):
        store.remember(i, (0, 0, 10, 10), v, 0)
        assert store.payload_bytes <= c.context_byte_budget
    assert list(store.entries) == [99]
    assert not np.shares_memory(v, store.entries[99].embedding)
    assert not store.entries[99].embedding.flags.writeable
    store.begin(-1)
    assert not store.entries and store.events[-1]["event"] == "non_monotonic_time"
    with pytest.raises(ValueError):
        store.begin(float("nan"))


def test_active_identity_has_priority_over_dormant_context():
    t = InstanceTracks(Tracking(context_retention_sec=1))
    v = np.array([[1.0, 0.0]], dtype=np.float32)
    observations(t, 0, [detection(0, 10)], v)
    observations(t, 0.1, [], np.empty((0, 2)))
    # A different, independently verified object appears nearby with a different appearance.
    other = np.array([[0.0, 1.0]], dtype=np.float32)
    d = detection(0, 10)
    observations(t, 0.2, [d], other)
    assert d.instance_id == 2
    d = detection(0, 10)
    observations(t, 0.3, [d], other)
    assert d.instance_id == 2 and 1 in t.context.entries


def test_one_dormant_identity_cannot_be_assigned_to_two_detections():
    t = InstanceTracks(Tracking(context_retention_sec=1))
    v = np.array([[1.0, 0.0]], dtype=np.float32)
    observations(t, 0, [detection(0, 10)], v)
    observations(t, 0.1, [], np.empty((0, 2)))
    later = [detection(0, 10), detection(1, 11)]
    observations(t, 0.2, later, np.repeat(v, 2, axis=0))
    assert [d.instance_id for d in later] == [1, 2]
    assert sum(e["event"] == "reassociated" for e in t.context.events) == 1
