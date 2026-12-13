from collections import Counter
import csv
import html
import json
import statistics
from pathlib import Path
from .recorder import write_json
from .schema import detections_of, memory_call_count


def report(run):
    run = Path(run)
    counts = Counter()
    object_counts = []
    tracking_states = Counter()
    context_events = Counter()
    context_peak_bytes = context_peak_count = 0
    verification_triggers = Counter()
    reasons = Counter()
    candidate_counts = []
    geometry_pairs = 0
    memory_verification_calls = 0
    winning_references = Counter()
    object_checks = Counter()
    segmentation_calls = spatial_support_calls = 0
    foreground_audit = Counter()
    geometry_reasons = Counter()
    verification_methods = Counter()
    max_references = 0
    max_found_cosine = None
    truncated_proposals = 0
    score_sum = score_count = 0
    for line in (run / "predictions.jsonl").open():
        p = json.loads(line)
        counts[p["status"]] += 1
        support = p.get("object_support", {})
        object_checks.update(c["status"] for c in support.get("candidates", []))
        segmentation_calls += support.get("segmentation_calls", 0)
        spatial_support_calls += support.get("spatial_model_calls", 0)
        memory_verification_calls += memory_call_count(p)
        objects = detections_of(p)
        object_counts.append(len(objects))
        if p["status"] == "FOUND":
            winning_references.update(d.get("matched_memory_id") for d in objects)
        tracking_states.update([p.get("tracking", {}).get("state", "disabled")])
        context = p.get("tracking", {}).get("temporal_context", {})
        context_events.update(e["event"] for e in context.get("events", []))
        context_peak_bytes = max(context_peak_bytes, context.get("payload_bytes", 0))
        context_peak_count = max(context_peak_count, context.get("retained_count", 0))
        trigger = p.get("tracking", {}).get("verification_trigger")
        if trigger:
            verification_triggers.update([trigger])
        reasons[p["decision_reason"]] += 1
        candidate_counts.append(p["candidate_count"])
        geometry_pairs += len(p.get("verified_pairs", []))
        verification_methods.update(
            v.get("method", "efficientloftr") for v in p.get("verified_pairs", [])
        )
        geometry_reasons.update(v["geometry"]["reason"] for v in p.get("verified_pairs", []))
        for pair in p.get("verified_pairs", []):
            audit = pair["geometry"].get("diagnostics", {}).get("reference_foreground")
            if audit:
                foreground_audit["audited_pairs"] += 1
                foreground_audit["foreground_passed"] += bool(audit["geometry"]["accepted"])
                foreground_audit["baseline_passed_foreground_failed"] += bool(
                    pair["geometry"]["accepted"] and not audit["geometry"]["accepted"]
                )
        max_references = max(max_references, p.get("active_reference_count", 0))
        if p["status"] == "FOUND" and p["dino_cosine"] is not None:
            max_found_cosine = max(
                p["dino_cosine"], max_found_cosine if max_found_cosine is not None else -1
            )
        truncated_proposals += bool(p.get("proposal_diagnostics", {}).get("hit_token_limit"))
        if p["dino_cosine"] is not None:
            score_sum += p["dino_cosine"]
            score_count += 1
    event_rows = [json.loads(line) for line in (run / "memory_events.jsonl").open()]
    events = Counter(e["event_type"] for e in event_rows)
    gates = Counter(
        e.get("evidence", {}).get("failed_gate")
        for e in event_rows
        if e.get("evidence", {}).get("failed_gate")
    )
    manifest_path = run / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    totals, n = Counter(), 0
    durations = []
    timings = run / "frame_timings.csv"
    if timings.exists():
        for row in csv.DictReader(timings.open()):
            n += 1
            if row.get("total_frame_ms"):
                durations.append(float(row["total_frame_ms"]))
            for key, value in row.items():
                if key.endswith("_ms") and value not in (None, ""):
                    totals[key] += float(value)
    result = dict(
        mode=manifest.get("mode"),
        processed_frames=sum(counts.values()),
        detected_instances=sum(object_counts),
        max_detections_per_frame=max(object_counts, default=0),
        detection_count_distribution=dict(Counter(object_counts)),
        geometry_attempt_reasons=dict(geometry_reasons),
        verification_methods=dict(verification_methods),
        reference_foreground_audit=dict(foreground_audit),
        object_support=dict(
            statuses=dict(object_checks),
            segmentation_calls=segmentation_calls,
            spatial_model_calls=spatial_support_calls,
        ),
        memory_diagnostics=dict(
            accepted=events["ACCEPTED"],
            temporal_verification_calls=memory_verification_calls,
            winning_references=dict(winning_references),
            admission_paths=dict(
                Counter(
                    e.get("evidence", {}).get("admission_path", "legacy")
                    for e in event_rows
                    if e["event_type"] == "ACCEPTED"
                )
            ),
            max_active_references=max_references,
            max_found_cosine=max_found_cosine,
            failed_gates=dict(gates),
            admission_thresholds=manifest.get("configuration", {}).get("memory", {}),
            warning="Dynamic mode admitted no new reference; it did not exercise an expanded bank."
            if manifest.get("mode") == "dynamic" and not events["ACCEPTED"]
            else None,
        ),
        counts=dict(counts),
        tracking_states=dict(tracking_states),
        temporal_context=dict(
            events=dict(context_events),
            peak_payload_bytes=context_peak_bytes,
            peak_retained_count=context_peak_count,
        ),
        verification_triggers=dict(verification_triggers),
        memory_events=dict(events),
        mean_cosine=score_sum / score_count if score_count else None,
        mean_timings_ms={k: v / n for k, v in totals.items()} if n else {},
        accuracy_metrics=None,
        note="Ground truth yok; doğruluk metrikleri hesaplanmadı.",
        decision_reasons=dict(reasons),
        candidate_count_distribution=dict(Counter(candidate_counts)),
        geometry_pairs=geometry_pairs,
        total_verification_calls=geometry_pairs + memory_verification_calls,
        proposal_token_limit_frames=truncated_proposals,
    )
    if durations:
        ordered = sorted(durations)
        result["latency_ms"] = dict(
            median=statistics.median(ordered),
            p95=ordered[round(0.95 * (len(ordered) - 1))],
            max=max(ordered),
        )
        result["frames_over_one_second"] = sum(t > 1000 for t in durations)
        result["stage_time_share"] = {
            k: v / totals["total_frame_ms"] for k, v in totals.items() if k != "total_frame_ms"
        }
    write_json(run / "summary.json", result)
    (run / "summary.html").write_text(
        '<!doctype html><html lang="tr"><meta charset="utf-8">'
        "<title>UAV deney özeti</title><style>body{font:16px system-ui;max-width:960px;margin:3rem auto;background:#f6f8fa;color:#17253c}pre{white-space:pre-wrap;background:white;padding:2rem}</style>"
        "<h1>UAV Reference Matching • Deney özeti</h1><pre>"
        + html.escape(json.dumps(result, ensure_ascii=False, indent=2))
        + "</pre></html>"
    )
    return result
