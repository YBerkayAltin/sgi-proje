"""Aggregate the individual Stage 10A JSONL trials without rerunning them."""
from collections import Counter, defaultdict
import json
from statistics import fmean

from bench_common import RESULTS, stats


def read(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def resources(rows):
    samples = [sample for row in rows for sample in row["samples"]]
    keys = {key for sample in samples for key in sample if key != "seconds"}
    result = {key: stats(sample[key] for sample in samples if sample.get(key) is not None) for key in sorted(keys)}
    for key, data in result.items():
        data["peak"] = max((sample[key] for sample in samples if sample.get(key) is not None), default=None)
    result["process_cpu_pct_one_core"] = stats(row["process_cpu_pct_one_core"] for row in rows)
    result["process_cpu_pct_host_capacity"] = stats(row["process_cpu_pct_host_capacity"] for row in rows)
    return result


def capture(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["type"] == "capture":
            groups[(tuple(row["size"]), row["target_fps"], row["motion"], row["backend"])].append(row)
    return {"status": rows[-1]["type"], "set_up": [r for r in rows if r["type"] in ("environment", "adapter", "skip")],
            "cases": [{"size": size, "target_fps": fps, "motion": motion, "backend": backend,
                       "runs": len(items), "delivered_fps": fmean(x["delivered_fps"] for x in items),
                       "new_pixel_fps": fmean(x["new_pixel_fps"] for x in items),
                       "pixel_duplicates": sum(x["pixel_duplicates"] for x in items),
                       "timestamp_duplicates": sum(x["timestamp_duplicates"] for x in items) if backend == "dxcam" else None,
                       "target_slots_without_delivery": sum(x["target_slots_without_delivery"] for x in items),
                       "unseen_paints": sum(x["unseen_paints_between_observed_ids"] for x in items),
                       "read_ms": stats(f["read_ms"] for x in items for f in x["frames"]),
                       "dxgi_acquire_ms": stats(ms for x in items for ms, success in x["dxgi_capture_attempts"] if success),
                       "paint_to_read_ms": stats(f["paint_to_read_ms"] for x in items for f in x["frames"]
                                                 if not f["pixel_duplicate"] and f["paint_to_read_ms"] is not None),
                       "new_present_to_read_ms": stats(f["present_to_read_ms"] for x in items for f in x["frames"]
                                                       if not f["pixel_duplicate"] and f["present_to_read_ms"] is not None),
                       "resources": resources([x["resources"] for x in items])}
                      for (size, fps, motion, backend), items in sorted(groups.items())]}


def ocr(rows):
    warm = defaultdict(list)
    resource_rows = defaultdict(list)
    quality = defaultdict(list)
    cold = []
    for row in rows:
        if row.get("type") == "warm":
            warm[row["case"]].append(row)
        elif row.get("type") == "warm_resources":
            resource_rows[row["case"]].append(row)
        elif row.get("type") == "cold":
            cold.append({key: value for key, value in row.items() if key != "blocks"})
        elif row.get("type") == "cold_resources":
            resource_rows["cold"].append(row)
        elif "categories" in row:
            quality[row["series"]].append(row)
    report = {}
    for series, scenes in quality.items():
        counts = Counter()
        for scene in scenes:
            for score in scene["categories"].values():
                counts.update(score)
        tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
        report[series] = {"scenes": len(scenes), **counts,
                          "precision": tp / (tp + fp) if tp + fp else None,
                          "recall": tp / (tp + fn) if tp + fn else None,
                          "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
                          "approval_ms": stats(scene["e2e_ms"] for scene in scenes if scene["e2e_ms"] is not None),
                          "regional_attempts": sum(attempt["kind"] == "region" for scene in scenes for attempt in scene["attempts"]),
                          "rejected_attempts": sum(not attempt["accepted"] for scene in scenes for attempt in scene["attempts"]),
                          **{key: sum(scene[key] for scene in scenes) for key in
                             ("gold", "covered", "partial", "uncovered", "recognized", "normal_covered", "normal_total")}}
    fields = "wall_ms", "ocr_ms", "synchronized_prediction_ms", "detection_ms", "recognition_ms"
    return {"status": rows[-1].get("type"), "settings": rows[0], "cold": cold,
            "warm": {key: {field: stats(row[field] for row in group if field in row) for field in fields}
                     for key, group in warm.items()}, "quality": report,
            "resources": {key: resources(group) for key, group in resource_rows.items()}}


def iou(a, b):
    x, y, w, h = a
    p, q, u, v = b
    area = max(0, min(x+w, p+u) - max(x, p)) * max(0, min(y+h, q+v) - max(y, q))
    return area / (w*h + u*v - area)


def comparable(rows):
    cases = {}
    latest = None
    for row in rows:
        if row.get("type") == "warm" and row["repeat"] == 0:
            cases[row["case"]] = row["blocks"]
        elif row.get("type") == "replay_settings":
            latest = None
        elif row.get("type") == "replay_scan":
            latest = row["blocks"]
        elif row.get("series", "").endswith("_full") and latest is not None:
            cases[row["scene"]] = latest
            latest = None
    return cases


def compare(cpu, candidate):
    cpu, candidate = comparable(cpu), comparable(candidate)
    overlap, edge_shift, confidence = [], [], []
    count = Counter()
    for key in sorted(cpu.keys() & candidate.keys()):
        count["inputs"] += 1
        count["cpu_blocks"] += len(cpu[key])
        count["candidate_blocks"] += len(candidate[key])
        remaining = list(candidate[key])
        for baseline in cpu[key]:
            matches = [(iou(baseline["bounds"], b["bounds"]), idx) for idx, b in enumerate(remaining)
                       if b["text_sha256"] == baseline["text_sha256"]]
            if not matches:
                continue
            score, index = max(matches)
            other = remaining.pop(index)
            count["matched_by_text"] += 1
            count["exact_bounds"] += baseline["bounds"] == other["bounds"]
            overlap.append(score)
            edges = [(x, y, x+w, y+h) for x, y, w, h in (baseline["bounds"], other["bounds"])]
            edge_shift.append(max(abs(a - b) for a, b in zip(*edges)))
            confidence.append(abs(baseline["confidence"] - other["confidence"]))
    return {**count, "matched_iou": stats(overlap), "max_box_edge_delta_px": stats(edge_shift),
            "worst_box_edge_delta_px": max(edge_shift, default=None), "confidence_delta": stats(confidence),
            "worst_confidence_delta": max(confidence, default=None)}


def main():
    summary = {}
    path = RESULTS / "capture.jsonl"
    if path.exists():
        summary["capture"] = capture(read(path))
    runs = {p.stem[4:]: read(p) for p in sorted(RESULTS.glob("ocr_*.jsonl")) if p.stat().st_size}
    measurements = {key: ocr(rows) for key, rows in runs.items()}
    summary["ocr"] = measurements
    if "cpu2" in runs:
        summary["coordinate_text_comparison"] = {key: compare(runs["cpu2"], rows)
                                                  for key, rows in runs.items() if key != "cpu2" and
                                                  (measurements[key]["warm"] or measurements[key]["quality"])}
    (RESULTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
