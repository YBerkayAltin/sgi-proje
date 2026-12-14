"""Summarize stream intervals without counting repeated composited frames."""
import json
from pathlib import Path

from stage10b_summary import distribution


def summarize(rows):
    def kind(name):
        return [row for row in rows if row.get("kind") == name]

    env, = kind("environment")
    phase = [row for row in kind("phase") if row["name"] == "stream30"]
    if len(phase) != 2:
        return None
    start, end = (row["at"] for row in phase)
    duration = end - start
    clock, = kind("clock")
    events = {row["token"]: row["at"] for row in kind("event") if row["name"] == "stream30"}
    caps = [row for row in kind("capture_sample") if start <= row["at"] < end]
    ocr = [row for row in kind("ocr") if start <= row["at"] < end]
    jobs = {row["frame"]: row["at"] for row in kind("job")}
    approvals = {row["token"]: row for row in kind("approval") if row["token"] in events}
    published = {row["token"] for row in kind("publication_trace") if row["token"] in events and row["at"] < end}
    video = {}
    for row in kind("video_frame"):
        token = row["token"]
        at = row["browser_ms"]/1000 + clock["offset"]
        if start <= at < end and token in published and token in approvals:
            video.setdefault(token, at)
    latencies = [(at - events[token])*1000 for token, at in video.items()]
    times = [start, *sorted(video.values()), end]
    gpu = [row for row in kind("gpu_resource") if start <= row["at"] < end]
    resources = [row["groups"] for row in kind("cpu_ram") if start <= row["at"] < end]
    mask_cover = {key: sum(row["masks"][key] for token, row in approvals.items() if token in published)
                  for key in ("full", "partial", "uncovered")}
    finish = kind("finish")
    return {
        "duration_s": duration,
        "input_distinct_fps": len(events) / duration,
        "capture_fps": (caps[-1]["captures"] - caps[0]["captures"]) / (caps[-1]["at"] - caps[0]["at"]) if len(caps) >= 2 else None,
        "raw_distinct_fps": (caps[-1]["distinct"] - caps[0]["distinct"]) / (caps[-1]["at"] - caps[0]["at"]) if len(caps) >= 2 else None,
        "approved_distinct_fps": len(published) / duration,
        "browser_distinct_masked_fps": len(video) / duration,
        "freeze_s": max(b-a for a, b in zip(times, times[1:])),
        "browser_delay_ms": distribution(latencies),
        "ocr_ms": distribution([row["elapsed_ms"] for row in ocr]),
        "visual_ms": distribution([row["visual_ms"] for row in ocr if row["visual_ms"] is not None]),
        "worker_elapsed_ms": distribution([(row["worker_end"] - row["worker_start"])*1000 for row in ocr
                                            if row.get("worker_start") and row.get("worker_end")]),
        "worker_delivery_ms": distribution([(row["worker_start"] - jobs[row["frame"]])*1000 for row in ocr
                                             if row.get("worker_start") and row["frame"] in jobs]),
        "ocr_mean_input_pixels": sum(sum(w*h for w, h in row["regions"]) for row in ocr)/len(ocr) if ocr else None,
        "mask_boxes": mask_cover,
        "rejections": sum(start <= row["at"] < end for row in kind("approval_rejected")),
        "first_approved_ms": next((row["first_approval_ms"] for row in kind("startup")), None),
        "gpu_pct": distribution([row["gpu_pct"] for row in gpu]),
        "vram_peak_mib": max((row["vram_mib"] for row in gpu), default=None),
        "resource_groups": resources,
        "size": env["size"],
        "status": finish[0]["status"] if finish else "incomplete",
    }


def main():
    result = {}
    for path in sorted(Path("stage15_results").glob("*.jsonl")):
        try:
            rows = [json.loads(line) for line in path.read_text("utf-8-sig").splitlines() if line]
            if any(row.get("kind") == "environment" for row in rows):
                metrics = summarize(rows)
                if metrics:
                    result[path.stem] = metrics
        except (OSError, ValueError):
            continue
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
