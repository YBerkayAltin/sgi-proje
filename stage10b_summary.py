"""Aggregate the numeric Stage 10B run records without reading screen pixels."""
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median, quantiles


RESULTS = Path(__file__).resolve().with_name("stage10b_results")


def distribution(values):
    data = [v for v in values if v is not None]
    if not data:
        return None
    return {"n": len(data), "median": median(data),
            "p95": quantiles(data, n=20, method="inclusive")[18] if len(data) > 1 else data[0],
            "max": max(data)}


def read(path):
    rows = defaultdict(list)
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # An interrupted process can leave a partial final record.
        if "kind" in row:
            rows[row["kind"]].append(row)
    return rows


def summarize(rows):
    if not rows["environment"]:
        return {"status": "not_started"}
    env, = rows["environment"]
    confirmed = {r["token"]: r for r in rows["approval"] if r.get("masks")}
    offset = rows["clock"][0]["offset"] if rows["clock"] else None
    visible = [(r["browser_ms"]/1000 + offset, r["token"]) for r in rows["video_frame"]] if offset is not None else []
    first_seen = {}
    for at, key in visible:
        first_seen.setdefault(key, at)
    unsafe = {r["token"] for r in rows["approval"] if r.get("missing")}
    unsafe.update(r["token"] for r in rows["video_observed"] if not r["verified"])
    phase_times = defaultdict(dict)
    for row in rows["phase"]:
        phase_times[row["name"]][row["edge"]] = row["at"]

    def period(a, b):
        interval = b-a
        entries = [r for r in rows["capture_sample"] if a <= r["at"] <= b]
        approved = [r for r in rows["approval"] if a <= r["at"] <= b]
        delta = entries[-1]["at"]-entries[0]["at"] if len(entries) > 1 else 0
        videos = [key for at, key in visible if a <= at <= b]
        videos_safe = {key for key, at in first_seen.items() if a <= at <= b and key in confirmed and key not in unsafe}
        valid_rates = delta > 0 and entries[-1]["captures"] >= entries[0]["captures"]
        return {"seconds": interval, "capture_fps": (entries[-1]["captures"]-entries[0]["captures"])/delta if valid_rates else None,
                "different_fps": (entries[-1]["distinct"]-entries[0]["distinct"])/delta if valid_rates else None,
                "approval_hz": len(approved)/interval,
                "browser_observations_fps": len(videos)/interval,
                "browser_distinct_verified_fps": len(videos_safe)/interval,
                "browser_distinct_verified": len(videos_safe)}

    phases = {name: period(edges["start"],edges["end"]) for name,edges in phase_times.items()
              if "start" in edges and "end" in edges and edges["end"] > edges["start"]}
    events = {r["token"]: r for r in rows["event"]}
    event_results = [{"scenario": events[r["token"]]["name"], **r} for r in rows["video_observed"]]
    steady = [r for r in event_results if r["scenario"] not in ("initial_content", "worker_crash", "source_change")]
    first = next((r["at"] for r in rows["event"] if r["name"] == "typing"), None)
    end = next((r["at"] for r in rows["event"] if r["name"] == "source_change"), None)
    active = [r for r in rows["ocr"] if first is not None and end is not None and first <= r["at"] < end and not r["error"]]
    proc = {}
    for name in ("app", "browser", "ocr_worker"):
        proc[name] = {field: distribution(r["groups"].get(name, {}).get(field) for r in rows["cpu_ram"])
                      for field in ("cpu_pct_one_core", "rss_mib")}
    return {"status": (rows["finish"] or [{"status":"incomplete"}])[-1]["status"], "environment": env,
            "startup": (rows["startup"] or [None])[0], "clock": (rows["clock"] or [None])[0],
            "phases": phases, "active": period(first,end) if first is not None and end is not None else None,
            "ocr_jobs": len(rows["job"]), "ocr_active_ms": distribution(r["elapsed_ms"] for r in active),
            "ocr_full_ms": distribution(r["elapsed_ms"] for r in active if any(w == env["size"][0] for w,h in r["regions"])),
            "ocr_small_ms": distribution(r["elapsed_ms"] for r in active if r["regions"] and
                                         sum(w*h for w,h in r["regions"]) < env["size"][0]*env["size"][1]/4),
            "steady_event_video_ms": distribution(r["event_to_video_ms"] for r in steady),
            "steady_event_verified_video_ms": distribution(r["event_to_video_ms"] for r in steady if r["verified"]),
            "steady_event_approval_ms": distribution(r["event_to_approval_ms"] for r in steady),
            "total_approvals": len(rows["approval"]), "browser_distinct_observed": len({k for _,k in visible if k in confirmed}),
            "browser_unknown_tokens": sorted({k for _,k in visible if k and k not in confirmed}),
            "browser_observers": sorted({r.get("method", "rvfc") for r in rows["video_frame"]}),
            "mask_misses": [{"token":r["token"], "scenario":events.get(r["token"],{}).get("name"),
                             "categories":r["missing"], "masks":r["masks"]}
                            for r in rows["approval"] if r.get("missing")],
            "event_results": event_results,
            "processes": proc, "gpu": {key: distribution(r[key] for r in rows["gpu_resource"])
                                       for key in ("gpu_pct", "vram_mib")},
            "crash_recovery": rows["crash_recovery"], "video_probe_failures": rows["video_probe_failure"]}


if __name__ == "__main__":
    runs = {p.stem:summarize(read(p)) for p in sorted(RESULTS.glob("*_*.jsonl"))
            if p.stem.startswith(("mss-", "dxcam-", "endurance_"))}
    (RESULTS/"live_summary.json").write_text(json.dumps(runs, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                                             encoding="utf-8")
    tests = []
    for p in sorted(RESULTS.glob("*.txt")):
        if p.name.endswith("stderr.txt"):
            continue
        transcript = p.read_text(encoding="utf-8-sig", errors="replace")
        summary = next((line for line in reversed(transcript.splitlines())
                        if re.search(r"\d+ (passed|failed|skipped)", line)), None)
        tests.append({"path":p.name, "summary":summary, "output": transcript})
    (RESULTS/"tests.json").write_text(json.dumps(tests, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
