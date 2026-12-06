"""Opt-in local metadata for frame approval. Callers pass coordinates and decision codes only."""
import json
import os
from pathlib import Path
from time import perf_counter


class CoverageDiagnostics:
    def __init__(self, path):
        self.path = Path(path)
        self.started = perf_counter()
        self.last = None
        self.last_at = 0.0
        self.enabled = True

    def __call__(self, event, **data):
        if not self.enabled:
            return
        now = perf_counter()
        signature = (event, {key: value for key, value in data.items()
                             if key not in ("frame_id", "approved_age_ms")})
        if signature == self.last and now - self.last_at < 1:
            return
        self.last, self.last_at = signature, now
        try:
            if self.path.exists() and self.path.stat().st_size >= 4 * 1024 * 1024:
                self.enabled = False
                return
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(event=event, session=self.started, elapsed_ms=round((now-self.started)*1000),
                                             **data), ensure_ascii=False) + "\n")
        except OSError:
            self.enabled = False


def configured_diagnostics():
    path = os.environ.get("SSG_COVERAGE_DIAGNOSTICS")
    return CoverageDiagnostics(path) if path else None
