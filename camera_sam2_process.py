"""Isolated SAM 2 inference. The camera and its ONNX CUDA runtime stay in the parent."""
from pathlib import Path
import pickle
from queue import Empty, SimpleQueue
from subprocess import CREATE_NO_WINDOW, DEVNULL, PIPE, Popen
import sys
from threading import Thread
from time import perf_counter

import numpy as np

from sam2_tracker import Sam2TinyTracker, TrackResult, TrackerPrompt, TrackStatus


class CameraSam2Process:
    backend_name = "sam2.1_hiera_tiny_isolated"
    is_real_model = True

    def __init__(self):
        root = Path(__file__).resolve().parent
        self._replies = SimpleQueue()
        self._process = Popen(
            [str(root / ".venv-webcam/Scripts/python.exe"), "-u", "-m", "camera_sam2_process"],
            cwd=root, stdin=PIPE, stdout=PIPE, stderr=DEVNULL, creationflags=CREATE_NO_WINDOW,
        )
        Thread(target=self._receive, daemon=True, name="sgi-sam2-replies").start()
        try:
            if self._replies.get(timeout=30) != "ready":
                raise RuntimeError("SAM 2 process did not start.")
        except BaseException:
            self.close()
            raise

    def _receive(self):
        try:
            while True:
                self._replies.put(pickle.load(self._process.stdout))
        except (EOFError, OSError, ValueError):
            self._replies.put(None)

    def select_target(self, frame_id, image, prompt):
        started = perf_counter()
        try:
            pickle.dump((frame_id, image, prompt), self._process.stdin, protocol=5)
            self._process.stdin.flush()
            result = self._replies.get(timeout=.35)
            if isinstance(result, TrackResult):
                return result
        except (Empty, OSError, ValueError):
            pass
        self.close()
        return TrackResult(frame_id, image.shape[1::-1], TrackStatus.LOST,
                           elapsed_ms=(perf_counter() - started) * 1000,
                           backend=self.backend_name, real_model=True, error="sam2_worker_unavailable")

    def reset(self):
        # Each request selects anew in the child; no mask state crosses requests.
        pass

    def close(self):
        if self._process.poll() is None:
            self._process.kill()
        self._process.wait()
        self._process.stdin.close()
        self._process.stdout.close()


def _serve():
    wire = sys.stdout.buffer
    sys.stdout = sys.stderr
    tracker = Sam2TinyTracker()
    warmup = np.zeros((360, 640, 3), dtype=np.uint8)
    warmup[80:300, 240:400] = (70, 130, 190)
    tracker.select_target(1, warmup, TrackerPrompt(box=(240, 80, 160, 220)))
    tracker.reset()
    pickle.dump("ready", wire, protocol=5)
    wire.flush()
    while True:
        try:
            frame_id, image, prompt = pickle.load(sys.stdin.buffer)
        except EOFError:
            break
        tracker.reset()
        result = tracker.select_target(frame_id, image, prompt)
        pickle.dump(result, wire, protocol=5)
        wire.flush()


if __name__ == "__main__":
    _serve()
