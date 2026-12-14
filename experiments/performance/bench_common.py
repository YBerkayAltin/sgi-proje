from pathlib import Path
from statistics import fmean, median, quantiles
import sys
from threading import Event, Thread
from time import perf_counter

import psutil
import pynvml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RESULTS = HERE / "performance_results"
sys.path.insert(0, str(ROOT))


def stats(values):
    values = list(values)
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None}
    return {"n": len(values), "mean": fmean(values), "median": median(values),
            "p95": quantiles(values, n=20, method="inclusive")[18] if len(values) > 1 else values[0]}


class Monitor:
    """Sample current-process RAM and whole NVIDIA adapter utilization and memory."""

    def __init__(self, display_counters=None):
        self.display_counters = display_counters

    def __enter__(self):
        self.process = psutil.Process()
        self.gpu = None
        try:
            pynvml.nvmlInit()
            self.gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        except pynvml.NVMLError:
            pass
        self.samples = []
        self.stop = Event()
        self.before = sum(self.process.cpu_times()[:2])
        self.start = perf_counter()
        self.sample()
        self.thread = Thread(target=self.poll, daemon=True)
        self.thread.start()
        return self

    def sample(self):
        usage = memory = None
        if self.gpu is not None:
            try:
                usage = pynvml.nvmlDeviceGetUtilizationRates(self.gpu).gpu
            except pynvml.NVMLError:
                pass
            try:
                memory = pynvml.nvmlDeviceGetMemoryInfo(self.gpu).used / (1024 ** 2)
            except pynvml.NVMLError:
                pass
        windows_gpu = self.display_counters.sample() if self.display_counters is not None else {}
        self.samples.append({"seconds": perf_counter() - self.start,
                             "rss_mib": self.process.memory_info().rss / (1024 ** 2),
                             "nvidia_gpu_pct": usage, "nvidia_vram_mib": memory, **windows_gpu})

    def poll(self):
        while not self.stop.wait(0.2):
            self.sample()

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.sample()
        cpu_pct = 100 * (sum(self.process.cpu_times()[:2]) - self.before) / (perf_counter() - self.start)
        self.data = {"process_cpu_pct_one_core": cpu_pct,
                     "process_cpu_pct_host_capacity": cpu_pct / psutil.cpu_count(), "samples": self.samples}
        if self.gpu is not None:
            pynvml.nvmlShutdown()
