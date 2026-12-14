"""Read engine utilization and memory for a DXGI adapter via Windows PDH."""
import ctypes as c
from ctypes import wintypes as w
import os
import re


class CounterItem(c.Structure):
    _fields_ = [("name", w.LPWSTR), ("status", w.DWORD), ("value", c.c_double)]


class AdapterCounters:
    def __init__(self, luid):
        self.luid = luid.casefold()
        self.pdh = c.WinDLL("pdh")
        self.query = w.HANDLE()
        self.counters = {}
        if self.pdh.PdhOpenQueryW(None, 0, c.byref(self.query)) == 0:
            for label, path in {"engines": r"\GPU Engine(*)\Utilization Percentage",
                                "dedicated": r"\GPU Adapter Memory(*)\Dedicated Usage",
                                "shared": r"\GPU Adapter Memory(*)\Shared Usage"}.items():
                counter = w.HANDLE()
                if self.pdh.PdhAddEnglishCounterW(self.query, c.c_wchar_p(path), 0, c.byref(counter)) == 0:
                    self.counters[label] = counter

    def read(self, label):
        if label not in self.counters:
            return []
        size, count = w.DWORD(), w.DWORD()
        counter = self.counters[label]
        get = self.pdh.PdhGetFormattedCounterArrayW
        get(counter, 0x200, c.byref(size), c.byref(count), None)
        if not size.value:
            return []
        buffer = c.create_string_buffer(size.value)
        if get(counter, 0x200, c.byref(size), c.byref(count), buffer) != 0:
            return []
        return [(x.name, x.value) for x in (CounterItem * count.value).from_buffer(buffer)
                if x.status in (0, 1) and x.name and self.luid in x.name.casefold()]

    def sample(self):
        if not self.query or self.pdh.PdhCollectQueryData(self.query) != 0:
            return {}
        engines, own = {}, {}
        for name, value in self.read("engines"):
            engine = re.search(r"_phys_(\d+)_eng_(\d+)_", name)
            if engine is None:
                continue
            key = engine.groups()
            engines[key] = engines.get(key, 0.) + value
            if name.startswith(f"pid_{os.getpid()}_"):
                own[key] = own.get(key, 0.) + value
        return {"display_gpu_busiest_engine_pct": max(engines.values(), default=None),
                "process_display_gpu_busiest_engine_pct": max(own.values(), default=None),
                **{f"display_gpu_{kind}_mib": sum(v for _, v in values) / (1024 ** 2) if values else None
                   for kind in ("dedicated", "shared") if (values := self.read(kind))}}

    def close(self):
        if self.query:
            self.pdh.PdhCloseQuery(self.query)
