"""Measure the regional SafeFrameManager approval path using synthetic ROI results."""
from argparse import ArgumentParser
from collections import defaultdict
from time import perf_counter
from unittest.mock import patch

import numpy as np

from masking import MaskPolicy, mask_frame
from ocr import OcrResult
from ocr_worker import Scan
from regional import RegionalConfig
from safe_frame import CaptureSource, SafeFrameManager
from sensitive_eval import block
from stage9_profile import report, stats


def measure(paired):
    for width, height, count in ((760, 410, 80), (1920, 1080, 60), (3840, 2160, 35)):
        size = (width, height)
        source = CaptureSource("synthetic", (0, 0, *size), (0, 0, *size))
        manager = SafeFrameManager(source, MaskPolicy(), regional=RegionalConfig())
        frames = [np.full((height, width, 3), 190, np.uint8) for _ in range(2)]
        frames[1][80:84, 250:255] = 120
        value = block("Parola: Demo-Stage9-123!", (55, 65, 220, 25))
        timings, mask = defaultdict(list), defaultdict(list)

        def select_copy(image, findings, size, policy, *, owned=False):
            return mask_frame(image, findings, size, policy, owned=owned and use_owned)

        with patch("safe_frame.mask_frame", select_copy):
            for ident in range((2*count if paired else count)+1):
                use_owned = not paired or ident % 4 in (1, 0)
                mode = "current" if use_owned else "copy_control"
                raw = frames[ident % 2]
                plan = manager.plan(raw)
                bounds = plan.regions or ((0, 0, *size),)
                result = OcrResult((value,), input_sizes=tuple((w, h) for _, _, w, h in bounds), regions=bounds)
                assert manager.queue(ident, perf_counter(), plan=plan) and manager.begin(ident)
                scan = Scan(ident, raw, plan.regions is not None, result, None)
                start = perf_counter()
                assert manager.complete(scan)
                elapsed = (perf_counter()-start)*1000
                if ident:
                    assert scan.regional
                    timings[mode].append(elapsed)
                    mask[mode].append(manager.output().metrics.mask_ms)
                assert np.all(manager.output().image[65:90, 55:275] == 0)
                assert not np.shares_memory(raw, manager.output().image)
        for mode in timings:
            report("copy", size=size, mode=mode, frame_bytes=frames[0].nbytes,
                   approval_ms=stats(timings[mode]), mask_ms=stats(mask[mode]))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    measure(args.paired)


if __name__ == "__main__":
    main()
