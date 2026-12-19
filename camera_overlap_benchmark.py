"""Compare camera identity protection using labeled composites of public fixture people."""
from dataclasses import replace
from contextlib import closing
import json
from statistics import quantiles
from time import perf_counter

import cv2
import numpy as np

from camera_candidates import HybridYoloSam2Tracker, YoloInstancePersonTracker, YoloInstanceTrackerConfig
from camera_demo import DEFAULT_OPEN_SAMPLES
from camera_privacy import CameraPrivacySession
from camera_session import (_configure_tracker, create_camera_tracker, create_cuda_yolo_detector,
                            real_background_camera_privacy_config)
from face_identity import FaceIdentityVerifier
from sam2_tracker import TrackerPrompt


SIZE = (640, 360)


def _people(detector):
    image = cv2.imread(str(DEFAULT_OPEN_SAMPLES[0]))
    if image is None:
        raise RuntimeError("Public bus.jpg fixture is missing.")
    result = detector.scan(1, image, include_masks=True, qr_fallback=False)
    hits = sorted((h for h in result.hits if h.label == "person" and h.mask is not None),
                  key=lambda h: h.bounds[2] * h.bounds[3], reverse=True)
    if len(hits) < 2:
        raise RuntimeError("Need two fixture people.")
    sprites = []
    for hit in hits[:2]:
        x, y, w, h = hit.bounds
        shape = (round(246 * w / h), 246)
        sprites.append((cv2.resize(image[y:y+h, x:x+w], shape),
                        cv2.resize(hit.mask[y:y+h, x:x+w].astype("uint8"), shape,
                                   interpolation=cv2.INTER_NEAREST).astype(bool)))
    return sprites


def _frame(sprites, target, entrant, tick):
    image = np.full((SIZE[1], SIZE[0], 3), (145, 174, 192), dtype="uint8")
    # A small change guarantees that the detector's same-frame cache cannot inflate FPS.
    image[:6, :10] = tick % 255
    other = np.zeros(image.shape[:2], dtype=bool)
    for (pixels, alpha), left, mask in zip(sprites, (target, entrant), (None, other)):
        if left is None:
            continue
        h, w = alpha.shape
        image[90:90+h, left:left+w][alpha] = pixels[alpha]
        if mask is not None:
            mask[90:90+h, left:left+w] = alpha
    return image, other


def run():
    detector = create_cuda_yolo_detector()
    sprites = _people(detector)
    hybrid = create_camera_tracker()
    if not isinstance(hybrid, HybridYoloSam2Tracker):
        raise RuntimeError("SAM 2 backend did not load.")
    with closing(hybrid):
        return _compare(detector, sprites, hybrid)


def _compare(detector, sprites, hybrid):
    _configure_tracker(hybrid, clear_room=True)
    baseline = YoloInstancePersonTracker(YoloInstanceTrackerConfig(allow_bystander_overlap=True, max_frame_gap=6),
                                         face_verifier=FaceIdentityVerifier())
    config = real_background_camera_privacy_config(style="solid", object_style="solid", feather=0)
    scenarios = {
        "enter": [(245, None)] * 6 + [(245, x) for x in [480, 456, 431, 405, 385, 370] * 3],
        "cross": [(245, None)] * 6 + [(245, x) for x in range(470, 27, -16)] + [(245, None)] * 6,
        "replace": [(245, None)] * 6 + [(None, 245)] * 16 + [(245, None)] * 6,
    }
    report = {}
    for name, sequence in scenarios.items():
        frames = [_frame(sprites, *locations, tick) for tick, locations in enumerate(sequence)]
        start, _ = frames[0]
        initial = detector.scan(1, start, include_masks=True, qr_fallback=True)
        person = max((h for h in initial.hits if h.label == "person"), key=lambda h: h.score)
        prompt = TrackerPrompt(box=person.bounds)
        for key, tracker in (("baseline", baseline), ("adaptive_sam2", hybrid)):
            tracker.reset()
            session = CameraPrivacySession(SIZE, detector, tracker,
                                           replace(config, localize_identity_hold=key == "adaptive_sam2"))
            assert not session.select_target(1, start, prompt).opaque, (name, key, tracker.last_diagnostic_reason)
            initial_attempts = len(getattr(tracker, "sam2_refresh_times_ms", ()))
            initial_successes = getattr(tracker, "refresh_count", 0)
            times, leaks, opaque, held, bg_changed, bystander_frames = [], 0, 0, 0, 0, 0
            leak_details = []
            for frame_id, (image, other) in enumerate(frames[1:], 2):
                t = perf_counter()
                out = session.process_frame(frame_id, image)
                times.append(perf_counter() - t)
                bystander_frames += bool(other.any())
                visible = int(np.count_nonzero(np.all(out.image == image, axis=2) & other))
                leaks += bool(visible)
                if visible:
                    leak_details.append((frame_id, out.reason, visible))
                opaque += out.opaque
                held += out.reason == "identity_hold"
                bg_changed += not np.array_equal(out.image[10:35, 25:100], image[10:35, 25:100])
            report[f"{name}/{key}"] = {
                "fps": round(len(times) / sum(times), 2),
                "p95_ms": round(1000 * quantiles(times, n=20, method="inclusive")[-1], 2),
                "wrong_person_visible_frames": leaks, "frames_with_bystander": bystander_frames,
                "leak_details": leak_details,
                "opaque_frames": opaque, "local_hold_frames": held, "background_changed_frames": bg_changed,
                "sam2_attempts_after_enrollment": len(getattr(tracker, "sam2_refresh_times_ms", ())) - initial_attempts,
                "sam2_accepted_after_enrollment": getattr(tracker, "refresh_count", 0) - initial_successes,
            }
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
