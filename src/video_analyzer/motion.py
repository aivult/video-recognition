from dataclasses import dataclass
from typing import List

import cv2
from tqdm import tqdm

from .utils import ensure_dir, open_video_capture, frame_to_timestamp


@dataclass
class MotionEvent:
    start_time: float
    end_time: float
    frames: int


def analyze_motion(video_path: str, out_dir: str, min_area: int = 500, activity_threshold: int = 1500) -> List[MotionEvent]:
    out = ensure_dir(out_dir)
    cap, fps, frame_count = open_video_capture(video_path)

    mog2 = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=16, detectShadows=True)

    in_motion = False
    start_idx = 0
    events: List[MotionEvent] = []

    pbar = tqdm(total=frame_count if frame_count > 0 else None, desc="Motion analysis")
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fg = mog2.apply(frame)
        # Remove noise
        fg = cv2.medianBlur(fg, 5)
        _, thresh = cv2.threshold(fg, 127, 255, cv2.THRESH_BINARY)

        # Count active pixels (rough motion magnitude proxy)
        activity = int(cv2.countNonZero(thresh))

        if activity > activity_threshold and not in_motion:
            in_motion = True
            start_idx = idx
        elif activity <= activity_threshold and in_motion:
            in_motion = False
            end_idx = idx
            events.append(
                MotionEvent(
                    start_time=frame_to_timestamp(start_idx, fps),
                    end_time=frame_to_timestamp(end_idx, fps),
                    frames=end_idx - start_idx,
                )
            )

        idx += 1
        pbar.update(1)

    # Close a trailing motion segment if video ended "in motion"
    if in_motion:
        events.append(
            MotionEvent(
                start_time=frame_to_timestamp(start_idx, fps),
                end_time=frame_to_timestamp(idx, fps),
                frames=idx - start_idx,
            )
        )

    pbar.close()
    cap.release()

    data = {
        "video": video_path,
        "fps": fps,
        "frame_count": frame_count,
        "min_area": min_area,
        "activity_threshold": activity_threshold,
        "events": [e.__dict__ for e in events],
    }
    (out / "motion.json").write_text(__import__("json").dumps(data, indent=2), encoding="utf-8")
    return events

