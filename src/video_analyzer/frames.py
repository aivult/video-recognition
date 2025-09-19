from pathlib import Path
from typing import Optional

import cv2
from tqdm import tqdm

from .utils import ensure_dir, open_video_capture, frame_to_timestamp


def extract_frames(
    video_path: str,
    out_dir: str,
    interval_sec: Optional[float] = None,
    every_n_frames: Optional[int] = None,
    max_frames: Optional[int] = None,
    jpeg_quality: int = 90,
):
    if (interval_sec is None) == (every_n_frames is None):
        raise ValueError("Specify exactly one of interval_sec or every_n_frames")

    out = ensure_dir(out_dir)
    cap, fps, frame_count = open_video_capture(video_path)

    if every_n_frames is None:
        if fps <= 0:
            raise ValueError("FPS is zero; cannot use interval_sec. Try every_n_frames instead.")
        step = max(1, int(round(interval_sec * fps)))
    else:
        step = max(1, int(every_n_frames))

    saved = 0
    pbar = tqdm(total=frame_count if frame_count > 0 else None, desc="Extracting frames")
    idx = 0
    while True:
        ret = cap.grab()
        if not ret:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            ts = frame_to_timestamp(idx, fps)
            name = f"frame_{idx:08d}_t{ts:010.3f}.jpg"
            out_path = out / name
            cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
            saved += 1
            if max_frames and saved >= max_frames:
                break
        idx += 1
        pbar.update(1)
    pbar.close()
    cap.release()

    index = {
        "video": video_path,
        "fps": fps,
        "frame_count": frame_count,
        "step_frames": step,
        "saved": saved,
    }
    (out / "index.json").write_text(
        __import__("json").dumps(index, indent=2), encoding="utf-8"
    )
    return index

