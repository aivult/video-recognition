from dataclasses import dataclass
from typing import List

import cv2
import numpy as np
from tqdm import tqdm

from .utils import ensure_dir, open_video_capture, frame_to_timestamp


@dataclass
class SceneCut:
    frame: int
    time: float
    score: float


def _hist_score(prev, curr) -> float:
    # Use HSV hist + correlation as similarity; convert to distance-like score
    prev_hsv = cv2.cvtColor(prev, cv2.COLOR_BGR2HSV)
    curr_hsv = cv2.cvtColor(curr, cv2.COLOR_BGR2HSV)
    hist_size = [32, 32]
    ranges = [0, 180, 0, 256]
    prev_hist = cv2.calcHist([prev_hsv], [0, 1], None, hist_size, ranges)
    curr_hist = cv2.calcHist([curr_hsv], [0, 1], None, hist_size, ranges)
    cv2.normalize(prev_hist, prev_hist, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(curr_hist, curr_hist, 0, 1, cv2.NORM_MINMAX)
    corr = cv2.compareHist(prev_hist, curr_hist, cv2.HISTCMP_CORREL)
    # Convert correlation (1 = identical, -1 = opposite) to a cut score (higher means more different)
    score = 1.0 - max(-1.0, min(1.0, corr))
    return float(score)


def detect_scenes(video_path: str, out_dir: str, cut_threshold: float = 0.35, save_thumbs: bool = True) -> List[SceneCut]:
    out = ensure_dir(out_dir)
    cap, fps, frame_count = open_video_capture(video_path)

    cuts: List[SceneCut] = []
    prev = None
    idx = 0
    pbar = tqdm(total=frame_count if frame_count > 0 else None, desc="Scene detection")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if prev is not None:
            score = _hist_score(prev, frame)
            if score >= cut_threshold:
                t = frame_to_timestamp(idx, fps)
                cuts.append(SceneCut(frame=idx, time=t, score=score))
                if save_thumbs:
                    cv2.imwrite(str(out / f"scene_{idx:08d}_t{t:010.3f}.jpg"), frame)
        prev = frame
        idx += 1
        pbar.update(1)
    pbar.close()
    cap.release()

    data = {
        "video": video_path,
        "fps": fps,
        "frame_count": frame_count,
        "cut_threshold": cut_threshold,
        "cuts": [c.__dict__ for c in cuts],
    }
    (out / "scenes.json").write_text(__import__("json").dumps(data, indent=2), encoding="utf-8")
    return cuts

