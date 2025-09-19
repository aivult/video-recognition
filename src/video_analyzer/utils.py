import json
import os
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


def ensure_dir(path: str | os.PathLike) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj, path: str | os.PathLike) -> None:
    p = Path(path)
    if p.parent:
        p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def open_video_capture(video_path: str) -> Tuple[cv2.VideoCapture, float, int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    return cap, fps, frame_count


def frame_to_timestamp(frame_idx: int, fps: float) -> float:
    if fps <= 0:
        return 0.0
    return frame_idx / fps


def draw_box(img, box, color=(0, 255, 0), label: Optional[str] = None):
    x, y, w, h = box
    cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
    if label:
        cv2.putText(img, label, (x, max(0, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_landmarks_norm(img, points01: Optional[np.ndarray], color=(0, 255, 0), radius: int = 1):
    if points01 is None:
        return
    h, w = img.shape[:2]
    for p in np.asarray(points01):
        x = int(np.clip(p[0], 0, 1) * w)
        y = int(np.clip(p[1], 0, 1) * h)
        cv2.circle(img, (x, y), radius, color, -1)


def put_multiline_text(img, text: str, org=(10, 20), color=(255, 255, 255)):
    x, y = org
    for i, line in enumerate(text.splitlines()):
        cv2.putText(img, line, (x, y + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
