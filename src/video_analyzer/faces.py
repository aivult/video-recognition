from pathlib import Path
from typing import List

import cv2
from tqdm import tqdm

from .utils import ensure_dir, open_video_capture, frame_to_timestamp, draw_box


def detect_faces(
    video_path: str,
    out_dir: str,
    sample_every_sec: float = 1.0,
    blur: bool = False,
) -> List[dict]:
    out = ensure_dir(out_dir)
    cap, fps, frame_count = open_video_capture(video_path)

    if fps <= 0:
        raise ValueError("FPS is zero; cannot sample by seconds")

    step = max(1, int(round(sample_every_sec * fps)))
    cascade = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
    if cascade.empty():
        raise RuntimeError("Failed to load Haar cascade for face detection")

    results: List[dict] = []
    idx = 0
    pbar = tqdm(total=frame_count if frame_count > 0 else None, desc="Face detection")
    while True:
        ret = cap.grab()
        if not ret:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

            face_list = []
            for (x, y, w, h) in faces:
                if blur:
                    face_roi = frame[y:y+h, x:x+w]
                    face_roi = cv2.GaussianBlur(face_roi, (31, 31), 0)
                    frame[y:y+h, x:x+w] = face_roi
                draw_box(frame, (x, y, w, h), (0, 255, 255), label="face")
                face_list.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h)})

            ts = frame_to_timestamp(idx, fps)
            out_path = out / f"faces_{idx:08d}_t{ts:010.3f}.jpg"
            cv2.imwrite(str(out_path), frame)
            results.append({"frame": idx, "time": ts, "faces": face_list, "image": str(out_path)})

        idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()

    (out / "faces.json").write_text(__import__("json").dumps(results, indent=2), encoding="utf-8")
    return results

