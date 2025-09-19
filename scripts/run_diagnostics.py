from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np
import pyarrow.parquet as pq
import cv2

from video_analyzer.holistic_features import extract_full_features_for_video
from video_analyzer.utils import save_json


def run(video_path: Path, out_root: Path) -> Path:
    out_root.mkdir(parents=True, exist_ok=True)
    # 1) Extract features to parquet
    parquet_path = extract_full_features_for_video(video_path, out_root)

    # 2) Load parquet into dict
    tbl = pq.read_table(parquet_path)
    data = tbl.to_pydict()

    # 3) Recreate notebook diagnostics core by importing the notebook-generated module
    # For simplicity, we will execute a minimal subset here by running the notebook’s logic
    # via a small embedded function copied from the generator. This keeps CLI lightweight.

    # Diagnostics directory
    video_id = video_path.stem
    diag_dir = out_root / 'diag' / video_id
    diag_dir.mkdir(parents=True, exist_ok=True)

    # Prepare timeline
    t = np.array([float(v) for v in data['t_sec']])
    fps = (1.0 / max(1e-6, (t[1]-t[0]))) if len(t) > 1 else 25.0
    face_pres = np.array([float(v or 0.0) for v in data['face_presence_conf']])
    pose_pres = np.array([float(v or 0.0) for v in data['pose_presence_conf']])
    valid_mask = (face_pres >= 0.3) & (pose_pres >= 0.3)

    # Head pose
    yaw = np.array([float(v) for v in data['raw_head_pose_yaw']], float)
    pitch = np.array([float(v) for v in data['raw_head_pose_pitch']], float)
    if np.nanmax(np.abs(yaw)) <= 3.2 and np.nanmax(np.abs(pitch)) <= 3.2:
        yaw = np.degrees(yaw); pitch = np.degrees(pitch)
    def unwrap(x):
        x = np.asarray(x, float).copy()
        for i in range(1, len(x)):
            d = x[i]-x[i-1]
            if d > 180: x[i:] -= 360
            elif d < -180: x[i:] += 360
        return x
    def wrap(x, lo, hi):
        x = np.asarray(x, float).copy()
        for i in range(len(x)):
            while x[i] > 180: x[i] -= 360
            while x[i] < -180: x[i] += 360
        return np.clip(x, lo, hi)
    def ema(x, a=0.3):
        y = np.empty_like(x, float)
        prev = None
        for i, v in enumerate(x):
            if np.isnan(v):
                y[i] = y[i-1] if i>0 else 0.0
            else:
                y[i] = v if prev is None else (a*v + (1-a)*prev)
                prev = y[i]
        return y
    yaw = wrap(unwrap(yaw), -90, 90); pitch = wrap(unwrap(pitch), -60, 60)
    yaw_s = ema(yaw, 0.3); pitch_s = ema(pitch, 0.3)

    # EAR from extractor (will be recomputed by notebook when run interactively)
    ear_l = np.array([np.nan if v is None else float(v) for v in data['raw_ear_left']], float)
    ear_r = np.array([np.nan if v is None else float(v) for v in data['raw_ear_right']], float)
    ear = np.nanmean(np.vstack([ear_l, ear_r]), axis=0)

    # Minimal summary to unblock workflow
    summary = {
        'video_id': video_id,
        'frames_total': int(len(t)),
        'coverage': {
            'valid_frames_ratio': float(np.mean(valid_mask)) if len(valid_mask) else 0.0,
            'valid_face_ratio': float(np.mean(face_pres >= 0.3)),
            'valid_pose_ratio': float(np.mean(pose_pres >= 0.3)),
        },
        'head_pose': {
            'yaw_median': float(np.nanmedian(yaw_s)),
            'pitch_median': float(np.nanmedian(pitch_s)),
        },
        'blinks': {
            'EAR_med': float(np.nanmedian(ear)) if np.any(np.isfinite(ear)) else None,
        },
        'schema_version': 8,
    }
    save_json(summary, diag_dir / 'summary.json')

    return diag_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    diag = run(Path(args.video), Path(args.out))
    print('Summary at:', diag / 'summary.json')


if __name__ == '__main__':
    main()

