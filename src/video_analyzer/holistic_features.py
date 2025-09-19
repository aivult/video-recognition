from __future__ import annotations

import json
import os
import hashlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm


def _to_list(arr: Optional[np.ndarray]) -> Optional[list]:
    return None if arr is None else arr.tolist()


def _clip01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def _normalize_xy(landmarks, count: int) -> Tuple[np.ndarray, np.ndarray]:
    xs = np.empty((count,), dtype=np.float32)
    ys = np.empty((count,), dtype=np.float32)
    zs = np.empty((count,), dtype=np.float32)
    for i in range(count):
        lm = landmarks[i]
        xs[i] = _clip01(float(lm.x))
        ys[i] = _clip01(float(lm.y))
        zs[i] = float(lm.z)
    xy = np.stack([xs, ys], axis=1)
    return xy, zs


def _iter_videos(input_path: Path) -> Iterable[Path]:
    if input_path.is_file() and input_path.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi"}:
        yield input_path
        return
    for p in sorted(input_path.rglob("*.mp4")):
        yield p


def _indices_from_connections(conns: Iterable[Tuple[int, int]]) -> List[int]:
    s = set()
    for a, b in conns:
        s.add(a); s.add(b)
    return sorted(s)


def build_face_indices() -> Dict[str, Any]:
    try:
        from mediapipe.solutions.face_mesh_connections import (
            FACEMESH_FACE_OVAL,
            FACEMESH_LIPS,
            FACEMESH_LEFT_EYE,
            FACEMESH_RIGHT_EYE,
            FACEMESH_LEFT_EYEBROW,
            FACEMESH_RIGHT_EYEBROW,
            FACEMESH_IRISES,
        )
    except Exception:
        # Fallback to hardcoded common index lists when connections are not importable
        FACEMESH_FACE_OVAL = []
        FACEMESH_LIPS = []
        FACEMESH_LEFT_EYE = []
        FACEMESH_RIGHT_EYE = []
        FACEMESH_LEFT_EYEBROW = []
        FACEMESH_RIGHT_EYEBROW = []
        FACEMESH_IRISES = []

    mapping: Dict[str, Any] = {
        "face_oval_indices": _indices_from_connections(FACEMESH_FACE_OVAL),
        "lips_indices": _indices_from_connections(FACEMESH_LIPS),
        "left_eye_contour_indices": _indices_from_connections(FACEMESH_LEFT_EYE),
        "right_eye_contour_indices": _indices_from_connections(FACEMESH_RIGHT_EYE),
        "left_eyebrow_indices": _indices_from_connections(FACEMESH_LEFT_EYEBROW),
        "right_eyebrow_indices": _indices_from_connections(FACEMESH_RIGHT_EYEBROW),
        # Common single indices (Face Mesh canonical):
        "mouth_corner_indices": [61, 291],
        "upper_lip_mid_index": 13,
        "lower_lip_mid_index": 14,
        "left_iris_indices": [468, 469, 470, 471, 472],
        "right_iris_indices": [473, 474, 475, 476, 477],
        "nose_tip_index": 1,
        "nose_bridge_index": 168,
    }
    # Add explicit eyelid groups for EAR calculations
    mapping["left_eye_upper_indices"] = [159, 158, 157, 173, 246]
    mapping["left_eye_lower_indices"] = [145, 144, 153, 154, 155]
    mapping["left_eye_corners"] = [33, 133]
    mapping["right_eye_upper_indices"] = [386, 385, 384, 398, 466]
    mapping["right_eye_lower_indices"] = [374, 380, 381, 382, 263]
    mapping["right_eye_corners"] = [263, 362]
    try:
        mapping["iris_connections"] = list(map(list, FACEMESH_IRISES))
    except Exception:
        mapping["iris_connections"] = []
    return mapping


def save_face_indices(path: Path) -> Dict[str, Any]:
    data = build_face_indices()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def _euler_zyx_from_R(R: np.ndarray) -> Tuple[float, float, float]:
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        yaw = np.arctan2(R[1, 0], R[0, 0])     # Z
        pitch = np.arctan2(-R[2, 0], sy)       # Y
        roll = np.arctan2(R[2, 1], R[2, 2])    # X
    else:
        yaw = np.arctan2(-R[0, 1], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        roll = 0.0
    return float(np.degrees(yaw)), float(np.degrees(pitch)), float(np.degrees(roll))


def _compute_head_pose(face_xy: np.ndarray, width: int, height: int) -> Tuple[float, float, float]:
    # Use 6-point model for PnP: nose tip, chin, left eye outer, right eye outer, left mouth corner, right mouth corner
    idx = {
        "nose": 1,
        "chin": 152,
        "left_eye_outer": 33,
        "right_eye_outer": 263,
        "mouth_left": 61,
        "mouth_right": 291,
    }
    image_points = np.array([
        [face_xy[idx["nose"], 0] * width,  face_xy[idx["nose"], 1] * height],
        [face_xy[idx["chin"], 0] * width,  face_xy[idx["chin"], 1] * height],
        [face_xy[idx["left_eye_outer"], 0] * width,  face_xy[idx["left_eye_outer"], 1] * height],
        [face_xy[idx["right_eye_outer"], 0] * width,  face_xy[idx["right_eye_outer"], 1] * height],
        [face_xy[idx["mouth_left"], 0] * width,  face_xy[idx["mouth_left"], 1] * height],
        [face_xy[idx["mouth_right"], 0] * width,  face_xy[idx["mouth_right"], 1] * height],
    ], dtype=np.float64)
    # Approximate 3D head model
    model_points = np.array([
        [0.0,   0.0,   0.0],     # Nose tip
        [0.0, -63.6, -12.5],     # Chin
        [-43.3, 32.7, -26.0],    # Left eye outer corner
        [43.3,  32.7, -26.0],    # Right eye outer corner
        [-28.9, -28.9, -24.1],   # Left mouth corner
        [28.9,  -28.9, -24.1],   # Right mouth corner
    ], dtype=np.float64)
    # Camera intrinsics for pixel coordinates
    fx = float(width)
    fy = float(width)
    cx = float(width) / 2.0
    cy = float(height) / 2.0
    camera_matrix = np.array([[fx, 0.0, cx],
                              [0.0, fy, cy],
                              [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0, 0.0, 0.0
    R, _ = cv2.Rodrigues(rvec)
    yaw, pitch, roll = _euler_zyx_from_R(R)
    return yaw, pitch, roll


def _eye_aperture(face_xy: np.ndarray, upper_idx: List[int], lower_idx: List[int], corners: Tuple[int, int]) -> float:
    try:
        upper = np.array([face_xy[i] for i in upper_idx], dtype=float)
        lower = np.array([face_xy[i] for i in lower_idx], dtype=float)
        vert = float(np.mean(np.linalg.norm(upper - lower, axis=1)))
        c0 = np.array(face_xy[corners[0]], dtype=float)
        c1 = np.array(face_xy[corners[1]], dtype=float)
        width = float(np.linalg.norm(c0 - c1))
        return float(vert / max(width, 1e-6))
    except Exception:
        return float("nan")


def extract_full_features_for_video(
    video_path: Path,
    out_dir: Path,
    write_every_n: int = 1,
) -> Path:
    os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")
    import mediapipe as mp
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    stem = video_path.stem
    out_path = out_dir / f"{stem}.parquet"

    # Indices and config
    indices_path = out_dir / "indices.json"
    indices = save_face_indices(indices_path) if not indices_path.exists() else json.loads(indices_path.read_text())

    config = {
        "write_every_n": write_every_n,
        "refine_face_landmarks": True,
        "pose_model_complexity": 1,
        "hands_max_num": 2,
    }
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    mp_version = getattr(mp, "__version__", "unknown")

    # Use individual solutions to avoid Holistic GL issues
    face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1, enable_segmentation=False)
    hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2)

    rows: List[Dict[str, Any]] = []
    idx = 0
    pbar = tqdm(total=frame_count if frame_count > 0 else None, desc=f"Features: {video_path.name}")
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if write_every_n > 1 and (idx % write_every_n) != 0:
            idx += 1
            pbar.update(1)
            continue
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        face_xy = face_z = None
        iris_l = iris_r = None
        face_presence = 0.0

        pose_xy = pose_z = None
        pose_world = None
        pose_vis = None
        pose_presence = 0.0

        lhand_xy = lhand_z = rhand_xy = rhand_z = None
        left_present = right_present = False
        lhand_presence = rhand_presence = 0.0

        # Face
        face_res = face_mesh.process(rgb)
        if getattr(face_res, "multi_face_landmarks", None):
            lms = face_res.multi_face_landmarks[0].landmark
            n = len(lms)
            base_n = 468 if n >= 468 else n
            face_xy, face_z = _normalize_xy(lms, base_n)
            face_presence = 1.0
            if n >= 478:
                li, ri = [468, 469, 470, 471, 472], [473, 474, 475, 476, 477]
                iris_l = np.array([[ _clip01(float(lms[i].x)), _clip01(float(lms[i].y)) ] for i in li], dtype=np.float32)
                iris_r = np.array([[ _clip01(float(lms[i].x)), _clip01(float(lms[i].y)) ] for i in ri], dtype=np.float32)

        # Pose
        pose_res = pose.process(rgb)
        if getattr(pose_res, "pose_landmarks", None):
            plms = pose_res.pose_landmarks.landmark
            count = len(plms)
            xs = np.array([_clip01(float(p.x)) for p in plms], dtype=np.float32)
            ys = np.array([_clip01(float(p.y)) for p in plms], dtype=np.float32)
            pose_xy = np.stack([xs, ys], axis=1)
            pose_z = np.array([float(p.z) for p in plms], dtype=np.float32)
            pose_vis = np.array([float(getattr(p, "visibility", 0.0)) for p in plms], dtype=np.float32)
            pose_presence = 1.0
        if getattr(pose_res, "pose_world_landmarks", None):
            pw = pose_res.pose_world_landmarks.landmark
            pose_world = np.array([[float(p.x), float(p.y), float(p.z)] for p in pw], dtype=np.float32)

        # Hands
        hands_res = hands.process(rgb)
        if getattr(hands_res, "multi_hand_landmarks", None):
            # Resolve handedness by the accompanying multi_handedness (if present)
            handed = []
            if getattr(hands_res, "multi_handedness", None):
                for h in hands_res.multi_handedness:
                    label = h.classification[0].label.lower()
                    handed.append(label)
            # Fallback: order as given
            for i, h_lms in enumerate(hands_res.multi_hand_landmarks):
                xy, z = _normalize_xy(h_lms.landmark, 21)
                label = handed[i] if i < len(handed) else ("left" if i == 0 else "right")
                if label.startswith("left"):
                    lhand_xy, lhand_z = xy, z
                    left_present, lhand_presence = True, 1.0
                else:
                    rhand_xy, rhand_z = xy, z
                    right_present, rhand_presence = True, 1.0

        # Raw head pose + eye metrics
        yaw = pitch = roll = 0.0
        ear_left = ear_right = None
        pupil_l = pupil_r = None
        if face_xy is not None:
            try:
                yaw, pitch, roll = _compute_head_pose(face_xy, width, height)
            except Exception:
                yaw = pitch = roll = 0.0
            try:
                # MediaPipe Face Mesh canonical indices for EAR
                L_UP = [159, 158, 157, 173, 246]
                L_LO = [145, 144, 153, 154, 155]
                L_CO = (33, 133)
                R_UP = [386, 385, 384, 398, 466]
                R_LO = [374, 380, 381, 382, 263]
                R_CO = (263, 362)
                ear_left = _eye_aperture(face_xy, L_UP, L_LO, L_CO)
                ear_right = _eye_aperture(face_xy, R_UP, R_LO, R_CO)
            except Exception:
                ear_left = ear_right = None
            if iris_l is not None:
                pupil_l = iris_l.mean(axis=0)
            if iris_r is not None:
                pupil_r = iris_r.mean(axis=0)

        # Row assemble
        row: Dict[str, Any] = {
            "frame_idx": idx,
            "t_sec": (idx / fps if fps > 0 else 0.0),
            "face_lm_2d": _to_list(face_xy),
            "face_lm_z": _to_list(face_z),
            "face_vis": None,
            "face_presence_conf": face_presence,
            "iris_lm_2d_left": _to_list(iris_l),
            "iris_lm_2d_right": _to_list(iris_r),
            "pose_lm_2d": _to_list(pose_xy),
            "pose_lm_z": _to_list(pose_z),
            "pose_world_lm_3d": _to_list(pose_world),
            "pose_vis": _to_list(pose_vis),
            "pose_presence_conf": pose_presence,
            "left_hand_lm_2d": _to_list(lhand_xy),
            "left_hand_lm_z": _to_list(lhand_z),
            "left_hand_presence_conf": lhand_presence,
            "left_hand_present": bool(left_present),
            "right_hand_lm_2d": _to_list(rhand_xy),
            "right_hand_lm_z": _to_list(rhand_z),
            "right_hand_presence_conf": rhand_presence,
            "right_hand_present": bool(right_present),
            "raw_head_pose_yaw": yaw,
            "raw_head_pose_pitch": pitch,
            "raw_head_pose_roll": roll,
            "raw_ear_left": ear_left,
            "raw_ear_right": ear_right,
            "raw_pupil_center_left": _to_list(pupil_l),
            "raw_pupil_center_right": _to_list(pupil_r),
            "frame_w": width,
            "frame_h": height,
            "model_version": mp_version,
            "config_hash": config_hash,
        }
        rows.append(row)
        idx += 1
        pbar.update(1)
    pbar.close()
    cap.release()
    face_mesh.close(); pose.close(); hands.close()

    # Write Parquet
    # Build Arrow schema with nested lists where applicable
    def list2(val):
        return pa.list_(pa.float32())
    def list2x2():
        return pa.list_(pa.list_(pa.float32()))

    # Let pyarrow infer types from Python lists; it's robust enough for nested lists per row
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, out_path)

    # Manifest stats
    stats = {
        "video": str(video_path),
        "frames": len(rows),
        "face_detected_frac": float(sum(1 for r in rows if (r["face_presence_conf"] or 0.0) > 0) / max(1, len(rows))),
        "pose_detected_frac": float(sum(1 for r in rows if (r["pose_presence_conf"] or 0.0) > 0) / max(1, len(rows))),
        "left_hand_present_frac": float(sum(1 for r in rows if r.get("left_hand_present")) / max(1, len(rows))),
        "right_hand_present_frac": float(sum(1 for r in rows if r.get("right_hand_present")) / max(1, len(rows))),
        "model_version": mp_version,
        "config_hash": config_hash,
    }
    manifest_path = out_dir / "manifest.json"
    manifest = []
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception:
            manifest = []
    manifest = [m for m in manifest if m.get("video") != str(video_path)] + [stats]
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return out_path


def extract_face_features_for_path(input_path: Path, out_root: Path) -> List[Path]:
    outputs: List[Path] = []
    for video in _iter_videos(input_path):
        outputs.append(extract_full_features_for_video(video, out_root))
    return outputs
