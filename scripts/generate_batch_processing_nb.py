from pathlib import Path
import nbformat as nbf


def nb_cell_md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def nb_cell_code(code: str):
    return nbf.v4.new_code_cell(code.strip())


def make_notebook(project_root: Path) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()

    intro = nb_cell_md(
        """
        # Batch Video Processing: Timeseries, Events, Windows, Master

        Укажите входную папку с видео и запустите ноутбук. Для каждого видео будет выполнено извлечение сигналов и событий, сохранены CSV/JSON в `output_dir/<video_stem>/` и сформирован общий `master.csv`.
        """
    )

    setup = nb_cell_code(
        f"""
from pathlib import Path
import os, sys, json, math
from typing import List, Dict
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(r"{str(project_root)}")
PROJECT_SRC = PROJECT_ROOT / 'src'
sys.path.insert(0, str(PROJECT_SRC))
os.environ.setdefault('MEDIAPIPE_DISABLE_GPU','1')
os.environ.setdefault('MPLCONFIGDIR', str(PROJECT_ROOT / '.mplcache'))
print('Root:', PROJECT_ROOT)
        """
    )

    config = nb_cell_code(
        """
# CONFIG
input_dir = PROJECT_ROOT / 'data/first-impressions-v2/train'
output_dir = PROJECT_ROOT / 'out/batch'
summaries_dir = None  # Path(...) или None
recursive = True
extensions = ['.mp4', '.mov', '.mkv', '.avi']

# Processing params
FPS_OVERRIDE = None  # например, 25.0 или None
WINDOW_SEC = 5.0
SAVE_PLOTS = False

# Thresholds
FACE_THR = 0.3
POSE_THR = 0.3
EYE_YAW_DEG = 15.0
EYE_PITCH_DEG = 10.0
BLINK_MIN_FRAMES = 3
EAR_MIN, EAR_MAX = 0.10, 0.30
K_MAD = 3.0
        """
    )

    discover = nb_cell_code(
        """
# Discovery: collect videos
input_dir = Path(input_dir)
output_dir = Path(output_dir)
output_dir.mkdir(parents=True, exist_ok=True)

def list_videos(root: Path, exts) -> List[Path]:
    exts = {e.lower() for e in exts}
    paths = []
    if recursive:
        for p in root.rglob('*'):
            if p.is_file() and p.suffix.lower() in exts:
                paths.append(p)
    else:
        for p in root.iterdir():
            if p.is_file() and p.suffix.lower() in exts:
                paths.append(p)
    return sorted(paths)

videos = list_videos(input_dir, extensions)
print('Found videos:', len(videos))
for p in videos[:5]:
    print(' -', p)
        """
    )

    helpers = nb_cell_code(
        """
import pyarrow.parquet as pq
from video_analyzer.holistic_features import extract_full_features_for_video

def ema(x, alpha=0.3):
    x = np.asarray(x, float)
    y = np.empty_like(x)
    prev = None
    for i, v in enumerate(x):
        if np.isnan(v):
            y[i] = y[i-1] if i>0 else 0.0
        else:
            y[i] = v if prev is None else (alpha*v + (1-alpha)*prev)
            prev = y[i]
    return y

def mad(x):
    x = np.asarray(x, float)
    m = np.nanmedian(x)
    return float(np.nanmedian(np.abs(x - m)))

def adaptive_ear_thr(ear):
    m = float(np.nanmedian(ear))
    thr = m - K_MAD * mad(ear)
    thr = max(EAR_MIN, min(EAR_MAX, thr))
    return float(thr)

def debounced(mask: np.ndarray, min_len: int) -> np.ndarray:
    mask = np.asarray(mask, bool)
    out = np.zeros_like(mask)
    i = 0; n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if (j - i) >= min_len:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out

def segments_from_mask(mask: np.ndarray, t: np.ndarray, min_len_frames: int):
    segs = []
    i = 0; n = len(mask)
    while i < n:
        if not mask[i]:
            i += 1; continue
        j = i
        while j < n and mask[j]:
            j += 1
        if (j - i) >= min_len_frames:
            segs.append({'start_sec': float(t[i]), 'end_sec': float(t[j-1]), 'duration_sec': float(t[j-1]-t[i])})
        i = j
    return segs
        """
    )

    per_video = nb_cell_code(
        """
master_rows = []

for vid in tqdm(videos, desc='Videos'):
    stem = vid.stem
    out_v = output_dir / stem
    out_v.mkdir(parents=True, exist_ok=True)
    error = None
    try:
        # 1) Extract features to Parquet (reuse if exists)
        parquet = out_v / f'{stem}.parquet'
        if not parquet.exists():
            parquet = extract_full_features_for_video(vid, out_v)
        tbl = pq.read_table(parquet)
        D = tbl.to_pydict()
        N = len(D['frame_idx'])
        t = np.array([float(v) for v in D['t_sec']], float)
        fps = (1.0 / max(1e-6, (t[1]-t[0]))) if N>1 else (FPS_OVERRIDE or 25.0)
        face_pres = np.array([float(v or 0.0) for v in D['face_presence_conf']], float)
        pose_pres = np.array([float(v or 0.0) for v in D['pose_presence_conf']], float)
        valid = (face_pres>=FACE_THR) & (pose_pres>=POSE_THR)

        # Head pose
        yaw = np.array([float(v) for v in D['raw_head_pose_yaw']], float)
        pitch = np.array([float(v) for v in D['raw_head_pose_pitch']], float)
        yaw_s = ema(yaw, 0.3)
        pitch_s = ema(pitch, 0.3)
        eye_strict = (np.abs(yaw_s) <= EYE_YAW_DEG) & (np.abs(pitch_s) <= EYE_PITCH_DEG) & valid

        # EAR
        ear_l = np.array([np.nan if v is None else float(v) for v in D['raw_ear_left']], float)
        ear_r = np.array([np.nan if v is None else float(v) for v in D['raw_ear_right']], float)
        ear = np.nanmean(np.vstack([ear_l, ear_r]), axis=0) if N>0 else np.array([], float)
        ear_thr = adaptive_ear_thr(ear) if N>0 else float('nan')
        blink_raw = (ear < ear_thr) & valid if N>0 else np.zeros(N, bool)
        blink_flags = debounced(blink_raw, BLINK_MIN_FRAMES)
        blinks_total = int(np.sum((blink_flags.astype(int) > np.roll(blink_flags.astype(int),1)).astype(int))) if N>0 else 0

        # AU proxies
        def au12_proxy(i):
            lm = D['face_lm_2d'][i]
            if lm is None or len(lm) < 292:
                return np.nan
            lm = np.array(lm, float)
            cL, cR = lm[61], lm[291]
            w = np.linalg.norm(cL - cR)
            if w < 1e-6: return np.nan
            mid_up, mid_lo = lm[13], lm[14]
            mid_y = 0.5*(mid_up[1]+mid_lo[1])
            lift = 0.5*((mid_y - cL[1]) + (mid_y - cR[1]))
            return float(lift / w)
        def au6_proxy(i):
            lm = D['face_lm_2d'][i]
            if lm is None or len(lm) < 383:
                return np.nan
            lm = np.array(lm, float)
            eyeL_y = 0.5*(lm[33,1]+lm[133,1]); eyeR_y = 0.5*(lm[362,1]+lm[263,1])
            lowL = float(np.mean(lm[[145,144,153,154,155],1]))
            lowR = float(np.mean(lm[[374,380,381,382,263],1]))
            interoc = float(np.linalg.norm(lm[33]-lm[263]))
            if interoc < 1e-6: return np.nan
            raiseL = eyeL_y - lowL; raiseR = eyeR_y - lowR
            return float(0.5*(raiseL+raiseR)/interoc)
        au12 = np.array([au12_proxy(i) for i in range(N)], float)
        au6 = np.array([au6_proxy(i) for i in range(N)], float)

        # Eye contact segments
        min_len_eye = max(1, int(round(0.15 * fps)))
        eye_flags = debounced(eye_strict, min_len_eye)
        eye_segments = segments_from_mask(eye_flags, t, min_len_eye)

        # Timeseries
        import pandas as _pd
        df_ts = _pd.DataFrame({
            'frame_idx': D['frame_idx'],
            't_sec': t,
            'valid': valid,
            'yaw_deg': yaw_s,
            'pitch_deg': pitch_s,
            'ear': ear,
            'ear_thr': [ear_thr]*N,
            'blink': blink_flags,
            'eye_contact': eye_flags,
            'au12': au12,
            'au6': au6,
        })
        df_ts.to_csv(out_v / 'timeseries.csv', index=False)

        # Events
        events = {
            'blinks': segments_from_mask(blink_flags, t, BLINK_MIN_FRAMES),
            'eye_contact_strict': eye_segments,
        }
        (out_v / 'events.json').write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding='utf-8')

        # Windowed aggregates
        win = float(WINDOW_SEC)
        win_idx = np.floor(t / max(1e-6, win)).astype(int)
        df_ts['win'] = win_idx
        agg = df_ts.groupby('win').agg(
            start_sec=('t_sec','min'), end_sec=('t_sec','max'),
            valid_ratio=('valid', 'mean'),
            eye_contact_ratio=('eye_contact','mean'),
            blinks=('blink','sum'),
            yaw_med=('yaw_deg','median'), pitch_med=('pitch_deg','median'),
            ear_med=('ear','median'), au12_med=('au12','median'), au6_med=('au6','median'),
        ).reset_index(drop=True)
        agg.to_csv(out_v / 'windowed.csv', index=False)

        # Meta and summary row
        no_face_frames = int(np.sum(face_pres < 1e-6))
        if no_face_frames == 0:
            face_presence_penalty = 1.0; face_presence_reason = 'ok'
        else:
            r = no_face_frames / max(1, N)
            face_presence_penalty = float(1.0 - min(0.5, r)); face_presence_reason = 'missing_face_frames'
        meta = {
            'video': str(vid),
            'parquet': str(parquet),
            'frames_total': int(N),
            'fps': float(fps),
            'config': {
                'WINDOW_SEC': float(WINDOW_SEC), 'FACE_THR': float(FACE_THR), 'POSE_THR': float(POSE_THR),
                'EYE_YAW_DEG': float(EYE_YAW_DEG), 'EYE_PITCH_DEG': float(EYE_PITCH_DEG), 'BLINK_MIN_FRAMES': int(BLINK_MIN_FRAMES),
            },
            'coverage': {
                'valid_face_ratio': float(np.mean(face_pres>=FACE_THR)),
                'valid_pose_ratio': float(np.mean(pose_pres>=POSE_THR)),
                'valid_frames_ratio': float(np.mean(valid)),
            },
            'quality': {
                'no_face_frames': no_face_frames,
                'face_presence_penalty': float(face_presence_penalty),
                'face_presence_reason': face_presence_reason,
            },
            'libs': {'numpy': np.__version__, 'pandas': pd.__version__},
            'errors': None,
        }
        (out_v / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')

        master_rows.append({
            'video_id': stem,
            'frames_total': int(N),
            'fps': float(fps),
            'valid_frames_ratio': float(np.mean(valid)),
            'valid_face_ratio': float(np.mean(face_pres>=FACE_THR)),
            'valid_pose_ratio': float(np.mean(pose_pres>=POSE_THR)),
            'blinks_total': int(blinks_total),
            'eye_contact_pct': float(100.0*np.mean(eye_flags)) if N>0 else 0.0,
            'face_presence_penalty': float(face_presence_penalty),
            'face_presence_reason': face_presence_reason,
        })

    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        (out_v / 'meta.json').write_text(json.dumps({'video': str(vid), 'errors': error}, ensure_ascii=False, indent=2), encoding='utf-8')
        print('ERROR on', vid, '->', error)
        continue

# Update master.csv
import pandas as _pd
df_master = _pd.DataFrame(master_rows)
master_path = output_dir / 'master.csv'
if master_path.exists():
    old = _pd.read_csv(master_path)
    # merge on video_id (replace rows)
    keep = old[~old['video_id'].isin(df_master['video_id'])]
    df_master = _pd.concat([keep, df_master], ignore_index=True)
df_master = df_master.sort_values('video_id')
df_master.to_csv(master_path, index=False)
print('Updated master:', master_path)
        """
    )

    report = nb_cell_code(
        """
# Quality report
import pandas as pd
mp = output_dir / 'master.csv'
if mp.exists():
    m = pd.read_csv(mp)
    display(m)
    print('\nWarnings:')
    print(' no_blinks_detected:', int((m['blinks_total']==0).sum()))
    print(' low_valid_frames_ratio (<0.5):', int((m['valid_frames_ratio']<0.5).sum()))
else:
    print('No master.csv found at', mp)
        """
    )

    nb.cells = [intro, setup, config, discover, helpers, per_video, report]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.12"}
    return nb


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    nb = make_notebook(root)
    out_nb = root / 'notebooks' / 'batch_processing.ipynb'
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out_nb)
    print('WROTE:', out_nb)

