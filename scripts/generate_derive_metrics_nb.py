from pathlib import Path
import nbformat as nbf


def nb_cell_markdown(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def nb_cell_code(code: str):
    return nbf.v4.new_code_cell(code.strip())


def make_notebook(project_root: Path) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()

    md_intro = nb_cell_markdown(
        """
        # Derived Metrics Pipeline (Single Video)
        - Извлечение сырых фич (Face/Pose/Hands)
        - Препроцессинг (маски, интерполяция, нормализация)
        - Расчет производных метрик по постановке (1–9)
        - Вывод JSON со сводкой и тайм-сериями
        """
    )

    setup = nb_cell_code(
        f"""
from pathlib import Path
import os, sys, json, math
import numpy as np
PROJECT_ROOT = Path(r"{str(project_root)}")
PROJECT_SRC = PROJECT_ROOT / 'src'
sys.path.insert(0, str(PROJECT_SRC))
os.environ.setdefault('MEDIAPIPE_DISABLE_GPU','1')
os.environ.setdefault('MPLCONFIGDIR', str(PROJECT_ROOT / '.mplcache'))
print('Project root:', PROJECT_ROOT)
        """
    )

    params = nb_cell_code(
        """
# Параметры
VIDEO_PATH = PROJECT_ROOT / 'data/first-impressions-v2/train/--Ymqszjv54.001.mp4'
OUT_DIR = PROJECT_ROOT / 'out/holistic'

# Порог присутствия
FACE_PRES_THR = 0.5
POSE_PRES_THR = 0.5

# Интерполяция пропусков
WINDOW_SEC = 2.0
HOP_SEC = 0.5
MAX_GAP_SEC = 0.2

# Параметры взгляд/морга
YAW_THR_DEG = 15.0
PITCH_THR_DEG = 10.0
BLINK_MIN_DUR_SEC = 0.05

# Параметры улыбки
SMILE_ONSET_HOLD_SEC = 0.5
        """
    )

    run_extract = nb_cell_code(
        """
from video_analyzer.holistic_features import extract_full_features_for_video
print('Extracting raw features...')
out_parquet = extract_full_features_for_video(Path(VIDEO_PATH), Path(OUT_DIR))
print('Parquet:', out_parquet)
        """
    )

    load_and_prep = nb_cell_code(
        """
import pyarrow.parquet as pq
tbl = pq.read_table(out_parquet)
D = tbl.to_pydict()
N = len(D['frame_idx'])
fps = None
if N > 1:
    dt = float(D['t_sec'][1]) - float(D['t_sec'][0])
    fps = (1.0/dt) if dt > 0 else None
print('Frames:', N, 'fps~', fps)

def to_np(name):
    return np.array(D[name], dtype=object)

def to_np_f(name):
    return np.array([None if (v is None) else float(v) for v in D[name]], dtype=object)

# Вспомогательные
def lin_interp_masked(arr, max_gap_frames):
    # Интерполировать NaN в 1D массиве, если длина подряд <= max_gap_frames.
    x = arr.astype(float).copy()
    isn = np.isnan(x)
    if not isn.any():
        return x
    n = len(x)
    i = 0
    while i < n:
        if np.isnan(x[i]):
            j = i
            while j < n and np.isnan(x[j]):
                j += 1
            # от i до j-1 — NaN
            if i == 0 or j == n:
                # край нельзя интерполировать
                i = j
                continue
            if (j - i) <= max_gap_frames:
                x[i:j] = np.interp(np.arange(i, j), [i-1, j], [x[i-1], x[j]])
            i = j
        else:
            i += 1
    return x

def pair_dist(p1, p2):
    return float(np.linalg.norm(np.array(p1, float) - np.array(p2, float)))

def robust_norm01(x):
    x = np.asarray(x, float)
    lo, hi = np.nanpercentile(x, 10), np.nanpercentile(x, 90)
    if hi - lo <= 1e-6:
        return np.zeros_like(x)
    z = (x - lo) / (hi - lo)
    return np.clip(z, 0, 1)

max_gap_frames = int(round(MAX_GAP_SEC * (fps or 25)))
win = WINDOW_SEC
hop = HOP_SEC

# Извлечение нужных рядов
yaw = np.array([float(v) for v in D['raw_head_pose_yaw']])
pitch = np.array([float(v) for v in D['raw_head_pose_pitch']])
roll = np.array([float(v) for v in D['raw_head_pose_roll']])
ear_l = np.array([np.nan if v is None else float(v) for v in D['raw_ear_left']])
ear_r = np.array([np.nan if v is None else float(v) for v in D['raw_ear_right']])
eye_l = np.array(D['raw_pupil_center_left'], dtype=object)
eye_r = np.array(D['raw_pupil_center_right'], dtype=object)
face2d = np.array(D['face_lm_2d'], dtype=object)
pose2d = np.array(D['pose_lm_2d'], dtype=object)
pose3d = np.array(D['pose_world_lm_3d'], dtype=object)
lh2d = np.array(D['left_hand_lm_2d'], dtype=object)
rh2d = np.array(D['right_hand_lm_2d'], dtype=object)
lh_present = np.array([bool(v) for v in D['left_hand_present']])
rh_present = np.array([bool(v) for v in D['right_hand_present']])
face_pres = np.array([float(v or 0.0) for v in D['face_presence_conf']])
pose_pres = np.array([float(v or 0.0) for v in D['pose_presence_conf']])
t = np.array([float(v) for v in D['t_sec']])
W = int(D['frame_w'][0]) if N > 0 else 0
H = int(D['frame_h'][0]) if N > 0 else 0

# Маска присутствия
mask = (face_pres >= FACE_PRES_THR) & (pose_pres >= POSE_PRES_THR)

# Межзрачковое расстояние/ширина лица для нормировки
def interocular_dist(i):
    if i >= N or face2d[i] is None:
        return np.nan
    # сначала пробуем зрачки, иначе контуры глаз: 33 (лев. внешний) и 263 (прав. внешний)
    if eye_l[i] is not None and eye_r[i] is not None:
        return pair_dist(eye_l[i], eye_r[i])
    lm = np.array(face2d[i], float)
    if lm.shape[0] >= 264:
        return pair_dist(lm[33], lm[263])
    # fallback: ширина по овальному контуру — bbox
    xs = lm[:,0]
    return float(np.nanmax(xs) - np.nanmin(xs))

scale = np.array([interocular_dist(i) for i in range(N)], float)
scale[scale <= 1e-6] = np.nan
scale = lin_interp_masked(scale, max_gap_frames)

# Подготовим базовые временные скаляры с интерполяцией
def prep_series(x):
    y = x.astype(float).copy()
    y[~mask] = np.nan
    y = lin_interp_masked(y, max_gap_frames)
    return y

yaw_s = prep_series(yaw)
pitch_s = prep_series(pitch)
roll_s = prep_series(roll)
ear_s = np.nanmin(np.vstack([
    lin_interp_masked(ear_l.copy(), max_gap_frames),
    lin_interp_masked(ear_r.copy(), max_gap_frames)
]), axis=0)

print('Prepared base series.')
        """
    )

    metrics = nb_cell_code(
        """
# 1) Eye-contact и устойчивость взгляда
eye_contact = (np.abs(yaw_s) <= YAW_THR_DEG) & (np.abs(pitch_s) <= PITCH_THR_DEG)
eye_contact_pct = float(np.nanmean(eye_contact) * 100.0)
gaze_jitter = float(np.nanmedian(np.abs(np.diff(yaw_s))) + np.nanmedian(np.abs(np.diff(pitch_s))))

# Blink rate: авто-порог от медианы EAR
ear_valid = ear_s.copy()
thr = np.nanmedian(ear_valid) - 0.08
thr = float(thr)
low = ear_valid < thr
# Считаем эпизоды low минимум BLINK_MIN_DUR_SEC
min_len = max(1, int(round(BLINK_MIN_DUR_SEC * (1.0/(t[1]-t[0]) if len(t)>1 else 25))))
blinks = 0
i=0
while i < len(low):
    if low[i]:
        j=i
        while j < len(low) and low[j]:
            j+=1
        if (j-i) >= min_len:
            blinks += 1
        i=j
    else:
        i+=1
duration_min = (t[-1]-t[0])/60.0 if len(t)>1 else 0.0
blink_rate = float(blinks / duration_min) if duration_min>0 else float('nan')

# 2) Smile intensity и Duchenne proxy
def mouth_corner_dist(i):
    if face2d[i] is None:
        return np.nan
    lm = np.array(face2d[i], float)
    if lm.shape[0] < 292:
        return np.nan
    return pair_dist(lm[61], lm[291])

mouth_d = np.array([mouth_corner_dist(i) for i in range(N)], float)
mouth_d = mouth_d / scale
smile_intensity = robust_norm01(mouth_d)
ear_base = np.nanmedian(ear_s)
duchenne_proxy = smile_intensity * np.clip((ear_base - ear_s) / max(ear_base, 1e-6), 0, 1)

# Smile onset: первая устойчивая улыбка
hold_frames = max(1, int(round(SMILE_ONSET_HOLD_SEC * (1.0/(t[1]-t[0]) if len(t)>1 else 25))))
onset_idx = None
th = 0.6
for i in range(len(smile_intensity)):
    j = min(len(smile_intensity), i+hold_frames)
    if np.all(smile_intensity[i:j] > th):
        onset_idx = int(i)
        break
smile_onset_sec = float(t[onset_idx]) if onset_idx is not None else None

# 3) Поза/открытость и вовлечённость
def get_pose_xy(i, idx):
    if pose2d[i] is None:
        return None
    p = np.array(pose2d[i], float)
    if p.shape[0] <= idx:
        return None
    return p[idx]

L_SH, R_SH = 11, 12
L_WR, R_WR = 15, 16  # wrists in MediaPipe Pose
L_HIP, R_HIP = 23, 24

shoulder_width = []
shoulder_level_diff = []
hand_span = []
hand_chest_mask = []
for i in range(N):
    ls = get_pose_xy(i, L_SH)
    rs = get_pose_xy(i, R_SH)
    lw = get_pose_xy(i, L_WR)
    rw = get_pose_xy(i, R_WR)
    lh = get_pose_xy(i, L_HIP)
    rh = get_pose_xy(i, R_HIP)
    if ls is None or rs is None:
        shoulder_width.append(np.nan)
        shoulder_level_diff.append(np.nan)
    else:
        shoulder_width.append(pair_dist(ls, rs))
        shoulder_level_diff.append(abs(float(ls[1]-rs[1])))
    if lw is None or rw is None:
        hand_span.append(np.nan)
    else:
        hand_span.append(pair_dist(lw, rw))
    # руки на уровне груди: y между плечами и бедрами
    if ls is None or rs is None or lh is None or rh is None:
        hand_chest_mask.append(False)
    else:
        y_top = min(ls[1], rs[1])
        y_bot = max(lh[1], rh[1])
        ok_l = (lh2d[i] is not None) and (np.any(~np.isnan(lh2d[i]))) and (lw is not None) and (y_top <= lw[1] <= y_bot)
        ok_r = (rh2d[i] is not None) and (np.any(~np.isnan(rh2d[i]))) and (rw is not None) and (y_top <= rw[1] <= y_bot)
        hand_chest_mask.append(bool(ok_l or ok_r))

shoulder_width = np.array(shoulder_width, float) / scale
hand_span = np.array(hand_span, float) / scale
shoulder_frontality = 1.0 - robust_norm01(shoulder_level_diff)  # более ровные плечи => ближе к 1
posture_openness = np.nanmean(np.vstack([robust_norm01(shoulder_width), robust_norm01(hand_span)]), axis=0)
symmetry_roll_penalty = robust_norm01(shoulder_level_diff) + np.abs(roll_s)/30.0

# Lean-in: изменение позиции носа по z (берем pose_world если есть)
def nose_z(i):
    if pose3d[i] is None:
        return np.nan
    p = np.array(pose3d[i], float)
    if p.shape[0] == 0:
        return np.nan
    return float(p[0,2])

nz = np.array([nose_z(i) for i in range(N)], float)
lean_in_ratio = float((np.nanmedian(nz[:max(1,int(0.5*N))]) - np.nanmedian(nz[max(1,int(0.5*N)):])) / (abs(np.nanmedian(nz[:max(1,int(0.5*N))]))+1e-6)) if N>0 else np.nan

# 4) Жестикуляция
def vel(series_xy):
    v = []
    prev = None
    for i in range(N):
        p = series_xy[i]
        if p is None or (isinstance(p, float) and np.isnan(p)):
            v.append(np.nan)
        else:
            if prev is None:
                v.append(np.nan)
            else:
                v.append(pair_dist(prev, p))
            prev = p
    return np.array(v, float)

lw_tr = np.array([get_pose_xy(i, L_WR) for i in range(N)], dtype=object)
rw_tr = np.array([get_pose_xy(i, R_WR) for i in range(N)], dtype=object)
v_lw = vel(lw_tr) / (t[1]-t[0] if len(t)>1 else 1.0)
v_rw = vel(rw_tr) / (t[1]-t[0] if len(t)>1 else 1.0)

hands_visible_ratio = float(np.nanmean(hand_chest_mask) * 100.0)
gesture_amplitude = float(np.nanpercentile(np.hstack([v_lw, v_rw]), 95))
gesture_smoothness = float(np.nanmedian(np.abs(np.diff(np.hstack([v_lw, v_rw])))))

# 5) Энергия и вариативность
# Motion energy: скорость рта (уголки) + запястий
mc_l = np.array([np.array(face2d[i], float)[61] if face2d[i] is not None and len(face2d[i])>291 else [np.nan,np.nan] for i in range(N)])
mc_r = np.array([np.array(face2d[i], float)[291] if face2d[i] is not None and len(face2d[i])>291 else [np.nan,np.nan] for i in range(N)])
v_mc = np.hstack([vel(mc_l), vel(mc_r)]) / (t[1]-t[0] if len(t)>1 else 1.0)
motion_energy = float(np.nanmean(v_mc) + np.nanmean(np.hstack([v_lw, v_rw])))

# Expressiveness variability: энтропия классов по улыбке
bins = np.nanpercentile(smile_intensity, [10,30,50,70,90])
cats = np.digitize(smile_intensity, bins)
probs = np.array([(cats==k).mean() for k in range(0, len(bins)+1)])
probs = probs[probs>0]
expressiveness_entropy = float(-(probs*np.log2(probs)).sum())

# 6) Best cover frame
eye_score = eye_contact.astype(float)
frontality_score = 1.0 - np.clip(symmetry_roll_penalty, 0, 1)
cover_score = 0.4*smile_intensity + 0.4*eye_score + 0.2*frontality_score
best_cover_idx = int(np.nanargmax(cover_score))
best_cover_conf = float(np.nanmax(cover_score))

# 7) Behavior attractiveness score (0..100)
scores = {
    'eye_contact': eye_contact_pct/100.0,
    'smile_naturalness': float(np.nanmean(duchenne_proxy)),
    'posture_openness': float(np.nanmean(posture_openness)),
    'gestures': float(np.nanmean(robust_norm01(np.hstack([v_lw, v_rw])))),
    'nonverbal_energy': float(robust_norm01([motion_energy])[0]),
}
weights = {'eye_contact':0.25,'smile_naturalness':0.25,'posture_openness':0.2,'gestures':0.2,'nonverbal_energy':0.1}
behavior_attractiveness_score = float(100.0*sum(scores[k]*weights[k] for k in scores))

# 8) Recommendations
recs = []
if eye_contact_pct < 35:
    recs.append({'id':'eye_contact','text':'Чаще смотрите в камеру — это повышает вовлечённость.'})
if float(np.nanmean(smile_intensity)) < 0.3:
    recs.append({'id':'smile','text':'Добавьте лёгкую улыбку — лицо будет теплее и дружелюбнее.'})
if float(np.nanmean(posture_openness)) < 0.3:
    recs.append({'id':'posture','text':'Чуть расправьте плечи, держите корпус фронтальнее к камере.'})
if hands_visible_ratio < 20:
    recs.append({'id':'hands','text':'Показывайте кисти в кадре — жесты помогают выразительности.'})
if motion_energy < 0.1:
    recs.append({'id':'energy','text':'Добавьте немного динамики в мимику и жесты для живости.'})

result = {
    'scores': {k: round(100*v, 2) for k,v in scores.items()} | {'behavior_attractiveness_score': round(behavior_attractiveness_score,2)},
    'aggregates': {
        'eye_contact_pct': round(eye_contact_pct,2),
        'gaze_jitter': round(gaze_jitter,3),
        'blink_rate_per_min': round(blink_rate,2) if not math.isnan(blink_rate) else None,
        'smile_intensity_mean': round(float(np.nanmean(smile_intensity)),3),
        'duchenne_proxy_mean': round(float(np.nanmean(duchenne_proxy)),3),
        'posture_openness_mean': round(float(np.nanmean(posture_openness)),3),
        'symmetry_roll_penalty_mean': round(float(np.nanmean(symmetry_roll_penalty)),3),
        'hands_visible_ratio_pct': round(hands_visible_ratio,2),
        'gesture_amplitude': round(gesture_amplitude,3),
        'gesture_smoothness_jerk': round(gesture_smoothness,3),
        'motion_energy': round(motion_energy,3),
        'expressiveness_entropy': round(expressiveness_entropy,3),
    },
    'timings': {
        'best_cover_frame_idx': int(best_cover_idx),
        'cover_confidence': round(best_cover_conf,3),
        'smile_onset_sec': smile_onset_sec,
    },
    'recommendations': recs,
}
print(json.dumps(result, ensure_ascii=False, indent=2))
        """
    )

    nb.cells = [md_intro, setup, params, run_extract, load_and_prep, metrics]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.12"}
    return nb


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    nb = make_notebook(root)
    out_video = root / 'notebooks' / 'derive_metrics.ipynb'
    out_design = root.parent / 'Design' / 'derive_metrics.ipynb'
    out_video.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out_video)
    nbf.write(nb, out_design)
    print('WROTE:', out_video)
    print('WROTE:', out_design)
