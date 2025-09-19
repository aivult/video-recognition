from pathlib import Path
import nbformat as nbf


def make_notebook(project_root: Path) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()

    md = nbf.v4.new_markdown_cell(
        """
        # Full Feature Extraction & Display (Single Video)
        Укажите путь к ролику ниже и запустите все ячейки.
        Ноутбук извлекает все фичи (Face/Pose/Hands + raw head/gaze) и выводит их содержимое.
        """.strip()
    )

    setup = nbf.v4.new_code_cell(
        f"""
from pathlib import Path
import os, sys, json
import numpy as np
PROJECT_ROOT = Path(r"{str(project_root)}")
PROJECT_SRC = PROJECT_ROOT / 'src'
sys.path.insert(0, str(PROJECT_SRC))
os.environ.setdefault('MEDIAPIPE_DISABLE_GPU','1')
os.environ.setdefault('MPLCONFIGDIR', str(PROJECT_ROOT / '.mplcache'))
PROJECT_ROOT, PROJECT_SRC
        """.strip()
    )

    params = nbf.v4.new_code_cell(
        """
# Параметры запуска
VIDEO_PATH = PROJECT_ROOT / 'data/first-impressions-v2/train/--Ymqszjv54.001.mp4'
OUT_DIR = PROJECT_ROOT / 'out/holistic'
# Сколько кадров детально печатать (по индексу кадра)
FRAME_INDICES = [0, 10, 20]  # измените по необходимости
# Если True — печатаем массивы целиком, иначе только размерности и первые элементы
PRINT_ARRAYS_FULL = False
VIDEO_PATH, OUT_DIR, FRAME_INDICES, PRINT_ARRAYS_FULL
        """.strip()
    )

    run_extract = nbf.v4.new_code_cell(
        """
from video_analyzer.holistic_features import extract_full_features_for_video
print('Running extraction...')
out_parquet = extract_full_features_for_video(Path(VIDEO_PATH), Path(OUT_DIR))
print('Wrote:', out_parquet)
        """.strip()
    )

    show_rows = nbf.v4.new_code_cell(
        """
import pyarrow.parquet as pq
tbl = pq.read_table(out_parquet)
data = tbl.to_pydict()
N = len(data['frame_idx'])
print('Total frames:', N)

def arr_info(name, arr):
    if arr is None:
        return f"{name}: None"
    try:
        import numpy as _np
        a = _np.array(arr)
        if PRINT_ARRAYS_FULL:
            return (f"{name} shape={a.shape}" + "\\n" + str(a))
        else:
            head = a
            if a.ndim >= 1 and a.shape[0] > 5:
                head = a[:5]
            return f"{name} shape={a.shape} head={head}"
    except Exception as e:
        return f"{name}: (unprintable) {type(e).__name__}: {e}"

def print_row(i):
    print('='*80)
    print(f"Frame {i} / t_sec={data['t_sec'][i]:.3f} size=({data['frame_w'][i]}x{data['frame_h'][i]})")
    print('- Face')
    print(arr_info('face_lm_2d', data['face_lm_2d'][i]))
    print(arr_info('face_lm_z', data['face_lm_z'][i]))
    print('face_vis:', data['face_vis'][i])
    print('face_presence_conf:', data['face_presence_conf'][i])
    print(arr_info('iris_lm_2d_left', data['iris_lm_2d_left'][i]))
    print(arr_info('iris_lm_2d_right', data['iris_lm_2d_right'][i]))
    print('- Pose')
    print(arr_info('pose_lm_2d', data['pose_lm_2d'][i]))
    print(arr_info('pose_lm_z', data['pose_lm_z'][i]))
    print(arr_info('pose_world_lm_3d', data['pose_world_lm_3d'][i]))
    print(arr_info('pose_vis', data['pose_vis'][i]))
    print('pose_presence_conf:', data['pose_presence_conf'][i])
    print('- Hands')
    print(arr_info('left_hand_lm_2d', data['left_hand_lm_2d'][i]))
    print(arr_info('left_hand_lm_z', data['left_hand_lm_z'][i]))
    print('left_hand_presence_conf:', data['left_hand_presence_conf'][i])
    print('left_hand_present:', data['left_hand_present'][i])
    print(arr_info('right_hand_lm_2d', data['right_hand_lm_2d'][i]))
    print(arr_info('right_hand_lm_z', data['right_hand_lm_z'][i]))
    print('right_hand_presence_conf:', data['right_hand_presence_conf'][i])
    print('right_hand_present:', data['right_hand_present'][i])
    print('- Raw (head/gaze)')
    print('raw_head_pose yaw/pitch/roll:', data['raw_head_pose_yaw'][i], data['raw_head_pose_pitch'][i], data['raw_head_pose_roll'][i])
    print('raw_ear L/R:', data['raw_ear_left'][i], data['raw_ear_right'][i])
    print(arr_info('raw_pupil_center_left', data['raw_pupil_center_left'][i]))
    print(arr_info('raw_pupil_center_right', data['raw_pupil_center_right'][i]))
    print('- Meta')
    print('model_version:', data['model_version'][i])
    print('config_hash:', data['config_hash'][i])

for idx in FRAME_INDICES:
    if 0 <= idx < N:
        print_row(idx)
    else:
        print(f'Skip idx {idx}: out of range [0,{N-1}]')
        """.strip()
    )

    diag_params = nbf.v4.new_code_cell(
        """
# Диагностика и параметры
DIAG_ENABLED = True
VIDEO_ID = Path(VIDEO_PATH).stem
SAVE_OVERLAYS = 12  # 0 чтобы не сохранять PNG
FACE_THR = 0.3
POSE_THR = 0.20
EYE_CONTACT_YAW_THR_BASE_DEG = 28.0
EYE_CONTACT_PITCH_THR_BASE_DEG = 22.0
EYE_CONTACT_LOOSE_DEG = 35.0
DEBOUNCE_EYE_SEC = 0.15
EYE_MIN_EPISODE_SEC = 0.10
EYE_MERGE_GAP_SEC = 0.20
EYE_MIN_EPISODE_SEC_FINAL = 0.30
DEBOUNCE_SMILE_SEC = 0.5
# Нижний порог для EAR после адаптации — 0.12, но сохраняем общий диапазон
EAR_MIN, EAR_MAX = 0.10, 0.30
EAR_MIN_HOTFIX = 0.12
GAP_SPLIT_SEC = 0.5
BLINK_MIN_FRAMES = 3
REFRACTORY_MS = 200
EMA_ALPHA = 0.3
MAD_WINDOW = 'segment'
QUALITY_PENALTY_MAX = 0.90
FACE_PRESENCE_PENALTY_MIN = 0.80
DIAG_DIR = OUT_DIR / 'diag' / VIDEO_ID
DIAG_DIR.mkdir(parents=True, exist_ok=True)
        """.strip()
    )

    utils = nbf.v4.new_code_cell(
        """
import numpy as _np

def safe_div(a, b, eps: float = 1e-6):
    try:
        a = float(a)
    except Exception:
        a = 0.0
    try:
        b = float(b)
    except Exception:
        b = 0.0
    return (a / b) if abs(b) > eps else 0.0

def nanmean(x):
    x = _np.asarray(x, float)
    return float(_np.nanmean(x))

def nanmedian(x):
    x = _np.asarray(x, float)
    return float(_np.nanmedian(x))

def mad(x):
    x = _np.asarray(x, float)
    m = _np.nanmedian(x)
    return float(_np.nanmedian(_np.abs(x - m)))

def adaptive_ear_threshold(ear_series):
    med = float(_np.nanmedian(ear_series))
    thr = med - 3.0 * float(mad(ear_series))
    # хотфикс: минимальная отсечка 0.12
    thr = max(EAR_MIN_HOTFIX, thr)
    return float(max(EAR_MIN, min(EAR_MAX, thr)))

def debounced_binary(flags, min_len_frames):
    f = _np.asarray(flags, bool)
    out = _np.zeros_like(f, dtype=bool)
    i = 0
    n = len(f)
    false_pos = 0
    while i < n:
        if f[i]:
            j = i
            while j < n and f[j]:
                j += 1
            if (j - i) >= int(min_len_frames):
                out[i:j] = True
            else:
                false_pos += 1
            i = j
        else:
            i += 1
    return out, int(false_pos)
        """.strip()
    )

    diag_compute = nbf.v4.new_code_cell(
        """
import json, math
import cv2
import numpy as np
from video_analyzer.utils import save_json

# 1) Подготовка рядов и масок
t = np.array([float(v) for v in data['t_sec']])
fps = (1.0 / max(1e-6, (t[1]-t[0]))) if len(t) > 1 else 25.0
face_pres = np.array([float(v or 0.0) for v in data['face_presence_conf']])
pose_pres = np.array([float(v or 0.0) for v in data['pose_presence_conf']])
valid_mask = (face_pres >= FACE_THR) & (pose_pres >= POSE_THR)
valid_frames_ratio = float(np.mean(valid_mask)) if len(valid_mask) else 0.0

yaw = np.array([float(v) for v in data['raw_head_pose_yaw']], float)
pitch = np.array([float(v) for v in data['raw_head_pose_pitch']], float)

pose_units = 'deg'
if np.nanmax(np.abs(yaw)) <= 3.2 and np.nanmax(np.abs(pitch)) <= 3.2:
    # похоже на радианы — конвертируем для метрик
    yaw = np.degrees(yaw)
    pitch = np.degrees(pitch)
    pose_units = 'rad->deg'

# Развёртка и сглаживание позы
def unwrap_continuous(x):
    x = np.asarray(x, float).copy()
    for i in range(1, len(x)):
        d = x[i] - x[i-1]
        if d > 180:
            x[i:] -= 360
        elif d < -180:
            x[i:] += 360
    return x

def wrap_to_range(x, lo, hi):
    # перенос в периодический диапазон [lo, hi] c периодом 360
    x = np.asarray(x, float).copy()
    span = hi - lo
    if span <= 0:
        return x
    # сначала в [-180,180], затем клип к [lo,hi]
    for i in range(len(x)):
        while x[i] > 180:
            x[i] -= 360
        while x[i] < -180:
            x[i] += 360
    x = np.clip(x, lo, hi)
    return x

def ema(x, alpha=EMA_ALPHA):
    y = np.empty_like(x, float)
    m = np.isnan(x)
    prev = None
    for i, v in enumerate(x):
        if np.isnan(v):
            y[i] = y[i-1] if i>0 else 0.0
        else:
            y[i] = v if prev is None else (alpha*v + (1-alpha)*prev)
            prev = y[i]
    return y

yaw = unwrap_continuous(yaw)
yaw = wrap_to_range(yaw, -90, 90)
pitch = unwrap_continuous(pitch)
pitch = wrap_to_range(pitch, -60, 60)
yaw_s = ema(yaw, 0.3)
pitch_s = ema(pitch, 0.3)
 # Auto-zero pitch using central segment, clamp correction to ±20°
if len(pitch_s) > 0:
    i0 = int(0.4 * len(pitch_s))
    i1 = max(i0+1, int(0.6 * len(pitch_s)))
    med_pitch_central = float(np.nanmedian(pitch_s[i0:i1]))
    corr = max(-20.0, min(20.0, -med_pitch_central))
    pitch_s = pitch_s + corr
pose_unwrap_applied = True
gaze_jitter = float(np.nanmedian(np.abs(np.diff(yaw_s))) + np.nanmedian(np.abs(np.diff(pitch_s))))

# EAR: взять из extractor, при высоком NaN — пересчитать fallback из лэндмарков/радужки
ear_l = np.array([np.nan if v is None else float(v) for v in data['raw_ear_left']], float)
ear_r = np.array([np.nan if v is None else float(v) for v in data['raw_ear_right']], float)
if len(ear_l) == 0 or len(ear_r) == 0:
    ear = np.array([], float)
else:
    ear = np.nanmean(np.vstack([ear_l, ear_r]), axis=0)
face2d = np.array(data['face_lm_2d'], dtype=object)
irisL = np.array(data['iris_lm_2d_left'], dtype=object)
irisR = np.array(data['iris_lm_2d_right'], dtype=object)

L_UP = [159, 158, 157, 173, 246]; L_LO = [145, 144, 153, 154, 155]; L_CO = (33,133)
R_UP = [386, 385, 384, 398, 466]; R_LO = [374, 380, 381, 382, 263]; R_CO = (263,362)

def ear_from_contours(i, min_ratio=0.7):
    if face2d[i] is None:
        return np.nan, False, 'no_face'
    lm = np.array(face2d[i], float)
    if lm.ndim != 2:
        return np.nan, False, 'bad_shape'
    def side(up_idx, lo_idx, corners):
        up = [j for j in up_idx if j < lm.shape[0]]
        lo = [j for j in lo_idx if j < lm.shape[0]]
        have = len(up) + len(lo)
        need = len(up_idx) + len(lo_idx)
        if need == 0:
            return np.nan, 0.0
        ratio = have / need
        if len(up) == 0 or len(lo) == 0:
            return np.nan, ratio
        upv = lm[up]
        lov = lm[lo]
        vert = float(np.mean(np.linalg.norm(upv - lov, axis=1)))
        c0 = lm[corners[0]] if corners[0] < lm.shape[0] else None
        c1 = lm[corners[1]] if corners[1] < lm.shape[0] else None
        if c0 is None or c1 is None:
            return np.nan, ratio
        width = float(np.linalg.norm(c0 - c1))
        if not np.isfinite(width) or width < 1e-6:
            return np.nan, ratio
        return vert / width, ratio
    Le, rL = side(L_UP, L_LO, L_CO)
    Re, rR = side(R_UP, R_LO, R_CO)
    ratio = 0.5*(rL + rR)
    # если есть хотя бы 70% точек на обеих сторонах — вернем среднее доступных
    vals = [v for v in [Le, Re] if np.isfinite(v)]
    if ratio >= min_ratio and len(vals) > 0:
        return float(np.mean(vals)), True, 'contours'
    return np.nan, False, 'partial_insufficient'

def ear_from_iris_fallback(i):
    # fallback: используем вертикальный диаметр радужки, нормированный на ширину глаза — работает слабее, но без век
    if face2d[i] is None:
        return np.nan
    lm = np.array(face2d[i], float)
    if irisL[i] is None or irisR[i] is None:
        return np.nan
    Lc0, Lc1 = lm[L_CO[0]], lm[L_CO[1]]
    Rc0, Rc1 = lm[R_CO[0]], lm[R_CO[1]]
    Lw = np.linalg.norm(Lc0 - Lc1)
    Rw = np.linalg.norm(Rc0 - Rc1)
    ivL = float(np.max(irisL[i][:,1]) - np.min(irisL[i][:,1])) if np.asarray(irisL[i]).ndim==2 else np.nan
    ivR = float(np.max(irisR[i][:,1]) - np.min(irisR[i][:,1])) if np.asarray(irisR[i]).ndim==2 else np.nan
    if not np.isfinite(ivL) or not np.isfinite(ivR) or Lw<1e-6 or Rw<1e-6:
        return np.nan
    return float(0.5*(ivL/max(Lw,1e-6) + ivR/max(Rw,1e-6)))

# Переопределяем EAR: сначала пытаемся по контурам (с частичной валидностью), затем fallback по радужке
ear_src = []
ear_new = np.zeros_like(ear)
used_contours = 0
used_partial = 0
used_fallback = 0
missing_reasons = []
for i in range(len(ear)):
    val, ok, reason = ear_from_contours(i, 0.7)
    if ok and np.isfinite(val):
        ear_new[i] = val
        ear_src.append('contours')
        used_contours += 1
        continue
    if reason not in missing_reasons:
        missing_reasons.append(reason)
    fb = ear_from_iris_fallback(i)
    if np.isfinite(fb):
        ear_new[i] = fb
        ear_src.append('fallback')
        used_fallback += 1
    else:
        ear_new[i] = np.nan
        ear_src.append('none')

ear = ear_new
fallback_used = used_fallback > 0
ear_fallback_count = int(used_fallback)
eye_contours_valid_ratio = float(used_contours / max(1, len(ear)))

# EMA сглаживание EAR
ear_s = ema(ear, 0.3)

# Межзрачковое расстояние для нормировки
face2d = np.array(data['face_lm_2d'], dtype=object)
eye_l = np.array(data['raw_pupil_center_left'], dtype=object)
eye_r = np.array(data['raw_pupil_center_right'], dtype=object)

def pair_dist(a, b):
    a = np.array(a, float); b = np.array(b, float)
    return float(np.linalg.norm(a-b))

norm_fallback_count = 0
def interocular(i):
    global norm_fallback_count
    if face2d[i] is None:
        return np.nan
    if (eye_l[i] is not None) and (eye_r[i] is not None):
        return pair_dist(eye_l[i], eye_r[i])
    lm = np.array(face2d[i], float)
    if lm.shape[0] >= 264:
        return pair_dist(lm[33], lm[263])
    # bbox по всему лицу как последний шанс
    xs = lm[:,0]
    if np.all(np.isnan(xs)):
        return np.nan
    norm_fallback_count += 1
    return float(np.nanmax(xs) - np.nanmin(xs))

scale = np.array([interocular(i) for i in range(len(yaw))], float)
scale[~np.isfinite(scale) | (scale <= 1e-6)] = np.nan

# 2) Eye-contact с адаптивными порогами и дебаунсом
yaw_thr = float(max(EYE_CONTACT_YAW_THR_BASE_DEG, np.nanpercentile(np.abs(yaw_s[valid_mask]), 90) if np.any(valid_mask) else EYE_CONTACT_YAW_THR_BASE_DEG))
pitch_thr_raw = float(max(EYE_CONTACT_PITCH_THR_BASE_DEG, np.nanpercentile(np.abs(pitch_s[valid_mask]), 90) if np.any(valid_mask) else EYE_CONTACT_PITCH_THR_BASE_DEG))
# хотфикс: порог pitch ограничиваем [10°, 30°]
pitch_thr = float(min(30.0, max(10.0, pitch_thr_raw)))
eye_raw = (np.abs(yaw_s) <= yaw_thr) & (np.abs(pitch_s) <= pitch_thr) & valid_mask
min_len_eye = max(1, int(round(DEBOUNCE_EYE_SEC * fps)))
eye_contact, eye_false = debounced_binary(eye_raw, min_len_eye)
eye_contact_pct = float(np.mean(eye_contact) * 100.0)

# Loose eye contact (фиксированные пороги)
eye_loose = (np.abs(yaw_s) <= EYE_CONTACT_LOOSE_DEG) & (np.abs(pitch_s) <= EYE_CONTACT_LOOSE_DEG) & valid_mask
eye_contact_loose_pct = float(np.mean(eye_loose) * 100.0)

# Iris-based gaze (радужки) + confidence с поправкой на качество входа
pupilL = np.array(data['raw_pupil_center_left'], dtype=object)
pupilR = np.array(data['raw_pupil_center_right'], dtype=object)
def gaze_conf_val(i):
    if pupilL[i] is None or pupilR[i] is None:
        return np.nan
    px = 0.5 * (float(pupilL[i][0]) + float(pupilR[i][0]))
    py = 0.5 * (float(pupilL[i][1]) + float(pupilR[i][1]))
    dx, dy = abs(px - 0.5), abs(py - 0.5)
    # 1.0 в центре, 0 при отклонении >=0.25
    return float(np.clip(1.0 - max(dx, dy) / 0.25, 0.0, 1.0))

gaze_conf_series = np.array([gaze_conf_val(i) for i in range(len(t))], float)
def _norm01(v, hi):
    try:
        v = float(v)
    except Exception:
        return 0.0
    return float(np.clip((v / hi) if hi>0 else 0.0, 0.0, 1.0))
q_face = 1.0
if 'input_quality' in locals() and input_quality is not None:
    q_blur = _norm01(input_quality.get('blur_laplacian_median', 0.0), 200.0)
    q_bright = _norm01(input_quality.get('brightness_var_median', 0.0), 3000.0)
    q_shadow = float(1.0 - np.clip(input_quality.get('shadow_pct_median', 0.0), 0.0, 1.0))
    q_face = float(np.clip(0.5*q_blur + 0.3*q_bright + 0.2*q_shadow, 0.0, 1.0))
gaze_conf_adj_series = gaze_conf_series * q_face
gaze_conf_mean = float(np.nanmean(gaze_conf_series)) if len(gaze_conf_series) else 0.0
gaze_conf_median = float(np.nanmedian(gaze_conf_series)) if len(gaze_conf_series) else 0.0
gaze_conf_min = float(np.nanmin(gaze_conf_series)) if np.any(np.isfinite(gaze_conf_series)) else 0.0
gaze_conf_adj = {
    'mean': float(np.nanmean(gaze_conf_adj_series)) if len(gaze_conf_adj_series) else 0.0,
    'median': float(np.nanmedian(gaze_conf_adj_series)) if len(gaze_conf_adj_series) else 0.0,
    'min': float(np.nanmin(gaze_conf_adj_series)) if np.any(np.isfinite(gaze_conf_adj_series)) else 0.0,
}

def gaze_center_ok(i, thr=0.08):
    if pupilL[i] is None or pupilR[i] is None:
        return False
    px = 0.5 * (float(pupilL[i][0]) + float(pupilR[i][0]))
    py = 0.5 * (float(pupilL[i][1]) + float(pupilR[i][1]))
    return (abs(px - 0.5) <= thr) and (abs(py - 0.5) <= thr)

gaze_mask = np.array([gaze_center_ok(i) for i in range(len(t))], bool) & valid_mask
eye_contact_gaze_pct = float(np.mean(gaze_mask) * 100.0)
gaze_conf_median_adj = float(np.nanmedian(gaze_conf_adj_series)) if len(gaze_conf_adj_series) else 0.0
use_gaze = (gaze_conf_median_adj >= 0.12)
eye_contact_method = 'gaze' if (use_gaze and (eye_contact_gaze_pct >= eye_contact_pct)) else 'head'

# 3) Моргания: сегментируем на непрерывные валидные участки (gap > 0.5с — разрыв)
gap_frames = max(1, int(round(GAP_SPLIT_SEC * fps)))

def segments_from_valid(mask):
    segs = []
    i = 0
    n = len(mask)
    while i < n:
        # пропускаем невалидные
        while i < n and not mask[i]:
            i += 1
        if i >= n:
            break
        j = i
        gap = 0
        while j < n:
            if mask[j]:
                gap = 0
                j += 1
            else:
                gap += 1
                if gap > gap_frames:
                    break
                j += 1
        segs.append((i, j))
        i = j
    return segs

segs = segments_from_valid(valid_mask)
blink_min_frames = 2 if fps < 25 else 3

blink_flags = np.zeros_like(valid_mask, dtype=bool)
ear_thr_vals = []
blink_candidates = 0
blink_segments = []
for (a, b) in segs:
    if b - a < max(5, blink_min_frames+1):
        continue
    seg = ear_s[a:b]
    thr = adaptive_ear_threshold(seg)
    ear_thr_vals.append(thr)
    raw = (seg < thr)
    deb, _ = debounced_binary(raw, blink_min_frames)
    # candidates = нарастания deb
    onsets = np.where((deb.astype(int) > np.roll(deb.astype(int), 1)))[0]
    # применяем рефрактерный период
    refractory_frames = max(1, int(round(REFRACTORY_MS/1000.0 * fps)))
    filtered_onsets = []
    last = -10**9
    for o in onsets:
        if o - last >= refractory_frames:
            filtered_onsets.append(o)
            last = o
    blink_candidates += int(len(onsets))
    below_ratio = float(np.mean(raw)) if len(raw)>0 else 0.0
    blink_segments.append({'start_idx': int(a), 'end_idx': int(b), 'thr': float(thr), 'below_thr_ratio': float(below_ratio), 'candidates': int(len(onsets)), 'accepted': int(len(filtered_onsets))})
    # восстановим флаги по принятым эпизодам (просто оставим deb, он уже с дебаунсом и рефрактерность влияет на подсчёт onsets)
    blink_flags[a:b] = deb

ear_thr = float(np.nanmedian(ear_thr_vals)) if ear_thr_vals else adaptive_ear_threshold(ear_s)
blinks_total = int(np.sum((blink_flags.astype(int) > np.roll(blink_flags.astype(int), 1)).astype(int)))
duration_min = (t[-1]-t[0])/60.0 if len(t) > 1 else 0.0
blinks_per_min = float(blinks_total / duration_min) if duration_min > 0 else float('nan')

# 4) Улыбка и Duchenne proxy и AU‑прокси
def mouth_corner_dist(i):
    if face2d[i] is None:
        return np.nan
    lm = np.array(face2d[i], float)
    if lm.shape[0] < 292:
        return np.nan
    return pair_dist(lm[61], lm[291])

mouth_d = np.array([mouth_corner_dist(i) for i in range(len(yaw))], float)
smile_intensity = mouth_d / scale
def robust_norm01(x):
    x = np.asarray(x, float)
    lo, hi = np.nanpercentile(x, 10), np.nanpercentile(x, 90)
    if hi-lo <= 1e-6:
        return np.zeros_like(x)
    z = (x - lo) / (hi - lo)
    return np.clip(z, 0, 1)
smile_intensity = robust_norm01(smile_intensity)
ear_base = float(np.nanmedian(ear_s))
duchenne = smile_intensity * np.clip((ear_base - ear_s) / max(ear_base, 1e-6), 0, 1)

# AU12 (lip corner puller) proxy: average lift of corners relative to mouth midline, normalized by mouth width
def au12_proxy(i):
    if face2d[i] is None:
        return 0.0
    lm = np.array(face2d[i], float)
    if lm.shape[0] < 292:
        return 0.0
    cL, cR = lm[61], lm[291]
    mouth_w = float(np.linalg.norm(cL - cR))
    mid_up, mid_lo = lm[13], lm[14]
    mid_y = 0.5 * (float(mid_up[1]) + float(mid_lo[1]))
    liftL = (mid_y - float(cL[1]))  # up is negative y -> positive lift when y decreases
    liftR = (mid_y - float(cR[1]))
    lift = 0.5 * (liftL + liftR)
    return float(safe_div(lift, mouth_w))

# AU6 (cheek raiser) proxy: lower eyelid goes up relative to eye line, normalized by interocular
L_LO = [145, 144, 153, 154, 155]
R_LO = [374, 380, 381, 382, 263]
def au6_proxy(i):
    if face2d[i] is None:
        return 0.0
    lm = np.array(face2d[i], float)
    if lm.shape[0] < 383:
        return 0.0
    # Left eye line between corners 33 and 133; right between 362 and 263
    eyeL_line_y = 0.5 * (lm[33,1] + lm[133,1])
    eyeR_line_y = 0.5 * (lm[362,1] + lm[263,1])
    lowerL_y = float(np.mean(lm[L_LO,1]))
    lowerR_y = float(np.mean(lm[R_LO,1]))
    raiseL = eyeL_line_y - lowerL_y
    raiseR = eyeR_line_y - lowerR_y
    interoc = safe_div(np.linalg.norm(lm[33]-lm[263]), 1.0)  # returns 0 if invalid
    if interoc <= 0:
        return 0.0
    return float((raiseL + raiseR) * 0.5 / interoc)

au12 = np.array([au12_proxy(i) for i in range(len(yaw))], float)
au6 = np.array([au6_proxy(i) for i in range(len(yaw))], float)

# Нормировка AU через z-score по baseline (первые ~1.5 c) и MAD
def robust_z_baseline(x, baseline_sec=1.5):
    x = np.asarray(x, float)
    if len(t) > 1:
        n0 = max(1, int(round(baseline_sec * fps)))
    else:
        n0 = len(x)
    base = x[:min(len(x), n0)]
    m = np.nanmedian(base)
    s = mad(base)
    s = s if s > 1e-6 else 1.0
    return (x - m) / s, m

au12_z, au12_baseline = robust_z_baseline(au12)
au6_z, au6_baseline = robust_z_baseline(au6)
# Отбрасывание выбросов и клиппинг для отчётных диапазонов
au6_outlier_pct_target = 0.03
if len(au6) > 0:
    p2, p98 = np.nanpercentile(au6, [2, 98])
    mask = (au6 >= p2) & (au6 <= p98)
    out_pct = float(1.0 - (np.sum(mask) / max(1, len(au6))))
    # Пытаемся ужать до [P1..P99], если не вписываемся в цель
    if out_pct > au6_outlier_pct_target:
        p1, p99 = np.nanpercentile(au6, [1, 99])
        mask2 = (au6 >= p1) & (au6 <= p99)
        out_pct2 = float(1.0 - (np.sum(mask2) / max(1, len(au6))))
        if out_pct2 <= out_pct:
            au6_clip_min, au6_clip_max = float(p1), float(p99)
            au6_outlier_pct = out_pct2
            au6_clip_strategy = 'P1..P99'
        else:
            au6_clip_min, au6_clip_max = float(p2), float(p98)
            au6_outlier_pct = out_pct
            au6_clip_strategy = 'P2..P98'
    else:
        au6_clip_min, au6_clip_max = float(p2), float(p98)
        au6_outlier_pct = out_pct
        au6_clip_strategy = 'P2..P98'
else:
    au6_clip_min = au6_clip_max = 0.0
    au6_outlier_pct = 0.0
    au6_clip_strategy = 'none'
duchenne_mask = (au12_z > 1.0) & (au6_z > 1.0)
duchenne_prob = 1.0 / (1.0 + np.exp(-(0.8*au12_z + 0.6*au6_z)))
min_len_smile = max(1, int(round(DEBOUNCE_SMILE_SEC * fps)))
smile_on_raw = duchenne_prob > 0.6
smile_off_raw = duchenne_prob < 0.4
smile_on, _ = debounced_binary(smile_on_raw, max(min_len_smile, int(round(0.2*fps))))
smile_off, _ = debounced_binary(smile_off_raw, max(min_len_smile, int(round(0.2*fps))))
on_idx = int(np.argmax(smile_on)) if np.any(smile_on) else None
off_idx = None
if on_idx is not None:
    # ищем первый офф после онсета
    after = smile_off[on_idx:]
    if np.any(after):
        off_idx = int(on_idx + np.argmax(after))
smile_onset_sec = float(t[on_idx]) if on_idx is not None else None
smile_offset_sec = float(t[off_idx]) if off_idx is not None else None
smile_episodes = []
if on_idx is not None and off_idx is not None and off_idx > on_idx:
    smile_episodes.append({'start_sec': float(t[on_idx]), 'end_sec': float(t[off_idx]), 'duration_sec': float(t[off_idx]-t[on_idx])})

# 5) Покрытие и пропуски
def longest_run_false(mask):
    best = cur = 0
    for v in mask:
        if not v:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best

max_drop_frames = int(longest_run_false(valid_mask))
dropped_consecutive_max_sec = float(max_drop_frames / fps)
interp_used_sec = 0.0  # интерполяцию не применяем здесь явно

# 6) Руки — базовая сводка
lh_present = np.array([bool(v) for v in data['left_hand_present']])
rh_present = np.array([bool(v) for v in data['right_hand_present']])
valid_hands_ratio = float(np.mean(lh_present | rh_present)) if len(lh_present) else 0.0

# 7) Временные ряды и сохранение
ts = {
    'frame_idx': np.array(data['frame_idx']).astype(int).tolist(),
    't_sec': t.tolist(),
    'valid': valid_mask.astype(bool).tolist(),
    'yaw_deg': yaw_s.tolist(),
    'pitch_deg': pitch_s.tolist(),
    'eye_contact': eye_contact.astype(bool).tolist(),
    'ear': ear_s.tolist(),
    'ear_thr': [float(ear_thr)]*len(ear),
    'blink': blink_flags.astype(bool).tolist(),
    'smile_intensity': smile_intensity.tolist(),
    'duchenne': duchenne.tolist(),
    'au12': au12.tolist(),
    'au6': au6.tolist(),
    'duchenne_mask': duchenne_mask.astype(bool).tolist(),
    'duchenne_prob': duchenne_prob.tolist(),
    'eye_contact_loose': eye_loose.astype(bool).tolist(),
    'gaze_conf': gaze_conf_series.tolist(),
    'gaze_conf_adj': gaze_conf_adj_series.tolist(),
}

import pyarrow as pa, pyarrow.parquet as pq
ts_tbl = pa.Table.from_pydict(ts)
ts_path = DIAG_DIR / 'time_series.parquet'
pq.write_table(ts_tbl, ts_path)

# 6) Input quality metrics (подвыборка кадров) — внутри diagnostic ячейки
def _sample_indices(k):
    n = len(t)
    if n == 0 or k <= 0:
        return []
    ids = np.linspace(0, n-1, min(k, n)).astype(int)
    return list(map(int, ids))

def _face_bbox_px(i):
    if face2d[i] is None:
        return None
    lm = np.array(face2d[i], float)
    if lm.ndim != 2 or lm.shape[0] < 3:
        return None
    xs = lm[:,0]; ys = lm[:,1]
    x0 = float(np.nanmin(xs)); x1 = float(np.nanmax(xs))
    y0 = float(np.nanmin(ys)); y1 = float(np.nanmax(ys))
    w = int(data['frame_w'][i]); h = int(data['frame_h'][i])
    return int(x0*w), int(y0*h), int(x1*w), int(y1*h)

def compute_input_quality(samples=12):
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        return None
    idxs = _sample_indices(samples)
    face_h_list, blur_list, bright_var, shadow_list = [], [], [], []
    for i in idxs:
        bb = _face_bbox_px(i)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(data['frame_idx'][i]))
        ok, frame = cap.read()
        if not ok or bb is None:
            continue
        x0,y0,x1,y1 = bb
        x0=max(0,x0);y0=max(0,y0);x1=min(frame.shape[1]-1,x1);y1=min(frame.shape[0]-1,y1)
        roi = frame[y0:y1, x0:x1]
        if roi.size == 0:
            continue
        face_h_list.append(max(0, y1-y0))
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.Laplacian(gray, cv2.CV_64F).var()
        blur_list.append(float(blur))
        var = float(gray.var())
        bright_var.append(var)
        shadow = float(np.mean(gray < 30.0))
        shadow_list.append(shadow)
    cap.release()
    if len(face_h_list)==0:
        return None
    return {
        'face_height_px_median': float(np.median(face_h_list)),
        'blur_laplacian_median': float(np.median(blur_list)) if blur_list else None,
        'brightness_var_median': float(np.median(bright_var)) if bright_var else None,
        'shadow_pct_median': float(np.median(shadow_list)) if shadow_list else None,
    }

input_quality = compute_input_quality(12)
low_quality_input = False
if input_quality is not None:
    if input_quality['face_height_px_median'] < 180 or (input_quality['blur_laplacian_median'] is not None and input_quality['blur_laplacian_median'] < 50) or (input_quality['shadow_pct_median'] is not None and input_quality['shadow_pct_median'] > 0.5):
        low_quality_input = True

# 8) Summary.json and composite score (единая схема)
def score_obj(value, ok: bool, reason: str | None = None):
    if ok and np.isfinite(value):
        return {'value': float(value), 'status': 'ok', 'reason': None}
    return {'value': None, 'status': 'not_available', 'reason': reason or 'insufficient_data'}

sub_eye = eye_contact_pct/100.0
sub_smile = float(np.nanmean(duchenne_prob)) if np.isfinite(np.nanmean(duchenne_prob)) else np.nan
hands_visible_ratio = float(np.mean(np.array([bool(v) for v in data['left_hand_present']]) | np.array([bool(v) for v in data['right_hand_present']]))) if len(data['frame_idx']) else 0.0
head_only = hands_visible_ratio < 0.10
sub_posture = np.nan
sub_gestures = np.nan
sub_energy = np.nan

scores_detail = {
    'eye_contact': score_obj(sub_eye, np.isfinite(sub_eye), 'no_eye_contact_series'),
    'smile_naturalness': score_obj(sub_smile, np.isfinite(sub_smile), 'no_duchenne_series'),
    'posture_openness': ({'value': None, 'status': 'not_applicable', 'reason': 'head_only'} if head_only else score_obj(sub_posture, np.isfinite(sub_posture), 'insufficient_valid_samples')),
    'gestures': (score_obj(sub_gestures, np.isfinite(sub_gestures), 'insufficient_visibility') if hands_visible_ratio < 0.10 else score_obj(sub_gestures, np.isfinite(sub_gestures), 'insufficient_valid_samples')),
    'nonverbal_energy': None,
}

# Posture acceptance logic (relaxed)
W = int(data['frame_w'][0]) if N>0 else 0
H = int(data['frame_h'][0]) if N>0 else 0
def px_span(i, a, b):
    if pose2d[i] is None:
        return np.nan
    p = np.array(pose2d[i], float)
    if p.ndim != 2 or p.shape[0] <= max(a,b):
        return np.nan
    ax, ay = float(p[a,0])*W, float(p[a,1])*H
    bx, by = float(p[b,0])*W, float(p[b,1])*H
    return float(np.hypot(ax-bx, ay-by))
shoulders_span_px = np.array([px_span(i, 11, 12) for i in range(N)], float)
hips_span_px = np.array([px_span(i, 23, 24) for i in range(N)], float)
neck_y = np.array([ (np.array(pose2d[i],float)[11,1]+np.array(pose2d[i],float)[12,1])/2.0 if pose2d[i] is not None and np.array(pose2d[i]).shape[0]>12 else np.nan for i in range(N)], float)
hips_y = np.array([ (np.array(pose2d[i],float)[23,1]+np.array(pose2d[i],float)[24,1])/2.0 if pose2d[i] is not None and np.array(pose2d[i]).shape[0]>24 else np.nan for i in range(N)], float)
torso_h_px = np.abs(neck_y - hips_y) * H
median_shoulders = float(np.nanmedian(shoulders_span_px)) if N>0 else 0.0
median_torso = float(np.nanmedian(torso_h_px)) if N>0 else 0.0
TORSO_MIN_HEIGHT_PX = 90.0
SHOULDERS_MIN_SPAN_PX = 140.0
POSE_MIN_VISIBLE_FRAMES_RATIO = 0.30
valid_pose_ratio = float(np.mean(pose_pres >= POSE_THR)) if len(pose_pres) else 0.0
torso_ok = bool(median_torso >= TORSO_MIN_HEIGHT_PX)
shoulders_ok = bool(median_shoulders >= SHOULDERS_MIN_SPAN_PX)
if (valid_pose_ratio >= 0.80 and hands_visible_ratio >= 0.50):
    scores_detail['posture_openness'] = {'value': float(min(1.0, median_shoulders/max(SHOULDERS_MIN_SPAN_PX,1.0))), 'status': 'ok', 'reason': None}
elif (valid_pose_ratio >= POSE_MIN_VISIBLE_FRAMES_RATIO) and (torso_ok or shoulders_ok):
    scores_detail['posture_openness'] = {'value': float(min(1.0, median_shoulders/max(SHOULDERS_MIN_SPAN_PX,1.0))), 'status': 'low_confidence', 'reason': 'weak_pose_conf'}
else:
    # keep previous value (likely not_available)
    pass
 # Наследуем самый строгий статус в nonverbal_energy
def strictest(*statuses):
    order = {'ok':3, 'low_confidence':2, 'not_available':1, 'not_applicable':1}
    st = 'not_available'
    for s in statuses:
        if s in order and order[s] < order.get(st, 99):
            st = s
    return st
st_post = scores_detail['posture_openness']['status']
st_gest = scores_detail['gestures']['status']
nv_status = strictest(st_post, st_gest)
scores_detail['nonverbal_energy'] = {'value': None, 'status': nv_status, 'reason': 'insufficient_visibility' if hands_visible_ratio < 0.10 else 'insufficient_valid_samples'}

# Head-driven energy (для head-only): амплитуда yaw/pitch и вариативность AU
def norm01(v, maxv):
    return float(np.clip(abs(v)/maxv, 0, 1))
amp_yaw = float(np.nanstd(yaw_s))
amp_pitch = float(np.nanstd(pitch_s))
head_motion = 0.5*norm01(amp_yaw, 30.0) + 0.5*norm01(amp_pitch, 20.0)
au_var = float(np.nanstd(au12_z) + np.nanstd(au6_z)) / 4.0
head_energy = float(np.clip(0.5*head_motion + 0.5*au_var, 0, 1))
scores_detail['nonverbal_energy_head'] = {'value': head_energy if head_only else None, 'status': 'ok' if head_only else 'not_applicable', 'reason': 'head_only' if head_only else None}
if head_only and scores_detail['nonverbal_energy']['value'] is None:
    scores_detail['nonverbal_energy'] = {'value': head_energy, 'status': 'ok', 'reason': None}

# Gestures при частичной видимости: оцениваем интенсивность запястий
pose2d = np.array(data['pose_lm_2d'], dtype=object)
def get_pose_xy(i, idx):
    if pose2d[i] is None:
        return None
    p = np.array(pose2d[i], float)
    if p.ndim != 2 or p.shape[0] <= idx:
        return None
    return p[idx]
L_WR, R_WR = 15, 16
def traj(idx):
    return np.array([get_pose_xy(i, idx) for i in range(N)], dtype=object)
def vel(series_xy):
    v = []
    prev = None
    for p in series_xy:
        if p is None or (isinstance(p, float) and np.isnan(p)):
            v.append(np.nan)
        else:
            if prev is None:
                v.append(np.nan)
            else:
                v.append(pair_dist(prev, p))
            prev = p
    return np.array(v, float) / (t[1]-t[0] if len(t)>1 else 1.0)
lw = traj(L_WR); rw = traj(R_WR)
v_lw = vel(lw); v_rw = vel(rw)
present = np.array([bool(v) for v in data['left_hand_present']]) | np.array([bool(v) for v in data['right_hand_present']])
wrists_ok = np.isfinite(v_lw) | np.isfinite(v_rw)
occlusion_pct = float(1.0 - (np.sum(present & wrists_ok) / max(1, np.sum(present)))) if np.sum(present)>0 else 1.0
vel_all = np.hstack([v_lw[np.isfinite(v_lw)], v_rw[np.isfinite(v_rw)]])
gesture_raw = float(np.nanpercentile(vel_all, 95)) if vel_all.size>0 else np.nan
if vel_all.size>10:
    p10, p97 = np.nanpercentile(vel_all, [10, 97])
    scale_min, scale_max = float(p10), float(p97)
    denom = max(1e-6, scale_max - scale_min)
    # нормированный z по шкале [P10..P97]
    gesture_unclipped = float((gesture_raw - scale_min)/denom) if np.isfinite(gesture_raw) else np.nan
    # мягкий cap по P97 и логистическое сжатие
    gesture_raw_capped = float(min(gesture_raw, scale_max)) if np.isfinite(gesture_raw) else np.nan
    z_capped = float((gesture_raw_capped - scale_min)/denom) if np.isfinite(gesture_raw_capped) else np.nan
    cap_k, cap_z0 = 2.5, 0.5
    gesture_value_capped = float(1.0/(1.0 + np.exp(-cap_k * (z_capped - cap_z0)))) if np.isfinite(z_capped) else np.nan
    gesture_norm = float(np.clip(gesture_value_capped, 0.0, 1.0)) if np.isfinite(gesture_value_capped) else np.nan
else:
    scale_min = scale_max = 0.0
    gesture_unclipped = np.nan
    gesture_value_capped = np.nan
    gesture_norm = np.nan
gesture_reason = None
if hands_visible_ratio >= 0.4 and occlusion_pct < 0.2:
    # уверенная видимость: не даём уйти в 0 полностью
    if np.isfinite(gesture_norm):
        gesture_norm = max(0.05, gesture_norm)
    scores_detail['gestures'] = {'value': float(gesture_norm) if np.isfinite(gesture_norm) else None, 'status': 'ok', 'reason': None}
    gesture_reason = 'ok'
elif hands_visible_ratio >= 0.2:
    scores_detail['gestures'] = {'value': float(gesture_norm) if np.isfinite(gesture_norm) else None, 'status': 'low_confidence', 'reason': 'partial_visibility'}
    gesture_reason = 'partial_visibility'
else:
    scores_detail['gestures'] = {'value': None, 'status': 'not_available', 'reason': 'insufficient_visibility'}
    gesture_reason = 'low_visibility'

base_weights = {'eye_contact':0.2,'smile_naturalness':0.35,'posture_openness':0.1,'gestures':0.15,'nonverbal_energy':0.2}
weights = base_weights.copy()
if scores_detail['gestures']['status'] == 'ok' and hands_visible_ratio >= 0.4:
    weights['gestures'] = 0.25
    rem = 1.0 - weights['gestures']
    rest = ['eye_contact','smile_naturalness','posture_openness','nonverbal_energy']
    s = sum(base_weights[k] for k in rest)
    for k in rest:
        weights[k] = rem * (base_weights[k]/s)
if scores_detail['posture_openness']['status'] == 'ok':
    weights['posture_openness'] += 0.05; weights['nonverbal_energy'] -= 0.05

# Штраф за качество и метод
quality_penalty = 1.0
quality_flags = {}
if input_quality is not None:
    blur_bad = (input_quality.get('blur_laplacian_median') is not None) and (input_quality['blur_laplacian_median'] < 50)
    bright_bad = (input_quality.get('brightness_var_median') is not None) and (input_quality['brightness_var_median'] < 1500)
    shadow_bad = (input_quality.get('shadow_pct_median') is not None) and (input_quality['shadow_pct_median'] > 0.15)
    quality_flags = {'blur_bad': bool(blur_bad), 'brightness_bad': bool(bright_bad), 'shadow_bad': bool(shadow_bad)}
    penalty = 0.0
    if blur_bad: penalty += 0.15
    if bright_bad: penalty += 0.10
    if shadow_bad: penalty += 0.10
    quality_penalty = float(np.clip(1.0 - penalty, 0.6, 1.0))
    if (blur_bad or shadow_bad) and scores_detail['nonverbal_energy']['value'] is not None and scores_detail['nonverbal_energy']['status']=='ok':
        scores_detail['nonverbal_energy']['value'] *= 0.7
# Cap maximum quality penalty (not worse than QUALITY_PENALTY_MAX)
quality_penalty = float(max(QUALITY_PENALTY_MAX, quality_penalty))
method_penalty = 1.0
if eye_contact_method == 'head':
    # методический штраф: ослабляем вклад eye_contact и head-energy
    if 'eye_contact' in scores_detail and scores_detail['eye_contact']['value'] is not None:
        scores_detail['eye_contact']['value'] *= 0.85
    if scores_detail['nonverbal_energy']['value'] is not None:
        scores_detail['nonverbal_energy']['value'] *= 0.5
    method_penalty = 0.85

behavior_value = 0.0
available = False
contrib = {}
for k, w in weights.items():
    v = scores_detail[k]['value']
    c = w * (0.0 if v is None else v)
    contrib[k] = float(c)
    behavior_value += c
    if v is not None:
        available = True
# Softer reduction of contributions for low quality
if quality_flags.get('brightness_bad'):
    contrib['nonverbal_energy'] = 0.5 * contrib.get('nonverbal_energy', 0.0)
if quality_flags.get('blur_bad'):
    contrib['eye_contact'] = 0.5 * contrib.get('eye_contact', 0.0)
behavior_value = sum(contrib.values())
# Quality floor при хорошем входе
if input_quality is not None and (input_quality.get('blur_laplacian_median',0)>=80 and input_quality.get('brightness_var_median',0)>=1500 and input_quality.get('shadow_pct_median',1.0)<=0.15):
    behavior_value = max(behavior_value, 0.15)  # 15% до масштабирования в 0..100
# Считаем локально отсутствие лица до блока counters
no_face_frames_local = int(np.sum(face_pres < 1e-6))
if no_face_frames_local == 0:
    face_presence_penalty = 1.0
    face_presence_reason = 'ok'
else:
    r_missing = no_face_frames_local / max(1, N)
    face_presence_penalty = float(1.0 - min(0.5, r_missing))
    face_presence_reason = 'missing_face_frames'
face_presence_penalty = float(max(FACE_PRESENCE_PENALTY_MIN, face_presence_penalty))
# Apply penalties and convert to 0..100
behavior_value = float(100.0 * behavior_value * quality_penalty * method_penalty * face_presence_penalty)
nan_inputs = [k for k,v in scores_detail.items() if v['value'] is None]
behavior_score = {'value': behavior_value if available else None, 'status': 'ok' if available else 'not_available', 'reason': None if available else 'insufficient_valid_samples'}
summary = {
  'video_id': str(VIDEO_ID),
  'frames_total': int(N),
  'coverage': {
      'valid_face_ratio': float(np.mean(face_pres >= FACE_THR)),
      'valid_pose_ratio': float(np.mean(pose_pres >= POSE_THR)),
      'valid_hands_ratio': float(valid_hands_ratio),
      'valid_frames_ratio': float(valid_frames_ratio),
      'dropped_consecutive_max_sec': float(dropped_consecutive_max_sec),
      'interp_used_sec': float(interp_used_sec),
  },
  'head_pose': {
      'units': pose_units,
      'yaw_min': float(np.nanmin(yaw_s)),
      'yaw_max': float(np.nanmax(yaw_s)),
      'yaw_median': float(np.nanmedian(yaw_s)),
      'pitch_min': float(np.nanmin(pitch_s)),
      'pitch_max': float(np.nanmax(pitch_s)),
      'pitch_median': float(np.nanmedian(pitch_s)),
      'eye_contact_thresholds': {'yaw_deg': float(yaw_thr), 'pitch_deg': float(pitch_thr), 'loose_deg': float(EYE_CONTACT_LOOSE_DEG)},
      'eye_contact_pct': float(eye_contact_pct),
      'eye_contact_loose_pct': float(eye_contact_loose_pct),
      'gaze_jitter': float(gaze_jitter),
      'filters': {'pose': f'EMA({EMA_ALPHA})'},
      'eye_contact_method': eye_contact_method,
  },
  'blinks': {
      'EAR_med': float(np.nanmedian(ear_s)),
      'EAR_thr': float(ear_thr),
      'blinks_total': int(blinks_total),
      'blinks_per_min': float(blinks_per_min) if not math.isnan(blinks_per_min) else None,
      'blink_algo': 'adaptive_mad',
      'fallback_used': bool(fallback_used),
      'gap_split_sec': float(GAP_SPLIT_SEC),
      'blink_minlen_frames': int(blink_min_frames),
      'refractory_ms': int(REFRACTORY_MS),
      'blink_candidates': int(blink_candidates),
      'segments': blink_segments,
  },
  'smile': {
      'AU12': float(np.nanmean(au12)) if np.isfinite(np.nanmean(au12)) else 0.0,
      'AU6': float(np.nanmean(au6)) if np.isfinite(np.nanmean(au6)) else 0.0,
      'duchenne': float(np.nanmean(duchenne_prob)) if np.isfinite(np.nanmean(duchenne_prob)) else None,
      'onset': smile_onset_sec,
      'offset': smile_offset_sec,
      'episodes': smile_episodes,
      'au_norm': 'zscore_mad_baseline',
      'au6_baseline': float(au6_baseline),
      'au6_norm_range': {
          'min': float(np.nanpercentile(au6_z, 2)) if len(au6_z)>0 else 0.0,
          'max': float(np.nanpercentile(au6_z, 98)) if len(au6_z)>0 else 0.0,
      },
      'au6_outlier_pct': float(au6_outlier_pct),
      'au6_outlier_pct_target': 0.03,
      'au6_clip_strategy': au6_clip_strategy,
      'au6_clip_range': {'min': float(au6_clip_min), 'max': float(au6_clip_max)},
  },
  'hands_gestures': {
      'visible_ratio': float(100.0 * valid_hands_ratio),
      'gesture_used': bool(scores_detail['gestures']['status']!='not_available'),
      **({
          'gesture_intensity_raw': float(gesture_raw),
          'gesture_scale_range': {'p10': float(scale_min), 'p97': float(scale_max)},
          'gesture_value_unclipped': float(gesture_unclipped),
          'gesture_value_capped': float(gesture_value_capped),
          'gesture_cap': {'type':'logistic','k': 2.5, 'z0': 0.5},
      } if (scores_detail['gestures']['status']!='not_available' and np.isfinite(gesture_raw) and np.isfinite(gesture_unclipped) and np.isfinite(gesture_value_capped)) else {}),
      'gesture_reason': gesture_reason,
      'occlusion_pct': float(occlusion_pct),
  },
  'posture': {
      'roll_median_deg': float(np.nanmedian([float(v) for v in data['raw_head_pose_roll']])),
  },
  'input_quality': input_quality,
  'nan_counters': {
      'ear_nan_count': int(np.sum(~np.isfinite(ear_s))),
      'yaw_nan_count': int(np.sum(~np.isfinite(yaw))),
      'pitch_nan_count': int(np.sum(~np.isfinite(pitch))),
      'norm_fallback_count': int(norm_fallback_count),
      'ear_fallback_count': int(ear_fallback_count),
  },
  'diagnostics': [],
  'scores': scores_detail | {'behavior_attractiveness_score': behavior_score},
  'nan_inputs': nan_inputs,
  'schema_version': 8,
  'filters': {
      'pose': {'filter': f'EMA({EMA_ALPHA})'},
      'ear': {'filter': f'EMA({EMA_ALPHA})', 'mad_window': MAD_WINDOW, 'min_thr': float(EAR_MIN_HOTFIX), 'blink_minlen_frames': int(blink_min_frames), 'gap_split_sec': float(GAP_SPLIT_SEC), 'refractory_ms': int(REFRACTORY_MS)},
      'eye_contact': {'percentile': 90, 'strict_deg': {'yaw': float(yaw_thr), 'pitch': float(pitch_thr)}, 'loose_deg': float(EYE_CONTACT_LOOSE_DEG)}
  },
  'gaze_conf': {'mean': gaze_conf_mean, 'median': gaze_conf_median, 'min': gaze_conf_min},
  'gaze_conf_adj': {'mean': float(np.nanmean(gaze_conf_adj_series)) if len(gaze_conf_adj_series) else 0.0, 'median': float(np.nanmedian(gaze_conf_adj_series)) if len(gaze_conf_adj_series) else 0.0, 'min': float(np.nanmin(gaze_conf_adj_series)) if np.any(np.isfinite(gaze_conf_adj_series)) else 0.0},
  'gaze_method_used': eye_contact_method,
  'bas_breakdown': {
      'weights': {k: float(v) for k,v in weights.items()},
      'contrib': contrib,
      'quality_penalty': float(quality_penalty),
      'method_penalty': float(method_penalty),
      'face_presence_penalty': float(face_presence_penalty),
      'face_presence_reason': face_presence_reason,
      'quality_flags': quality_flags,
  }
}

diags = []
if pose_units.startswith('rad'):
    diags.append('pose_units_mismatch')
if blinks_total == 0:
    diags.append('no_blinks_detected')
if not np.isfinite(np.nanmean(duchenne_prob)):
    diags.append('duchenne_is_nan')
if valid_frames_ratio < 0.5:
    diags.append('low_valid_frames_ratio')
if not (EAR_MIN <= summary['blinks']['EAR_thr'] <= EAR_MAX):
    diags.append('ear_threshold_out_of_bounds')
if pose_unwrap_applied:
    diags.append('pose_unwrap_applied')
if fallback_used:
    diags.append('ear_fallback_used')
# Eye contours availability
idx_path = OUT_DIR / 'indices.json'
missing_eye_contours = False
missing_ratio = 0.0
if idx_path.exists():
    try:
        _idx = json.loads(Path(idx_path).read_text())
        if not _idx.get('left_eye_contour_indices') or not _idx.get('right_eye_contour_indices'):
            missing_eye_contours = True
    except Exception:
        missing_eye_contours = True
fallback_ratio = float(ear_fallback_count) / max(1, len(ear_s))
if missing_eye_contours and eye_contours_valid_ratio < 0.7:
    diags.append('missing_eye_contours')
diags.append(f'ear_fallback_ratio={fallback_ratio:.3f}')
diags.append(f'eye_contours_valid_ratio={eye_contours_valid_ratio:.3f}')
if low_quality_input:
    diags.append('low_quality_input')
if eye_contact_method == 'head':
    diags.append('gaze_head_fallback')
diags.append('au6_baseline_applied')
landmarks_missing_reasons = []
if missing_eye_contours:
    landmarks_missing_reasons.append('model_off')
landmarks_missing_reasons += [r for r in missing_reasons if r not in landmarks_missing_reasons]
summary['diagnostics'] = diags
summary['eye_contours_valid_ratio'] = float(eye_contours_valid_ratio)
summary['landmarks_missing_reasons'] = landmarks_missing_reasons
summary['hands_valid_ratio_used_for_gestures'] = float(hands_visible_ratio)
summary['hands_gestures']['occlusion_pct'] = float(occlusion_pct)

# Counters
no_face_frames = int(np.sum(face_pres < 1e-6))
model_off_frames = int(np.sum((face_pres >= 1e-6) & np.array([f is None for f in face2d])))
summary['counters'] = {
    'model_off_frames': int(model_off_frames),
    'no_face_frames': int(no_face_frames),
}

# Эпизоды eye contact (strict и loose)
def _segments_from_mask(mask_bool, min_len_frames):
    segs = []
    i = 0; n = len(mask_bool)
    while i < n:
        if not mask_bool[i]:
            i += 1; continue
        j = i
        while j < n and mask_bool[j]:
            j += 1
        if (j - i) >= min_len_frames:
            segs.append({'start_sec': float(t[i]), 'end_sec': float(t[j-1])})
        i = j
    return segs
def _merge_segments(segs, gap_sec):
    if not segs:
        return []
    out = [segs[0].copy()]
    for s in segs[1:]:
        if s['start_sec'] - out[-1]['end_sec'] <= gap_sec:
            out[-1]['end_sec'] = s['end_sec']
        else:
            out.append(s.copy())
    for s in out:
        s['duration_sec'] = float(s['end_sec'] - s['start_sec'])
    return out

# Build eye-contact segments with merging pipeline
min_frames_raw = max(1, int(round(EYE_MIN_EPISODE_SEC * fps)))
segs_strict_raw = _segments_from_mask(eye_contact, min_frames_raw)
segs_loose_raw = _segments_from_mask(eye_loose, min_frames_raw)
segs_strict = _merge_segments(segs_strict_raw, EYE_MERGE_GAP_SEC)
segs_loose = _merge_segments(segs_loose_raw, EYE_MERGE_GAP_SEC)
segs_strict = [s for s in segs_strict if s['duration_sec'] >= EYE_MIN_EPISODE_SEC_FINAL]
segs_loose = [s for s in segs_loose if s['duration_sec'] >= EYE_MIN_EPISODE_SEC_FINAL]
segs_loose_sust = [s for s in segs_loose if s['duration_sec'] >= 0.30]
def _median_dur(segs):
    if not segs:
        return 0.0
    d = [s['duration_sec'] for s in segs]
    return float(np.median(d))
summary['eye_contact_segments'] = {
    'strict': segs_strict,
    'loose': segs_loose,
}
valid_total = max(1, int(np.sum(valid_mask)))
frames_per_sec = fps if fps>0 else 25.0
def _frames_in_segs(segs):
    total = 0
    for s in segs:
        total += int(round((s['end_sec'] - s['start_sec']) * frames_per_sec))
    return total
if 'eye_contact' not in summary:
    summary['eye_contact'] = {}
if 'eye_contact' not in summary:
    summary['eye_contact'] = {}
min_episode_sec = 0.30
summary['eye_contact']['min_episode_sec'] = float(min_episode_sec)
summary['eye_contact']['sustained_loose_pct'] = float(100.0 * _frames_in_segs(segs_loose_sust) / valid_total)
summary['eye_contact']['total_contact_time_sec'] = {
    'strict': float(sum(s['duration_sec'] for s in segs_strict)),
    'loose': float(sum(s['duration_sec'] for s in segs_loose)),
}
summary['eye_contact']['median_duration_loose'] = _median_dur(segs_loose)
summary['eye_contact']['median_duration_strict'] = _median_dur(segs_strict)
# Front-facing share по строгим порогам (на валидных кадрах)
front_facing_mask = (np.abs(yaw_s) <= yaw_thr) & (np.abs(pitch_s) <= pitch_thr) & valid_mask
summary['eye_contact']['front_facing_share_strict'] = float(np.mean(front_facing_mask)) if len(front_facing_mask) else 0.0
summary['diagnostics'] = diags

save_json(summary, DIAG_DIR / 'summary.json')
print('Diagnostics saved to:', DIAG_DIR)
print('WARN' if diags else 'OK', 'flags:', diags)

# 9) Quick samples for sanity
print('yaw_samples(deg):', np.round(yaw_s[:100],1).tolist())
print('pitch_samples(deg):', np.round(pitch_s[:100],1).tolist())
print('EAR_samples:', np.round(ear_s[:100],3).tolist())
print('au12_samples:', np.round(au12[:100],3).tolist())
print('au6_samples:', np.round(au6[:100],3).tolist())
print('eye_contact_loose_pct:', round(eye_contact_loose_pct,2))
print('eye_contours_valid_ratio:', round(eye_contours_valid_ratio,3))
print('input_quality:', input_quality)
        """.strip()
    )

    overlays = nbf.v4.new_code_cell(
        """
import cv2
import numpy as np
from video_analyzer.utils import draw_landmarks_norm, put_multiline_text

if DIAG_ENABLED and SAVE_OVERLAYS > 0:
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        print('Cannot open video for overlays')
    else:
        # Выберем равномерно распределенные валидные кадры
        valid_idx = np.where(np.array(ts['valid'], bool))[0]
        pool = valid_idx if len(valid_idx) else np.arange(len(ts['frame_idx']))
        k = min(int(SAVE_OVERLAYS), len(pool))
        if k == 0:
            print('No frames to overlay')
        else:
            take = np.linspace(0, len(pool)-1, k).astype(int)
            selected = [int(pool[i]) for i in take]
            saved = 0
            for i in selected:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(ts['frame_idx'][i]))
                ok, frame = cap.read()
                if not ok:
                    continue
                # Лица и губы
                face_xy = data['face_lm_2d'][i]
                draw_landmarks_norm(frame, np.array(face_xy, float) if face_xy is not None else None, (0,255,0), radius=1)
                # Запястья
                pose_xy = data['pose_lm_2d'][i]
                if pose_xy is not None and len(pose_xy) > 16:
                    h, w = frame.shape[:2]
                    for j in [15, 16]:
                        x = int(np.clip(pose_xy[j][0],0,1)*w)
                        y = int(np.clip(pose_xy[j][1],0,1)*h)
                        cv2.circle(frame, (x,y), 4, (0,255,255), -1)
                # Текст
                lines = [
                    f"frame={ts['frame_idx'][i]} t={ts['t_sec'][i]:.2f}s",
                    f"face_conf={face_pres[i]:.2f} pose_conf={pose_pres[i]:.2f}",
                    f"yaw={ts['yaw_deg'][i]:.1f} pitch={ts['pitch_deg'][i]:.1f} eye_strict={int(ts['eye_contact'][i])} eye_loose={int(ts['eye_contact_loose'][i])}",
                    f"EAR={ts['ear'][i]:.3f} thr={ts['ear_thr'][i]:.3f} blink={int(ts['blink'][i])}",
                ]
                txt = "\\n".join(lines)
                put_multiline_text(frame, txt, (10,20), (255,255,255))
                out_path = DIAG_DIR / f"overlay_{i:05d}.png"
                cv2.imwrite(str(out_path), frame)
                saved += 1
            cap.release()
            print(f'Saved overlays: {saved}')
else:
    print('Overlays disabled')
        """.strip()
    )

    show_indices = nbf.v4.new_code_cell(
        """
# Индексы ключевых регионов (для derived-метрик)
indices_path = OUT_DIR / 'indices.json'
if indices_path.exists():
    indices = json.loads(indices_path.read_text())
    print('Indices keys:', list(indices.keys()))
    for k in ['lips_indices','left_eye_contour_indices','right_eye_contour_indices','left_eyebrow_indices','right_eyebrow_indices','face_oval_indices','left_iris_indices','right_iris_indices','mouth_corner_indices','upper_lip_mid_index','lower_lip_mid_index','nose_tip_index','nose_bridge_index']:
        if k in indices:
            print(k, ':', indices[k])
else:
    print('No indices.json found at', indices_path)
        """.strip()
    )

    summary = nbf.v4.new_code_cell(
        """
# Сводка по детекциям (по всем кадрам)
import numpy as np
face_present = np.array([float(x or 0.0) for x in data['face_presence_conf']])
pose_present = np.array([float(x or 0.0) for x in data['pose_presence_conf']])
lh = np.array([bool(x) for x in data['left_hand_present']])
rh = np.array([bool(x) for x in data['right_hand_present']])
yaw = np.array([float(x) for x in data['raw_head_pose_yaw']])
pitch = np.array([float(x) for x in data['raw_head_pose_pitch']])
roll = np.array([float(x) for x in data['raw_head_pose_roll']])
ear_l = np.array([np.nan if x is None else float(x) for x in data['raw_ear_left']])
ear_r = np.array([np.nan if x is None else float(x) for x in data['raw_ear_right']])
print('Coverage: face=', round(100*(face_present>0).mean(),2), '%', 'pose=', round(100*(pose_present>0).mean(),2), '%', 'left_hand=', round(100*lh.mean(),2), '%', 'right_hand=', round(100*rh.mean(),2), '%')
print('Head pose mean yaw/pitch/roll (deg):', round(float(np.mean(yaw)),2), round(float(np.mean(pitch)),2), round(float(np.mean(roll)),2))
print('EAR mean L/R:', round(float(np.nanmean(ear_l)),3), round(float(np.nanmean(ear_r)),3))
        """.strip()
    )

    nb.cells = [
        md,
        setup,
        params,
        run_extract,
        show_rows,
        diag_params,
        utils,
        diag_compute,
        overlays,
        show_indices,
        summary,
    ]
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.12"}
    return nb


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    nb = make_notebook(root)
    out_video = root / 'notebooks' / 'run_features.ipynb'
    out_design = root.parent / 'Design' / 'run_features.ipynb'
    out_video.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out_video)
    nbf.write(nb, out_design)
    print('WROTE:', out_video)
    print('WROTE:', out_design)
