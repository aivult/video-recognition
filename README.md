Video Analyzer (Python)

Overview
- Simple, local-first tools to analyze videos using Python + OpenCV.
- Includes frame extraction, basic scene-change detection, motion activity, and face detection/blur.
- Provides a CLI with subcommands. Results are written as JSON and images to an output directory.

Quick Start
1) Create and activate a virtual environment
   - macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`
   - Windows (PowerShell): `py -3 -m venv .venv; .venv\Scripts\Activate.ps1`
2) Install dependencies: `pip install -r requirements.txt`
3) Run CLI help:
   - macOS/Linux: `PYTHONPATH=src python -m video_analyzer.cli -h`
   - Windows (PowerShell): `$env:PYTHONPATH='src'; python -m video_analyzer.cli -h`

Example Commands
- Extract frames every N seconds:
  `PYTHONPATH=src python -m video_analyzer.cli frames --input path/to/video.mp4 --out out/frames --interval 2.0`

- Detect scene cuts (histogram diff):
  `PYTHONPATH=src python -m video_analyzer.cli scenes --input path/to/video.mp4 --out out/scenes`

- Motion activity (background subtraction):
  `PYTHONPATH=src python -m video_analyzer.cli motion --input path/to/video.mp4 --out out/motion`

- Detect and blur faces on sampled frames:
  `PYTHONPATH=src python -m video_analyzer.cli faces --input path/to/video.mp4 --out out/faces --sample-every 2.0 --blur`

- Extract Holistic face features (per frame):
  `PYTHONPATH=src python -m video_analyzer.cli holistic --input /path/to/video_or_dir --out out/holistic`

Outputs
- For each video: `out/holistic/<video_stem>.parquet` — one row per frame (nested lists allowed):
  - `face_landmarks_2d`: 468x2 normalized points [0..1]
  - `face_landmarks_z`: 468 relative depth values (MediaPipe)
  - `face_visibility`: null (not provided by Face Mesh)
  - `face_presence_conf`: 1.0 if detected else 0.0
  - `iris_left_landmarks_2d` / `iris_right_landmarks_2d`: optional 5 points per eye when refine enabled
- Indices mapping for key regions in `out/holistic/indices.json` (lips, eyes, eyebrows, face oval, irises, mouth corners, lip mids, nose tip/bridge).

Notes
- Requires FFmpeg only if you plan to do audio-related tasks (not included yet).
- Face detection uses OpenCV Haar cascades included with `cv2`.
- This is a minimal baseline. Extend modules in `src/video_analyzer` as needed.

Project Structure
- `src/video_analyzer/cli.py` — CLI entry point with subcommands.
- `src/video_analyzer/frames.py` — Frame extraction utilities.
- `src/video_analyzer/scene.py` — Simple scene-change detection via histogram comparison.
- `src/video_analyzer/motion.py` — Motion activity analysis using MOG2.
- `src/video_analyzer/faces.py` — Face detection/optional blurring.
- `src/video_analyzer/holistic_features.py` — MediaPipe Holistic: per-frame 468-point face mesh + iris.
- `src/video_analyzer/utils.py` — Utilities for IO and video handling.

Holistic/FaceMesh Notes
- Uses FaceMesh + Pose + Hands solutions with `refine_landmarks=True` (irises). Helps avoid Holistic GL issues on headless/macOS.
- Output fields per frame:
  - `face_landmarks_2d` (468x2), `face_landmarks_z` (468), `face_presence_confidence` (1.0/0.0),
    `iris_left_landmarks_2d`/`iris_right_landmarks_2d` (optional 5 points per eye), `face_visibility` is null (not provided by FaceMesh).
- Key region indices saved to `out/holistic/indices.json` using MediaPipe connection sets (lips, eyes, eyebrows, face oval) plus iris and common single indices (mouth corners, lip mids, nose tip/bridge).

Run on First-Impressions subset
- Example: `PYTHONPATH=src python -m video_analyzer.cli holistic --input Personal/Video/data/first-impressions-v2/train --out Personal/Video/out/holistic`

Troubleshooting (macOS headless)
- If you see OpenGL pixel format errors, set `MEDIAPIPE_DISABLE_GPU=1` before running.
- If Matplotlib warns about cache dir, set `MPLCONFIGDIR=.mplcache` in the project root.
