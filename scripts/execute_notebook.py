from __future__ import annotations

import argparse
from pathlib import Path
import json
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor


def execute_with_video(nb_path: Path, video_path: Path, out_dir: Path, kernel_name: str = 'python3', timeout: int = 3600):
    nb = nbformat.read(nb_path.open('r', encoding='utf-8'), as_version=4)

    # Find params cell and patch VIDEO_PATH/OUT_DIR
    new_params = f"""
# Параметры запуска
VIDEO_PATH = Path(r"{str(video_path)}")
OUT_DIR = Path(r"{str(out_dir)}")
# Сколько кадров детально печатать (по индексу кадра)
FRAME_INDICES = [0, 10, 20]
# Если True — печатаем массивы целиком, иначе только размерности и первые элементы
PRINT_ARRAYS_FULL = False
VIDEO_PATH, OUT_DIR, FRAME_INDICES, PRINT_ARRAYS_FULL
""".strip()
    # Param cell is the second code cell in the notebook template
    for c in nb['cells']:
        if c.get('cell_type') == 'code' and 'VIDEO_PATH' in ''.join(c.get('source', '')) and 'OUT_DIR' in ''.join(c.get('source','')):
            c['source'] = new_params
            break

    ep = ExecutePreprocessor(timeout=timeout, kernel_name=kernel_name)
    ep.preprocess(nb, {'metadata': {'path': str(nb_path.parent)}})

    # Optionally write executed copy (not required)
    exec_path = nb_path.parent / f"executed_{video_path.stem}.ipynb"
    nbformat.write(nb, exec_path.open('w', encoding='utf-8'))
    return exec_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--notebook', required=True)
    ap.add_argument('--video', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    execute_with_video(Path(args.notebook), Path(args.video), Path(args.out))
    print('Executed with video:', args.video)


if __name__ == '__main__':
    main()

