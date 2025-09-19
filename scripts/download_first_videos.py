import argparse
import csv
from pathlib import Path
from huggingface_hub import snapshot_download


def read_file_names(csv_path: Path, limit: int | None = None) -> list[str]:
    names: list[str] = []
    with csv_path.open(newline='', encoding='utf-8') as f:
        r = csv.DictReader(f)
        for row in r:
            fn = row.get('file_name')
            if fn:
                names.append(fn)
            if limit is not None and len(names) >= limit:
                break
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default='yeray142/first-impressions-v2')
    ap.add_argument('--root', default='data/first-impressions-v2', help='Local dataset root directory')
    ap.add_argument('-n', '--num', type=int, default=20)
    args = ap.parse_args()

    root = Path(args.root)
    # Collect from splits in order: train, validation, test
    splits = ['train', 'validation', 'test']
    want = args.num
    allow: list[str] = []
    collected = 0
    for split in splits:
        meta = root / split / 'metadata.csv'
        if not meta.exists():
            continue
        take = max(0, min(want - collected, args.num))
        # If still need files, read up to the remaining count
        if take <= 0:
            break
        names = read_file_names(meta, limit=take)
        allow.extend([f"{split}/{name}" for name in names])
        collected += len(names)
        if collected >= want:
            break

    if not allow:
        raise SystemExit('No metadata found to select videos. Ensure metadata CSVs are present.')

    print('REQUESTING_FILES:', *allow, sep='\n - ')

    local_dir = snapshot_download(
        repo_id=args.repo,
        repo_type='dataset',
        local_dir=str(root),
        local_dir_use_symlinks=False,
        allow_patterns=allow,
        tqdm_class=None,
    )
    print('DOWNLOADED_TO:', local_dir)


if __name__ == '__main__':
    main()

