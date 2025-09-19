import argparse
from pathlib import Path
from huggingface_hub import snapshot_download


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_id", help="Hugging Face dataset repo id, e.g. 'yeray142/first-impressions-v2'")
    ap.add_argument("out_dir", help="Target directory to store dataset snapshot")
    ap.add_argument("--patterns", nargs="*", default=None, help="Optional allow_patterns globs to limit download")
    ap.add_argument("--exclude", nargs="*", default=None, help="Optional ignore_patterns globs")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    local_dir = snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=out,
        local_dir_use_symlinks=False,
        allow_patterns=args.patterns,
        ignore_patterns=args.exclude,
        tqdm_class=None,
    )
    print("DOWNLOADED_TO:", local_dir)


if __name__ == "__main__":
    main()

