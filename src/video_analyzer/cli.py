import argparse
from pathlib import Path

from .frames import extract_frames
from .scene import detect_scenes
from .motion import analyze_motion
from .faces import detect_faces
from .holistic_features import extract_face_features_for_path


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Video Analyzer CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    # frames
    p_frames = sub.add_parser("frames", help="Extract frames from video")
    p_frames.add_argument("--input", required=True, help="Path to video file")
    p_frames.add_argument("--out", required=True, help="Output directory")
    g = p_frames.add_mutually_exclusive_group(required=True)
    g.add_argument("--interval", type=float, help="Seconds between frames")
    g.add_argument("--every", type=int, help="Extract every N frames")
    p_frames.add_argument("--max-frames", type=int, default=None, help="Optional limit")
    p_frames.add_argument("--quality", type=int, default=90, help="JPEG quality (1-100)")

    # scenes
    p_scenes = sub.add_parser("scenes", help="Detect scene changes")
    p_scenes.add_argument("--input", required=True, help="Path to video file")
    p_scenes.add_argument("--out", required=True, help="Output directory")
    p_scenes.add_argument("--threshold", type=float, default=0.35, help="Cut threshold (higher = more cuts)")
    p_scenes.add_argument("--no-thumbs", action="store_true", help="Do not save thumbnails")

    # motion
    p_motion = sub.add_parser("motion", help="Analyze motion activity")
    p_motion.add_argument("--input", required=True, help="Path to video file")
    p_motion.add_argument("--out", required=True, help="Output directory")
    p_motion.add_argument("--activity-threshold", type=int, default=1500, help="Active pixels threshold")

    # faces
    p_faces = sub.add_parser("faces", help="Detect faces on sampled frames")
    p_faces.add_argument("--input", required=True, help="Path to video file")
    p_faces.add_argument("--out", required=True, help="Output directory")
    p_faces.add_argument("--sample-every", type=float, default=1.0, help="Seconds between sampled frames")
    p_faces.add_argument("--blur", action="store_true", help="Blur detected faces")

    return p.parse_args()


def main():
    args = _parse_args()
    cmd = args.cmd

    if cmd == "frames":
        extract_frames(
            video_path=args.input,
            out_dir=args.out,
            interval_sec=args.interval,
            every_n_frames=args.every,
            max_frames=args.max_frames,
            jpeg_quality=args.quality,
        )
    elif cmd == "scenes":
        detect_scenes(
            video_path=args.input,
            out_dir=args.out,
            cut_threshold=args.threshold,
            save_thumbs=not args.no_thumbs,
        )
    elif cmd == "motion":
        analyze_motion(
            video_path=args.input,
            out_dir=args.out,
            activity_threshold=args.activity_threshold,
        )
    elif cmd == "faces":
        detect_faces(
            video_path=args.input,
            out_dir=args.out,
            sample_every_sec=args.sample_every,
            blur=args.blur,
        )
    elif cmd == "holistic":
        # Lazy import of argparse configuration for holistic to keep parser tidy
        pass
    else:
        raise SystemExit(f"Unknown command: {cmd}")


if __name__ == "__main__":
    # Rebuild parser to include holistic subcommand when invoked as script
    import argparse
    p = argparse.ArgumentParser(description="Video Analyzer CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    # frames
    p_frames = sub.add_parser("frames", help="Extract frames from video")
    p_frames.add_argument("--input", required=True, help="Path to video file")
    p_frames.add_argument("--out", required=True, help="Output directory")
    g = p_frames.add_mutually_exclusive_group(required=True)
    g.add_argument("--interval", type=float, help="Seconds between frames")
    g.add_argument("--every", type=int, help="Extract every N frames")
    p_frames.add_argument("--max-frames", type=int, default=None, help="Optional limit")
    p_frames.add_argument("--quality", type=int, default=90, help="JPEG quality (1-100)")

    # scenes
    p_scenes = sub.add_parser("scenes", help="Detect scene changes")
    p_scenes.add_argument("--input", required=True, help="Path to video file")
    p_scenes.add_argument("--out", required=True, help="Output directory")
    p_scenes.add_argument("--threshold", type=float, default=0.35, help="Cut threshold (higher = more cuts)")
    p_scenes.add_argument("--no-thumbs", action="store_true", help="Do not save thumbnails")

    # motion
    p_motion = sub.add_parser("motion", help="Analyze motion activity")
    p_motion.add_argument("--input", required=True, help="Path to video file")
    p_motion.add_argument("--out", required=True, help="Output directory")
    p_motion.add_argument("--activity-threshold", type=int, default=1500, help="Active pixels threshold")

    # faces
    p_faces = sub.add_parser("faces", help="Detect faces on sampled frames")
    p_faces.add_argument("--input", required=True, help="Path to video file")
    p_faces.add_argument("--out", required=True, help="Output directory")
    p_faces.add_argument("--sample-every", type=float, default=1.0, help="Seconds between sampled frames")
    p_faces.add_argument("--blur", action="store_true", help="Blur detected faces")

    # holistic
    p_hol = sub.add_parser("holistic", help="Extract MediaPipe Holistic face features per frame")
    p_hol.add_argument("--input", required=True, help="Path to a video or a directory of videos")
    p_hol.add_argument("--out", required=True, help="Output directory (features root)")

    args = p.parse_args()

    if args.cmd == "frames":
        extract_frames(
            video_path=args.input,
            out_dir=args.out,
            interval_sec=args.interval,
            every_n_frames=args.every,
            max_frames=args.max_frames,
            jpeg_quality=args.quality,
        )
    elif args.cmd == "scenes":
        detect_scenes(
            video_path=args.input,
            out_dir=args.out,
            cut_threshold=args.threshold,
            save_thumbs=not args.no_thumbs,
        )
    elif args.cmd == "motion":
        analyze_motion(
            video_path=args.input,
            out_dir=args.out,
            activity_threshold=args.activity_threshold,
        )
    elif args.cmd == "faces":
        detect_faces(
            video_path=args.input,
            out_dir=args.out,
            sample_every_sec=args.sample_every,
            blur=args.blur,
        )
    elif args.cmd == "holistic":
        input_path = Path(args.input)
        out_root = Path(args.out)
        extract_face_features_for_path(input_path, out_root)
    else:
        raise SystemExit(f"Unknown command: {args.cmd}")
