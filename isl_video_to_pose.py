"""
iSign-style sign-language dataset from already-trimmed video clips.

Input CSV (annotations.csv):
    video_file,text
    videos/clip_001.mp4,Hello how are you?
    videos/clip_002.mp4,Thank you

Each row should represent ONE annotated clip. If a long recording contains
multiple sentences, trim it into sentence-level clips before running this
script, or add a timestamp-based segmentation stage.

Output:
    output/
      poses/<uid>.pose
      dataset.csv

Pose extraction is delegated to the official pose-format CLI:
    video_to_pose --format mediapipe -i INPUT -o OUTPUT

    terminal --> pip install -U "pose-format[mediapipe]" opencv-python pandas
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
from pose_format import Pose


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

# Higher-accuracy MediaPipe Holistic model (default is model_complexity=1).
HOLISTIC_CONFIG = "model_complexity=2"

# POSE_WORLD_LANDMARKS stores the same body in metres centred on the hips, so
# viewers draw it as a second, distorted skeleton in the top-left corner.
DROP_COMPONENTS = ["POSE_WORLD_LANDMARKS"]

# Legs are cut off by the frame, so MediaPipe only guesses these points.
HIDDEN_BODY_POINTS = [
    f"{side}_{name}"
    for side in ("LEFT", "RIGHT")
    for name in ("KNEE", "ANKLE", "HEEL", "FOOT_INDEX")
]


def get_video_metadata(video_path: Path) -> tuple[float, float]:
    """Return (fps, duration_seconds)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    cap.release()

    duration = frame_count / fps if fps > 0 else 0.0
    return fps, duration


def extract_pose(video_path: Path, pose_path: Path) -> None:
    """Run pose-format's MediaPipe video-to-pose command."""
    command = [
        "video_to_pose",
        "--format", "mediapipe",
        "--additional-config", HOLISTIC_CONFIG,
        "-i", str(video_path),
        "-o", str(pose_path),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        details = (result.stderr or result.stdout).strip()
        raise RuntimeError(details or f"video_to_pose exited with {result.returncode}")

    if not pose_path.exists() or pose_path.stat().st_size == 0:
        raise RuntimeError("Pose extraction finished but no .pose file was created.")


def clean_pose(pose_path: Path) -> None:
    """Keep a single in-frame skeleton: drop world landmarks and hide legs."""
    pose = Pose.read(pose_path.read_bytes())

    names = {component.name for component in pose.header.components}
    to_drop = [name for name in DROP_COMPONENTS if name in names]
    if to_drop:
        pose = pose.remove_components(to_drop)

    indices = [
        pose.header._get_point_index("POSE_LANDMARKS", point)
        for point in HIDDEN_BODY_POINTS
    ]
    pose.body.data[:, :, indices, :] = 0
    pose.body.confidence[:, :, indices] = 0

    with pose_path.open("wb") as f:
        pose.write(f)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert annotated sign-language clips into .pose files and a CSV."
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("annotations.csv"),
        help="CSV containing video_file and text columns.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ISL_Dataset"),
        help="Output dataset directory.",
    )
    parser.add_argument(
        "--split",
        choices=["train", "dev", "test", "unspecified"],
        default="unspecified",
        help="Dataset split label to write into the metadata CSV.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract pose files even if they already exist.",
    )
    args = parser.parse_args()

    if not args.annotations.is_file():
        print(f"ERROR: annotations CSV not found: {args.annotations}", file=sys.stderr)
        return 1

    if shutil.which("video_to_pose") is None:
        print(
            "ERROR: 'video_to_pose' command not found.\n"
            "Install the dependencies and ensure the Python Scripts directory is on PATH:\n"
            "  pip install -U pose-format[mediapipe] opencv-python",
            file=sys.stderr,
        )
        return 1

    poses_dir = args.output / "poses"
    poses_dir.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    with args.annotations.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"video_file", "text"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            print(
                "ERROR: annotations CSV must contain these columns: video_file,text",
                file=sys.stderr,
            )
            return 1
        annotations = list(reader)

    if not annotations:
        print("ERROR: annotations CSV has no data rows.", file=sys.stderr)
        return 1

    # Generate stable UIDs. Repeated video IDs receive sequence numbers.
    sequence_by_video: dict[str, int] = {}
    output_rows: list[dict[str, str]] = []

    for row_number, annotation in enumerate(annotations, start=2):
        raw_video = (annotation.get("video_file") or "").strip()
        text = (annotation.get("text") or "").strip()

        if not raw_video or not text:
            print(f"[SKIP] CSV row {row_number}: video_file or text is empty.")
            continue

        video_path = Path(raw_video)
        if not video_path.is_absolute():
            video_path = (args.annotations.parent / video_path).resolve()

        if not video_path.is_file():
            print(f"[SKIP] Video not found on row {row_number}: {video_path}")
            continue
        if video_path.suffix.lower() not in VIDEO_EXTENSIONS:
            print(f"[SKIP] Unsupported video extension: {video_path}")
            continue

        # Use an optional video_id column if supplied; otherwise use the filename stem.
        video_id = (annotation.get("video_id") or video_path.stem).strip()
        sequence_by_video[video_id] = sequence_by_video.get(video_id, 0) + 1
        sequence = sequence_by_video[video_id]

        # An optional uid column can preserve IDs from an existing annotation file.
        uid = (annotation.get("uid") or "").strip() or f"{video_id}-{sequence}"

        pose_path = poses_dir / f"{uid}.pose"

        try:
            fps, duration = get_video_metadata(video_path)

            if args.overwrite or not pose_path.exists():
                print(f"[POSE] {video_path.name} -> {pose_path.name}")
                extract_pose(video_path, pose_path)
            else:
                print(f"[SKIP] Pose already exists: {pose_path.name}")
            clean_pose(pose_path)

            output_rows.append({
                "uid": uid,
                "video_id": video_id,
                "text": text,
                "video_file": str(video_path),
                "pose_file": f"poses/{pose_path.name}",
                "fps": f"{fps:.3f}",
                "duration": f"{duration:.3f}",
                "split": args.split,
            })

        except Exception as exc:
            print(f"[ERROR] {video_path.name}: {exc}", file=sys.stderr)

    csv_path = args.output / "dataset.csv"
    columns = [
        "uid", "video_id", "text", "video_file",
        "pose_file", "fps", "duration", "split",
    ]

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(output_rows)

    print("\nDataset generation finished.")
    print(f"Successful samples: {len(output_rows)} / {len(annotations)}")
    print(f"Metadata CSV: {csv_path.resolve()}")
    print(f"Pose directory: {poses_dir.resolve()}")

    return 0 if output_rows else 2


if __name__ == "__main__":
    raise SystemExit(main())
