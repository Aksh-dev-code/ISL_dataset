"""
Turn sign language videos into pose files using MMPose RTMW (via rtmlib).

Reads   ISL_Dataset/videos/            (subfolders included)
Writes  ISL_Dataset/poses/ID.pose      pixel keypoints + confidence
        ISL_Dataset/landmarks/ID.npy   (frames, 399) normalized model input
        ISL_Dataset/dataset.csv        id, text, video, pose, landmarks, frames


Install: pip install -U rtmlib pose-format onnxruntime opencv-python numpy
Run:     python video_to_pose.py
         python video_to_pose.py --device cuda      (NVIDIA GPU)
         python video_to_pose.py --overwrite        (redo existing files)

Run it (put the script in E:\ISL_dataset, beside the ISL_Dataset folder):

E:\ISL_dataset
pip install -U rtmlib pose-format onnxruntime opencv-python numpy
python video_to_pose.py
"""
import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np
from pose_format import Pose
from pose_format.numpy import NumPyPoseBody
from pose_format.pose_header import (PoseHeader, PoseHeaderComponent,
                                     PoseHeaderDimensions)
from rtmlib import Wholebody

ROOT = Path(__file__).parent / "ISL_Dataset"
EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv",
              ".webm", ".m4v", ".mpg", ".mpeg", ".3gp"}

# COCO-WholeBody order of the 133 keypoints
PARTS = [("body", 17), ("feet", 6), ("face", 68),
         ("left_hand", 21), ("right_hand", 21)]
BODY_LIMBS = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
              (5, 11), (6, 12), (11, 12)]
# Each finger is a chain of 4 points starting at the wrist (point 0)
HAND_LIMBS = [(0 if i % 4 == 0 else i, i + 1) for i in range(20)]


def make_header(width, height):
    components = []
    for name, count in PARTS:
        limbs = BODY_LIMBS if name == "body" else HAND_LIMBS if "hand" in name else []
        components.append(PoseHeaderComponent(
            name=name, points=[f"{name}_{i}" for i in range(count)],
            limbs=limbs, colors=[(0, 255, 0)], point_format="XYC"))
    return PoseHeader(version=0.2,
                      dimensions=PoseHeaderDimensions(width=width, height=height),
                      components=components)


def extract(video_path, model):
    """Return keypoints (frames, 133, 2), confidence (frames, 133), fps, size."""
    capture = cv2.VideoCapture(str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    points, scores, size = [], [], None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        size = (frame.shape[1], frame.shape[0])
        kpts, conf = model(frame)
        if len(kpts):
            # If several people are visible, keep the largest one (the signer)
            signer = int(np.argmax([np.prod(np.ptp(p[:17], axis=0)) for p in kpts]))
            points.append(kpts[signer])
            scores.append(np.clip(conf[signer], 0, 1))
        else:
            points.append(np.zeros((133, 2)))
            scores.append(np.zeros(133))
    capture.release()
    if not points:
        raise ValueError("could not read any frames")
    return (np.array(points, np.float32), np.array(scores, np.float32),
            float(fps), size)


def normalize(points, conf, threshold=0.3):
    """Centre on the shoulders and scale by shoulder width."""
    visible = (conf[:, 5] > threshold) & (conf[:, 6] > threshold)
    if not visible.any():
        raise ValueError("shoulders not visible, so cannot normalize")
    left, right = points[visible, 5], points[visible, 6]
    centre = np.median((left + right) / 2, axis=0)
    width = np.median(np.linalg.norm(left - right, axis=1))
    xy = (points - centre) / max(float(width), 1.0)
    xy[conf < threshold] = 0
    features = np.concatenate([xy, conf[..., None]], axis=2)
    return features.reshape(len(points), -1).astype(np.float32)


def read_csv(path):
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    fields = ["id", "text", "video", "pose", "landmarks", "frames"]
    for row in rows:
        fields += [k for k in row if k not in fields]
    temp = path.with_suffix(".tmp")
    with open(temp, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser(description="Sign language video to pose.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    video_dir = ROOT / "videos"
    videos = sorted(p for p in video_dir.rglob("*")
                    if p.suffix.lower() in EXTENSIONS)
    if not videos:
        raise SystemExit(f"No videos found in {video_dir}")
    if len({v.stem for v in videos}) != len(videos):
        raise SystemExit("Two videos have the same name. Give each a unique ID first.")

    (ROOT / "poses").mkdir(exist_ok=True)
    (ROOT / "landmarks").mkdir(exist_ok=True)
    labels = {r["id"]: r.get("text", "") for r in read_csv(video_dir / "video_ids.csv")}
    csv_path = ROOT / "dataset.csv"
    rows = {r["id"]: r for r in read_csv(csv_path) if r.get("id")}

    model = None
    failed = []
    for number, video in enumerate(videos, 1):
        vid = video.stem
        pose_path = ROOT / "poses" / f"{vid}.pose"
        npy_path = ROOT / "landmarks" / f"{vid}.npy"
        row = rows.get(vid, {"id": vid})
        row["text"] = labels.get(vid) or row.get("text", "")

        if args.overwrite or not (pose_path.exists() and npy_path.exists()):
            print(f"[{number}/{len(videos)}] {video.name}")
            try:
                if model is None:  # downloads the model on first use
                    model = Wholebody(to_openpose=False, mode="balanced",
                                      backend="onnxruntime", device=args.device)
                points, conf, fps, (width, height) = extract(video, model)
                features = normalize(points, conf)
                body = NumPyPoseBody(fps=fps, data=points[:, None],
                                     confidence=conf[:, None])
                temp = pose_path.with_suffix(".tmp")
                with open(temp, "wb") as f:
                    Pose(make_header(width, height), body).write(f)
                os.replace(temp, pose_path)
                np.save(npy_path, features)
            except Exception as error:
                print(f"  FAILED: {error}")
                failed.append(video.name)
                continue

        row.update(video=video.relative_to(ROOT).as_posix(),
                   pose=pose_path.relative_to(ROOT).as_posix(),
                   landmarks=npy_path.relative_to(ROOT).as_posix(),
                   frames=len(np.load(npy_path, mmap_mode="r")))
        rows[vid] = row
        write_csv(csv_path, list(rows.values()))

    print(f"\nDone. {len(videos) - len(failed)} succeeded, {len(failed)} failed.")


if __name__ == "__main__":
    main()
