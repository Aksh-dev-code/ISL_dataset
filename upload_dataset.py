"""
Upload the generated ISL pose dataset to Hugging Face.

Expected local structure:
    ISL_Dataset/
      dataset.csv
      poses/
        sample-1.pose
        sample-2.pose

Install:
    pip install -U huggingface_hub

Run:
    python upload_dataset.py

The script prompts for a Hugging Face token securely if you are not
already logged in. Never hard-code your token in this file.
"""

from pathlib import Path

from huggingface_hub import HfApi, login, whoami

REPO_ID = "AkshAIML/ISL-Pose-Dataset"
REPO_TYPE = "dataset"
DATASET_FOLDER = Path("ISL_Dataset")


def main() -> None:
    if not DATASET_FOLDER.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_FOLDER.resolve()}\n"
            "Run isl_video_to_pose.py first to generate the dataset."
        )

    csv_file = DATASET_FOLDER / "dataset.csv"
    poses_folder = DATASET_FOLDER / "poses"

    if not csv_file.is_file():
        raise FileNotFoundError(f"Missing metadata CSV: {csv_file.resolve()}")

    if not poses_folder.is_dir() or not any(poses_folder.glob("*.pose")):
        raise FileNotFoundError(
            f"No .pose files found in {poses_folder.resolve()}. "
            "Generate and validate pose files before uploading."
        )

    # Uses an existing cached login when available; otherwise asks for a token.
    try:
        user = whoami()
        print(f"Logged in to Hugging Face as: {user['name']}")
    except Exception:
        print("Please enter a Hugging Face WRITE token when prompted.")
        login()

    api = HfApi()

    # Confirm the target repository exists; create it if it does not.
    api.create_repo(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        private=True,
        exist_ok=True,
    )

    print(f"Uploading {DATASET_FOLDER.resolve()} to {REPO_ID} ...")
    api.upload_folder(
        folder_path=str(DATASET_FOLDER),
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        commit_message="Upload ISL pose files and dataset metadata",
    )

    print("\nUpload completed.")
    print(f"Dataset: https://huggingface.co/datasets/{REPO_ID}")


if __name__ == "__main__":
    main()
