"""
Upload ISL videos, landmarks and pose files to a Hugging Face dataset.

Expected local structure (files may also sit in deeper subfolders):
    ISL_Dataset/
      dataset.csv      (optional, uploaded with any choice)
      videos/
      landmarks/
      poses/

Install:  pip install -U huggingface_hub
Run:      python upload_dataset.py

Never hard-code your Hugging Face token in this file.
"""

from pathlib import Path

from huggingface_hub import HfApi, login, whoami

REPO_ID = "AkshAIML/ISL-Pose-Dataset"
REPO_TYPE = "dataset"
DATASET_FOLDER = Path(__file__).parent / "ISL_Dataset"

# menu number: (name, subfolder, allowed extensions; None means every file)
# Change the subfolder names here if yours are different.
DATA_TYPES = {
    "1": ("Videos", "videos", {".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv",
                               ".webm", ".m4v", ".mpg", ".mpeg", ".3gp"}),
    "2": ("Landmarks", "landmarks", None),
    "3": ("Pose files", "poses", {".pose"}),
}


def choose_types():
    print("\nWhat do you want to upload?")
    for key, (name, folder, _) in DATA_TYPES.items():
        print(f"  {key}. {name}  ({folder}/)")
    print("  4. All of these")
    while True:
        answer = input("Enter your choice (e.g. 1, or 1,3): ")
        choices = {c.strip() for c in answer.split(",") if c.strip()}
        if "4" in choices:
            return list(DATA_TYPES)
        if choices and choices <= set(DATA_TYPES):
            return sorted(choices)
        print("Invalid choice. Please enter 1, 2, 3 or 4.")


def find_files(folder, extensions):
    """All matching files, including those in nested subfolders."""
    if not folder.is_dir():
        return []
    return [p for p in folder.rglob("*")
            if p.is_file()
            and not any(part.startswith(".")
                        for part in p.relative_to(folder).parts)
            and (extensions is None or p.suffix.lower() in extensions)]


def main() -> None:
    if not DATASET_FOLDER.is_dir():
        raise SystemExit(f"Dataset folder not found: {DATASET_FOLDER.resolve()}")

    patterns, total = [], 0
    for key in choose_types():
        name, subfolder, extensions = DATA_TYPES[key]
        files = find_files(DATASET_FOLDER / subfolder, extensions)
        if not files:
            print(f"Skipping {name}: no files in {DATASET_FOLDER / subfolder}")
            continue
        print(f"{name}: {len(files)} file(s)")
        total += len(files)
        if extensions is None:
            patterns.append(f"{subfolder}/*")
        else:
            patterns += sorted({f"{subfolder}/*{p.suffix}" for p in files})

    if not patterns:
        raise SystemExit("Nothing to upload.")

    # Metadata CSV files that go along with the data
    for csv_name in ("dataset.csv", "video_ids.csv", "videos/video_ids.csv"):
        is_video_csv = csv_name.startswith("videos/")
        if is_video_csv and not any(p.startswith("videos/") for p in patterns):
            continue
        if (DATASET_FOLDER / csv_name).is_file():
            patterns.append(csv_name)

    if input(f"Upload {total} file(s) to {REPO_ID}? (y/n): ").strip().lower() != "y":
        raise SystemExit("Cancelled.")

    try:
        print(f"Logged in to Hugging Face as: {whoami()['name']}")
    except Exception:
        print("Please enter a Hugging Face WRITE token when prompted.")
        login()

    api = HfApi()
    # Creates a private repository if it does not exist yet
    api.create_repo(repo_id=REPO_ID, repo_type=REPO_TYPE,
                    private=True, exist_ok=True)

    if not api.repo_info(REPO_ID, repo_type=REPO_TYPE).private:
        if input("WARNING: this repository is PUBLIC. Continue? (y/n): ").strip().lower() != "y":
            raise SystemExit("Cancelled.")

    # If the upload is interrupted, run the script again
    api.upload_folder(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        folder_path=str(DATASET_FOLDER),
        allow_patterns=patterns,
        commit_message="Upload ISL dataset files",
    )

    print(f"\nUpload completed: https://huggingface.co/datasets/{REPO_ID}")


if __name__ == "__main__":
    main()
