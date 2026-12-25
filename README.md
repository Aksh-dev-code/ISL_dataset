# ISL Pose Dataset Generator

A Python-based pipeline for converting Indian Sign Language (ISL) video clips into structured human pose data and generating CSV metadata for machine learning applications.

The project uses MediaPipe and the `pose-format` library to extract body and hand landmarks from sign language videos. The generated pose files and annotations can be stored in a Hugging Face Dataset repository.

**Hugging Face Dataset:** [AkshAIML/ISL-Pose-Dataset](https://huggingface.co/datasets/AkshAIML/ISL-Pose-Dataset)

---

## 1. Project Objectives

- Convert sign language videos into structured `.pose` files.
- Extract body and hand landmark information.
- Maintain text annotations associated with each video.
- Generate a CSV metadata file for dataset management.
- Upload the generated dataset to Hugging Face.
- Prepare structured data for future ISL recognition and translation models.

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| MediaPipe | Pose and landmark extraction |
| Pose-format | Structured pose representation |
| OpenCV | Video processing and metadata |
| Pandas | Dataset metadata processing |
| Hugging Face Hub | Dataset hosting and versioning |

## 3. Project Structure

```text
ISL_Pose_Project/
│
├── videos/
│   ├── hello.mp4
│   ├── thank_you.mp4
│   └── how_are_you.mp4
│
├── annotations.csv
│
├── isl_video_to_pose.py
├── upload_dataset.py
├── requirements.txt
├── README.md
│
└── ISL_Dataset/
    ├── dataset.csv
    └── poses/
        ├── hello-1.pose
        ├── thank_you-1.pose
        └── how_are_you-1.pose
```

## 4. Installation and Environment Setup

### Prerequisites

- Python 3.10 – 3.12 (mediapipe 0.10.21 does not support Python 3.13 or newer).
- VS Code or another Python IDE.
- Git (optional).
- A Hugging Face account.

### Step 1: Clone the repository

```bash
git clone YOUR_PROJECT_GITHUB_URL
cd ISL_Pose_Project
```

If you already have the project locally, open its directory in VS Code.

### Step 2: Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### Step 3: Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Check the pose extraction command:

```bash
video_to_pose --help
```

## 5. Input Dataset Preparation

Place your sign language video clips inside the `videos/` directory.

Create an `annotations.csv` file in the project root.

### CSV Format

```csv
video_file,text
videos/hello.mp4,Hello
videos/thank_you.mp4,Thank you
videos/how_are_you.mp4,How are you
```

### Input Columns

| Column | Description |
|---|---|
| video_file | Relative or absolute path to the video |
| text | English translation or corresponding annotation |

Each row represents one annotated video clip.

**Important:** The current pipeline expects one annotated clip per row. Long recordings containing multiple sentences should be segmented into individual clips before processing.

## 6. Video-to-Pose Conversion

Execute the following command:

```bash
python isl_video_to_pose.py
```

Alternatively:

```bash
python isl_video_to_pose.py --annotations annotations.csv --output ISL_Dataset
```

To regenerate existing pose files:

```bash
python isl_video_to_pose.py --overwrite
```

### Processing Workflow

1. Read the input annotation CSV.
2. Locate the corresponding video.
3. Read video properties using OpenCV.
4. Pass the video to the MediaPipe pose extraction pipeline.
5. Generate a binary `.pose` file.
6. Associate the pose file with its annotation.
7. Generate the output metadata CSV.

## 7. Generated CSV Metadata

The program generates:

```text
ISL_Dataset/dataset.csv
```

### Metadata Columns

| Column | Description |
|---|---|
| uid | Unique annotation/sample identifier |
| video_id | Video identifier |
| text | Corresponding text annotation |
| video_file | Original video path |
| pose_file | Generated pose file path |
| fps | Original video frame rate |
| duration | Video duration in seconds |
| split | Dataset split label |

Example:

```csv
uid,video_id,text,video_file,pose_file,fps,duration,split
hello-1,hello,Hello,videos/hello.mp4,poses/hello-1.pose,30.0,2.5,unspecified
```

The values above are illustrative.

## 8. Upload Dataset to Hugging Face

The generated dataset can be uploaded to:

**Repository ID:** `AkshAIML/ISL-Pose-Dataset`

### Step 1: Install Hugging Face Hub

```bash
pip install -U huggingface_hub
```

### Step 2: Create an access token

1. Open https://huggingface.co/settings/tokens
2. Create a new token.
3. Select Write permissions.
4. Copy the token securely.

Never commit your access token to GitHub.

### Step 3: Run the upload script

```bash
python upload_dataset.py
```

The script:

1. Checks whether the generated dataset directory exists.
2. Checks for `dataset.csv` and `.pose` files.
3. Authenticates with Hugging Face.
4. Creates the repository if necessary.
5. Uploads the complete dataset folder.

### Step 4: Verify the upload

Visit:

https://huggingface.co/datasets/AkshAIML/ISL-Pose-Dataset

Verify that the repository contains the metadata CSV and pose files.

## 9. Important Dataset Considerations

- Ensure that every video has the correct text annotation.
- Use consistent video naming conventions.
- Avoid duplicate sample IDs.
- Check pose extraction quality before processing the complete dataset.
- Keep the original videos and generated pose files properly associated.
- Split data by video or signer where appropriate to avoid data leakage.
- Obtain appropriate consent and distribution rights before publishing videos or identifiable pose data.

## 10. Current Pipeline Limitations

This is an initial dataset-generation pipeline.

The current implementation does not guarantee exact compatibility with the original iSign dataset preprocessing.

Future improvements may include:

- Sentence-level automatic video segmentation.
- Fixed-length temporal resampling.
- Landmark normalization.
- Pose visualisation and quality checks.
- Signer-independent train, validation and test splits.
- Better annotation validation.
- Batch processing and extraction error reports.
- Direct dataset loading for PyTorch and TensorFlow.

## 11. Future Applications

The generated dataset can support research and development in:

- Indian Sign Language recognition.
- Sign-to-text translation.
- Sign language sequence modelling.
- LSTM and Transformer architectures.
- Bidirectional sign language translation systems.
- Avatar-based sign language generation.

## 12. Contributors

Contributions are welcome.

Developers can contribute by improving pose extraction, annotation quality, preprocessing, dataset validation and model integration.

---

**Project:** ISL Pose Dataset Generator

**Dataset Repository:** [AkshAIML/ISL-Pose-Dataset](https://huggingface.co/datasets/AkshAIML/ISL-Pose-Dataset)

**Status:** Initial Development

**Goal:** Building a structured pose dataset for Indian Sign Language research and machine learning applications.