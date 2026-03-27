"""
=======================================================================
AI-Powered Medical Diagnosis System
Dataset Downloader

KKR GenAI Innovations | https://kkrgenaiinnovations.com/
=======================================================================

STEP-BY-STEP GUIDE FOR STUDENTS:
===================================

OPTION A: Chest X-Ray (Pneumonia Detection) — RECOMMENDED FOR BEGINNERS
--------------------------------------------------------------------------
1. Create a free Kaggle account at https://www.kaggle.com
2. Go to: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
3. Click "Download" (about 2 GB)
4. Extract to: data/chest_xray/
   Expected structure:
     data/chest_xray/
       train/
         NORMAL/   (1341 images)
         PNEUMONIA/ (3875 images)
       val/
         NORMAL/   (8 images)
         PNEUMONIA/ (8 images)
       test/
         NORMAL/   (234 images)
         PNEUMONIA/ (390 images)

OPTION B: Brain MRI (Tumor Detection)
---------------------------------------
1. Go to: https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection
2. Download and extract to: data/brain_mri/
   Expected structure:
     data/brain_mri/
       train/
         no/     (no tumor)
         yes/    (tumor present)
       val/
         no/
         yes/
       test/
         no/
         yes/

OPTION C: Auto-download via Kaggle API (Advanced)
---------------------------------------------------
1. Go to Kaggle → Account → Settings → API → Create New Token
2. Download kaggle.json and save to: ~/.kaggle/kaggle.json
3. Run this script: python data/download_datasets.py --dataset chest_xray
=======================================================================
"""

import os
import sys
import json
import shutil
import argparse
import zipfile
from pathlib import Path


DATASETS = {
    "chest_xray": {
        "kaggle_path": "paultimothymooney/chest-xray-pneumonia",
        "local_dir":   "data/chest_xray",
        "classes":     ["NORMAL", "PNEUMONIA"],
        "description": "5,856 chest X-rays: Normal vs Pneumonia",
        "splits":      ["train", "val", "test"],
    },
    "brain_mri": {
        "kaggle_path": "navoneel/brain-mri-images-for-brain-tumor-detection",
        "local_dir":   "data/brain_mri",
        "classes":     ["no", "yes"],
        "description": "253 brain MRI images: Tumor vs No Tumor",
        "splits":      ["train", "val", "test"],
    },
}


def check_kaggle_credentials():
    """Check if Kaggle API credentials exist."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print("\n[ERROR] Kaggle API key not found!")
        print("Please follow these steps:")
        print("  1. Create a Kaggle account at https://www.kaggle.com")
        print("  2. Go to Account → Settings → API → Create New Token")
        print("  3. Download kaggle.json and save it to:", kaggle_json)
        sys.exit(1)

    # Validate JSON format
    with open(kaggle_json) as f:
        creds = json.load(f)
    if "username" not in creds or "key" not in creds:
        print("[ERROR] Invalid kaggle.json format. Re-download from Kaggle.")
        sys.exit(1)

    print(f"[OK] Kaggle credentials found for user: {creds['username']}")
    return creds


def download_dataset(dataset_name: str):
    """Download and extract a dataset using the Kaggle API."""
    if dataset_name not in DATASETS:
        print(f"[ERROR] Unknown dataset '{dataset_name}'. Choose: {list(DATASETS.keys())}")
        sys.exit(1)

    info = DATASETS[dataset_name]

    print(f"\n{'='*55}")
    print(f"  Downloading: {dataset_name}")
    print(f"  Description: {info['description']}")
    print(f"  Destination: {info['local_dir']}")
    print(f"{'='*55}\n")

    check_kaggle_credentials()

    try:
        import kaggle
    except ImportError:
        print("[ERROR] kaggle package not installed. Run: pip install kaggle")
        sys.exit(1)

    # Download
    os.makedirs(info["local_dir"], exist_ok=True)
    kaggle.api.dataset_download_files(
        info["kaggle_path"],
        path=info["local_dir"],
        unzip=True,
    )

    print(f"\n[OK] Dataset downloaded to: {info['local_dir']}")
    verify_dataset(dataset_name)


def verify_dataset(dataset_name: str):
    """Check the dataset structure and print a summary."""
    info = DATASETS[dataset_name]
    base = Path(info["local_dir"])

    print(f"\n{'='*55}")
    print(f"  DATASET VERIFICATION: {dataset_name}")
    print(f"{'='*55}")

    total = 0
    missing = []

    for split in info["splits"]:
        for cls in info["classes"]:
            folder = base / split / cls
            if folder.exists():
                count = len(list(folder.glob("*.[jJpP][pPnN][gG]*")))
                total += count
                print(f"  {split:6s} / {cls:12s}: {count:5d} images")
            else:
                missing.append(str(folder))
                print(f"  {split:6s} / {cls:12s}: ❌ MISSING")

    print(f"{'='*55}")
    print(f"  Total images found: {total}")

    if missing:
        print(f"\n[WARNING] Missing folders:")
        for m in missing:
            print(f"   {m}")
        print("\nPlease manually download and arrange the dataset as described above.")
    else:
        print("\n[SUCCESS] Dataset is ready for training!")


def create_sample_structure(dataset_name: str = "chest_xray"):
    """
    Creates the folder structure with placeholder files so students can
    see what the layout should look like without downloading data.
    """
    info = DATASETS[dataset_name]
    base = Path(info["local_dir"])

    print(f"[INFO] Creating sample folder structure for '{dataset_name}'...")

    for split in info["splits"]:
        for cls in info["classes"]:
            folder = base / split / cls
            folder.mkdir(parents=True, exist_ok=True)
            # Create a placeholder README
            (folder / "README.txt").write_text(
                f"Place {cls} {dataset_name} images here.\n"
                f"Expected location: {folder}\n"
            )

    print(f"[OK] Folder structure created at: {base}")
    print("[INFO] Download images from Kaggle and place them in the appropriate folders.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download medical imaging datasets for AI diagnosis training"
    )
    parser.add_argument(
        "--dataset",
        choices=list(DATASETS.keys()),
        default="chest_xray",
        help="Which dataset to download",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing dataset structure",
    )
    parser.add_argument(
        "--create-structure",
        action="store_true",
        help="Create empty folder structure (no download)",
    )

    args = parser.parse_args()

    if args.verify_only:
        verify_dataset(args.dataset)
    elif args.create_structure:
        create_sample_structure(args.dataset)
    else:
        download_dataset(args.dataset)
