# ============================================================
# DATA PREPARATION PIPELINE — Super-Resolution (NOS Assignment)
# ============================================================

"""
Prepares training and testing data for Super-Resolution CNN.

Steps:
  1. Load images from train_dataset / test_dataset
  2. Generate low-resolution (LR) images (×2, ×3)
  3. Convert RGB → YCbCr and extract Y channel
  4. Normalize Y channel to [0, 1]
  5. Extract 33×33 patches (training only)
  6. Save .npy files in prepared_data/
"""

import os
import random
import numpy as np
from glob import glob
from PIL import Image
from tqdm import tqdm
from skimage import color


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DATASET_DIR = os.path.join(ROOT_DIR, "train_dataset")
TEST_DATASET_DIR = os.path.join(ROOT_DIR, "test_dataset")
SAVE_DIR = os.path.join(ROOT_DIR, "prepared_data")

PATCH_SIZE = 33
PATCHES_PER_IMAGE = 11
SCALE_FACTORS = [2, 3]
RANDOM_SEED = 42

TRAIN_SETS = ["T91", "BSDS300", "DIV2K"]
TEST_SETS = ["Set5", "Set14"]

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
os.makedirs(SAVE_DIR, exist_ok=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_images_from_folder(folder: str):
    """Recursively load all image paths from a folder."""
    extensions = ("*.jpg", "*.png", "*.jpeg", "*.bmp", "*.JPG", "*.PNG", "*.JPEG", "*.BMP")
    files = []
    for ext in extensions:
        files.extend(glob(os.path.join(folder, "**", ext), recursive=True))
    return sorted(files)


def compute_dataset_stats(image_paths):
    """Compute number of images and their average dimensions."""
    if not image_paths:
        return 0, 0.0, 0.0

    widths, heights = [], []
    for path in tqdm(image_paths, desc="Computing stats", leave=False):
        try:
            with Image.open(path) as img:
                w, h = img.size
                widths.append(w)
                heights.append(h)
        except Exception as e:
            print(f"Error loading {path}: {e}")
    if not widths:
        return 0, 0.0, 0.0
    return len(image_paths), np.mean(widths), np.mean(heights)


def create_low_resolution(img, scale_factor):
    """Create low-resolution image by downsampling and upsampling."""
    w, h = img.size
    img_down = img.resize((w // scale_factor, h // scale_factor), Image.BILINEAR)
    img_lr = img_down.resize((w, h), Image.BILINEAR)
    return img_lr


def rgb_to_ycbcr_normalized(img):
    """Convert RGB → YCbCr, normalize Y channel to [0, 1]."""
    ycbcr = color.rgb2ycbcr(np.array(img)).astype(np.float32)
    ycbcr[:, :, 0] = (ycbcr[:, :, 0] - 16.0) / (235.0 - 16.0)
    return ycbcr


def extract_random_patches(y_hr, y_lr, patch_size, num_patches):
    """Extract aligned random patches from Y-channel images."""
    H, W = y_hr.shape
    patches_hr, patches_lr = [], []

    for _ in range(num_patches):
        x = random.randint(0, W - patch_size)
        y = random.randint(0, H - patch_size)
        patches_hr.append(y_hr[y:y + patch_size, x:x + patch_size])
        patches_lr.append(y_lr[y:y + patch_size, x:x + patch_size])

    return np.stack(patches_hr), np.stack(patches_lr)


# ============================================================
# TRAINING DATA PREPARATION
# ============================================================

def prepare_training_data():
    """Prepare and save training patches for each scale factor."""
    print("\n" + "=" * 60)
    print("PREPARING TRAINING DATA")
    print("=" * 60)

    all_stats = {}
    patches_hr, patches_lr = {2: [], 3: []}, {2: [], 3: []}

    for dataset_name in TRAIN_SETS:
        print(f"\nDataset: {dataset_name}")
        dataset_path = os.path.join(TRAIN_DATASET_DIR, dataset_name)

        if not os.path.exists(dataset_path):
            print(f"Missing folder: {dataset_path}")
            continue

        image_paths = load_images_from_folder(dataset_path)
        if not image_paths:
            print(f"No images found in {dataset_path}")
            continue

        n, w_mean, h_mean = compute_dataset_stats(image_paths)
        all_stats[dataset_name] = {"count": n, "mean_width": w_mean, "mean_height": h_mean}
        print(f"  Images: {n} | Mean size: {w_mean:.1f}×{h_mean:.1f}")

        for scale in SCALE_FACTORS:
            print(f"  Processing ×{scale}...")
            total_patches = 0

            for path in tqdm(image_paths, desc=f"  ×{scale}", leave=False):
                try:
                    img = Image.open(path).convert("RGB")
                    img_lr = create_low_resolution(img, scale)

                    y_hr = rgb_to_ycbcr_normalized(img)[:, :, 0]
                    y_lr = rgb_to_ycbcr_normalized(img_lr)[:, :, 0]

                    if min(y_hr.shape) < PATCH_SIZE:
                        continue

                    ph, pl = extract_random_patches(y_hr, y_lr, PATCH_SIZE, PATCHES_PER_IMAGE)
                    patches_hr[scale].append(ph)
                    patches_lr[scale].append(pl)
                    total_patches += len(ph)

                except Exception as e:
                    print(f"Error processing {os.path.basename(path)}: {e}")

            print(f"  Extracted {total_patches} patches for ×{scale}")

    # Save all combined patches
    print("\nSaving training data...")
    for scale in SCALE_FACTORS:
        if not patches_hr[scale]:
            continue
        hr_combined = np.concatenate(patches_hr[scale], axis=0)
        lr_combined = np.concatenate(patches_lr[scale], axis=0)
        np.save(os.path.join(SAVE_DIR, f"hr_y_x{scale}.npy"), hr_combined)
        np.save(os.path.join(SAVE_DIR, f"lr_y_x{scale}.npy"), lr_combined)
        print(f"  Saved {len(hr_combined)} patches for ×{scale}")

    return all_stats


# ============================================================
# TESTING DATA PREPARATION
# ============================================================

def prepare_testing_data():
    """Prepare test data and save per-image .npy dictionaries."""
    print("\n" + "=" * 60)
    print("PREPARING TESTING DATA")
    print("=" * 60)

    all_stats = {}

    for dataset_name in TEST_SETS:
        print(f"\nDataset: {dataset_name}")
        dataset_path = os.path.join(TEST_DATASET_DIR, dataset_name)

        if not os.path.exists(dataset_path):
            print(f"Missing folder: {dataset_path}")
            continue

        image_paths = load_images_from_folder(dataset_path)
        if not image_paths:
            print(f"No images found in {dataset_path}")
            continue

        n, w_mean, h_mean = compute_dataset_stats(image_paths)
        all_stats[dataset_name] = {"count": n, "mean_width": w_mean, "mean_height": h_mean}
        print(f"  Images: {n} | Mean size: {w_mean:.1f}×{h_mean:.1f}")

        for scale in SCALE_FACTORS:
            print(f"  Processing ×{scale}...")
            save_dir = os.path.join(SAVE_DIR, "test", f"{dataset_name}_x{scale}")
            os.makedirs(save_dir, exist_ok=True)

            for path in tqdm(image_paths, desc=f"  ×{scale}", leave=False):
                try:
                    filename = os.path.splitext(os.path.basename(path))[0]
                    img = Image.open(path).convert("RGB")
                    img_lr = create_low_resolution(img, scale)

                    ycbcr_hr = rgb_to_ycbcr_normalized(img)
                    ycbcr_lr = rgb_to_ycbcr_normalized(img_lr)

                    test_dict = {
                        "y_hr": ycbcr_hr[:, :, 0],
                        "y_lr": ycbcr_lr[:, :, 0],
                        "cb_lr": ycbcr_lr[:, :, 1],
                        "cr_lr": ycbcr_lr[:, :, 2],
                        "filename": filename,
                    }
                    np.save(os.path.join(save_dir, f"{filename}.npy"), test_dict)

                except Exception as e:
                    print(f"Error processing {filename}: {e}")

            print(f"  Saved {len(image_paths)} test files for ×{scale}")

    return all_stats


# ============================================================
# SUMMARY & ENTRY POINT
# ============================================================

def print_summary(train_stats, test_stats):
    """Display and save dataset statistics."""
    print("\n" + "=" * 60)
    print("DATASET STATISTICS SUMMARY")
    print("=" * 60)

    print("\nTRAINING:")
    for name, s in train_stats.items():
        print(f"  {name}: {s['count']} images | {s['mean_width']:.1f}×{s['mean_height']:.1f}px")

    print("\nTESTING:")
    for name, s in test_stats.items():
        print(f"  {name}: {s['count']} images | {s['mean_width']:.1f}×{s['mean_height']:.1f}px")

    np.save(os.path.join(SAVE_DIR, "dataset_stats.npy"), {**train_stats, **test_stats})
    print(f"\nSaved statistics to: {os.path.join(SAVE_DIR, 'dataset_stats.npy')}")


def prepare_dataset():
    """Main entry point for dataset preparation."""
    print("\n" + "=" * 60)
    print("SUPER-RESOLUTION DATA PREPARATION")
    print("=" * 60)
    print(f"Patch size: {PATCH_SIZE}×{PATCH_SIZE}")
    print(f"Patches per image: {PATCHES_PER_IMAGE}")
    print(f"Scale factors: {SCALE_FACTORS}")
    print(f"Random seed: {RANDOM_SEED}")
    print("Y normalization: [16,235] → [0,1]")

    train_stats = prepare_training_data()
    test_stats = prepare_testing_data()
    print_summary(train_stats, test_stats)

    print("\n" + "=" * 60)
    print("DATA PREPARATION COMPLETE")
    print("=" * 60)
    print("Saved files:")
    for scale in SCALE_FACTORS:
        print(f"  hr_y_x{scale}.npy")
        print(f"  lr_y_x{scale}.npy")
    print("  test/{dataset}_x{scale}/*.npy")
    print("=" * 60)


if __name__ == "__main__":
    prepare_dataset()
