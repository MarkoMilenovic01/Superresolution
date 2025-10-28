# ============================================================
# EVALUATION — SUPER-RESOLUTION MODEL
# ============================================================

import os
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from skimage import color
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from model import SuperResolutionNet


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_PATH_X2 = "model_x2_final.pth"
MODEL_PATH_X3 = "model_x3_final.pth"

TEST_DIRS = ["test_dataset/Set5", "test_dataset/Set14"]
SCALE_FACTORS = [2, 3]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def make_low_res(img, scale):
    """Downscale + upscale image using bilinear interpolation."""
    w, h = img.size
    img_small = img.resize((w // scale, h // scale), Image.BILINEAR)
    return img_small.resize((w, h), Image.BILINEAR)


def rgb_to_ycbcr_normalized(img):
    """Convert RGB → YCbCr and normalize Y channel to [0, 1]."""
    ycbcr = color.rgb2ycbcr(np.array(img)).astype(np.float32)
    ycbcr[:, :, 0] = (ycbcr[:, :, 0] - 16.0) / (235.0 - 16.0)
    return ycbcr


def ycbcr_to_rgb(ycbcr):
    """Convert YCbCr → RGB, denormalizing Y channel."""
    ycbcr_copy = ycbcr.copy()
    ycbcr_copy[:, :, 0] = ycbcr_copy[:, :, 0] * (235.0 - 16.0) + 16.0
    rgb = color.ycbcr2rgb(ycbcr_copy)
    return np.clip(rgb, 0, 1)


def evaluate_image(model, img_hr, img_lr):
    """
    Run model on an image, compute PSNR/SSIM (Y channel), and reconstruct RGB.

    Returns
    -------
    hr_y, lr_y, pred_y : np.ndarray
        Y-channel images (grayscale, [0,1]).
    pred_rgb : np.ndarray
        Reconstructed RGB image ([0,1]).
    psnr_low, ssim_low : float
        Metrics between HR and low-resolution image.
    psnr_pred, ssim_pred : float
        Metrics between HR and predicted SR image.
    """
    hr_ycbcr = rgb_to_ycbcr_normalized(img_hr)
    lr_ycbcr = rgb_to_ycbcr_normalized(img_lr)

    hr_y = hr_ycbcr[:, :, 0]
    lr_y = lr_ycbcr[:, :, 0]

    x = torch.tensor(lr_y, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred_y = model(x).cpu().numpy()[0, 0]

    pred_ycbcr = np.stack([pred_y, lr_ycbcr[:, :, 1], lr_ycbcr[:, :, 2]], axis=-1)
    pred_rgb = ycbcr_to_rgb(pred_ycbcr)

    psnr_low = psnr(hr_y, lr_y, data_range=1.0)
    ssim_low = ssim(hr_y, lr_y, data_range=1.0)
    psnr_pred = psnr(hr_y, pred_y, data_range=1.0)
    ssim_pred = ssim(hr_y, pred_y, data_range=1.0)

    return hr_y, lr_y, pred_y, pred_rgb, psnr_low, ssim_low, psnr_pred, ssim_pred


def find_interesting_region(hr_y, patch_size=100):
    """Find a high-variance patch region for visual comparison."""
    h, w = hr_y.shape
    best_var, best_region = 0, None

    for _ in range(20):
        if h <= patch_size or w <= patch_size:
            break
        y1 = np.random.randint(0, h - patch_size)
        x1 = np.random.randint(0, w - patch_size)
        y2, x2 = y1 + patch_size, x1 + patch_size
        region = hr_y[y1:y2, x1:x2]
        var = np.var(region)
        if var > best_var:
            best_var = var
            best_region = (x1, y1, x2, y2)

    if best_region is None:
        y1 = max(0, h // 2 - patch_size // 2)
        x1 = max(0, w // 2 - patch_size // 2)
        y2 = min(h, y1 + patch_size)
        x2 = min(w, x1 + patch_size)
        best_region = (x1, y1, x2, y2)

    return best_region


# ============================================================
# VISUALIZATION — FIRST LAYER FILTERS
# ============================================================

def visualize_first_layer_filters(model_path, test_image_path, scale, save_path):
    """
    Apply first convolutional layer filters to a test image and visualize outputs.
    """
    print(f"\nVisualizing first-layer activations (Scale ×{scale})")

    model = SuperResolutionNet().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    img = Image.open(test_image_path).convert("RGB")
    img_lr = make_low_res(img, scale)
    lr_ycbcr = rgb_to_ycbcr_normalized(img_lr)
    lr_y = lr_ycbcr[:, :, 0]

    x = torch.tensor(lr_y, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        features = F.relu(model.conv1(x))

    features = features.cpu().numpy()[0]

    fig, axes = plt.subplots(8, 8, figsize=(20, 20))
    fig.suptitle(
        f"First-Layer Activations (64 filters, 9×9 kernels, Scale ×{scale})",
        fontsize=16, fontweight="bold", y=0.995
    )

    for i in range(64):
        ax = axes[i // 8, i % 8]
        ax.imshow(features[i], cmap="gray", vmin=0, vmax=features[i].max())
        ax.set_title(f"Filter {i + 1}", fontsize=8)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(model_path, scale, test_dir):
    """Evaluate model on test dataset and save visualizations."""
    print("\n" + "=" * 70)
    print(f"Evaluating model: {model_path}")
    print(f"Test set: {test_dir} | Scale: ×{scale}")
    print("=" * 70)

    model = SuperResolutionNet().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    psnr_low_list, ssim_low_list = [], []
    psnr_pred_list, ssim_pred_list = [], []

    image_files = [
        os.path.join(test_dir, f)
        for f in sorted(os.listdir(test_dir))
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
    ]

    os.makedirs("results", exist_ok=True)
    dataset_name = os.path.basename(test_dir)

    for idx, path in enumerate(image_files, 1):
        print(f"\nImage {idx}/{len(image_files)}: {os.path.basename(path)}")

        img_hr = Image.open(path).convert("RGB")
        img_lr = make_low_res(img_hr, scale)

        hr_y, lr_y, pred_y, pred_rgb, psnr_low, ssim_low, psnr_pred, ssim_pred = evaluate_image(
            model, img_hr, img_lr
        )

        psnr_low_list.append(psnr_low)
        ssim_low_list.append(ssim_low)
        psnr_pred_list.append(psnr_pred)
        ssim_pred_list.append(ssim_pred)

        print(f"  Original vs LowRes    : PSNR={psnr_low:.2f} dB, SSIM={ssim_low:.4f}")
        print(f"  Original vs Predicted : PSNR={psnr_pred:.2f} dB, SSIM={ssim_pred:.4f}")
        print(f"  Improvement           : ΔPSNR={psnr_pred - psnr_low:+.2f} dB, ΔSSIM={ssim_pred - ssim_low:+.4f}")

        # Comparison figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(img_hr)
        axes[0].set_title("Original", fontsize=13, fontweight="bold")
        axes[1].imshow(img_lr)
        axes[1].set_title(f"Low-Res\nPSNR={psnr_low:.2f} dB, SSIM={ssim_low:.4f}", fontsize=11)
        axes[2].imshow(pred_rgb)
        axes[2].set_title(f"Predicted (SR)\nPSNR={psnr_pred:.2f} dB, SSIM={ssim_pred:.4f}", fontsize=11)
        for ax in axes:
            ax.axis("off")

        plt.tight_layout()
        base = os.path.splitext(os.path.basename(path))[0]
        plt.savefig(f"results/{dataset_name}_{base}_x{scale}_comparison.png", dpi=150, bbox_inches="tight")
        plt.close()

        # Cropped region visualization
        x1, y1, x2, y2 = find_interesting_region(hr_y, patch_size=100)
        hr_crop = np.array(img_hr)[y1:y2, x1:x2]
        lr_crop = np.array(img_lr)[y1:y2, x1:x2]
        pred_crop = (pred_rgb * 255).astype(np.uint8)[y1:y2, x1:x2]

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(hr_crop)
        axes[0].set_title("Original (Crop)", fontsize=13, fontweight="bold")
        axes[1].imshow(lr_crop)
        axes[1].set_title(f"Low-Res (Crop)\nPSNR={psnr_low:.2f} dB", fontsize=11)
        axes[2].imshow(pred_crop)
        axes[2].set_title(f"Predicted (Crop)\nPSNR={psnr_pred:.2f} dB", fontsize=11)
        for ax in axes:
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(f"results/{dataset_name}_{base}_x{scale}_crop.png", dpi=150, bbox_inches="tight")
        plt.close()

    # Summary statistics
    print("\n" + "=" * 70)
    print(f"SUMMARY STATISTICS — {dataset_name} (Scale ×{scale})")
    print("=" * 70)
    print(f"Original vs Low-Res:")
    print(f"  PSNR : {np.mean(psnr_low_list):.2f} ± {np.std(psnr_low_list):.2f} dB")
    print(f"  SSIM : {np.mean(ssim_low_list):.4f} ± {np.std(ssim_low_list):.4f}")
    print(f"Original vs Predicted:")
    print(f"  PSNR : {np.mean(psnr_pred_list):.2f} ± {np.std(psnr_pred_list):.2f} dB")
    print(f"  SSIM : {np.mean(ssim_pred_list):.4f} ± {np.std(ssim_pred_list):.4f}")
    print(f"Improvement:")
    print(f"  ΔPSNR: {np.mean(psnr_pred_list) - np.mean(psnr_low_list):+.2f} dB")
    print(f"  ΔSSIM: {np.mean(ssim_pred_list) - np.mean(ssim_low_list):+.4f}")
    print("=" * 70 + "\n")

    return {
        "psnr_low_mean": np.mean(psnr_low_list),
        "psnr_pred_mean": np.mean(psnr_pred_list),
        "ssim_low_mean": np.mean(ssim_low_list),
        "ssim_pred_mean": np.mean(ssim_pred_list),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    """Main evaluation pipeline."""
    print("\n" + "=" * 70)
    print("SUPER-RESOLUTION MODEL EVALUATION")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Test datasets: {TEST_DIRS}")
    print(f"Scale factors: {SCALE_FACTORS}")
    print("=" * 70)

    all_results = {}

    for test_dir in TEST_DIRS:
        if not os.path.exists(test_dir):
            print(f"Warning: Test directory not found: {test_dir}")
            continue

        dataset_name = os.path.basename(test_dir)
        all_results[dataset_name] = {}

        for scale in SCALE_FACTORS:
            model_path = f"model_x{scale}_final.pth"
            if not os.path.exists(model_path):
                print(f"Warning: Model not found: {model_path}")
                continue
            results = evaluate_model(model_path, scale, test_dir)
            all_results[dataset_name][f"x{scale}"] = results

    # Visualize learned filters
    print("\n" + "=" * 70)
    print("VISUALIZING LEARNED FILTERS")
    print("=" * 70)

    for scale in SCALE_FACTORS:
        model_path = f"model_x{scale}_final.pth"
        test_image = None
        for test_dir in TEST_DIRS:
            if os.path.exists(test_dir):
                images = [
                    f for f in os.listdir(test_dir)
                    if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
                ]
                if images:
                    test_image = os.path.join(test_dir, sorted(images)[0])
                    break

        if test_image and os.path.exists(model_path):
            visualize_first_layer_filters(
                model_path,
                test_image,
                scale,
                save_path=f"results/first_layer_filters_x{scale}.png",
            )

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)
    print("Generated files in 'results/' directory:")
    print("  - Full comparison images (Original / LR / SR)")
    print("  - Cropped detail comparison images")
    print("  - First-layer filter visualizations")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
