# 🧠 Single-Image Super-Resolution — CNN (PyTorch)

This project implements a **classical single-image super-resolution (SISR) pipeline** using a **convolutional neural network** trained on the **luminance (Y) channel** of images.

The workflow closely follows established super-resolution practice (SRCNN-style):

* operate in **YCbCr color space**
* learn super-resolution only on the **Y channel**
* reconstruct RGB images using predicted Y and interpolated Cb/Cr

The project emphasizes **data preparation, training stability, and rigorous evaluation** using PSNR and SSIM.

---

## 📂 Project Structure

```
.
├── results/                    # Evaluation visualizations & filter maps
│
├── src/
│   ├── data_preparation.py     # LR/HR dataset preparation (patch-based)
│   ├── model.py                # Super-resolution CNN definition
│   ├── train.py                # Training pipeline (×2 and ×3)
│   └── evaluate.py             # Quantitative & qualitative evaluation
│
├── loss_lr_curve.png           # Training loss & learning-rate curves
├── model_x2_final.pth          # Final ×2 super-resolution model
├── model_x3_final.pth          # Final ×3 super-resolution model
├── model_x2_epoch*.pth         # Intermediate ×2 checkpoints
├── model_x3_epoch*.pth         # Intermediate ×3 checkpoints
├── requirements.txt
└── README.md
```

---

## 🧪 Data Preparation Pipeline

Training and testing data are prepared automatically from multiple standard datasets:

**Training datasets**

* T91
* BSDS300
* DIV2K

**Testing datasets**

* Set5
* Set14

### Processing Steps

1. Load RGB images
2. Generate low-resolution images via **downsample → upsample (bilinear)**
3. Convert RGB → **YCbCr**
4. Normalize **Y channel** to `[0,1]`
5. Extract aligned **33×33 LR/HR patch pairs** (training only)
6. Save prepared data as `.npy` files

Patch-based training improves convergence and follows classical SRCNN methodology.

---

## 🧠 Model Architecture

The super-resolution network is a **lightweight CNN** operating on a single channel:

```
Input (Y channel)
   ↓
Conv(1 → 64, 9×9) + ReLU
   ↓
Conv(64 → 32, 5×5) + ReLU
   ↓
Conv(32 → 1, 5×5)
   ↓
Output (SR Y channel)
```

### Key Properties

* Fully convolutional (works on arbitrary image sizes)
* Padding preserves spatial resolution
* Output clamped to `[0,1]`

---

## 🚀 Installation

Install dependencies using:

```bash
pip install -r requirements.txt
```

---

## 🏋️ Training

The model is trained **separately** for scale factors **×2** and **×3**.

### Training Configuration

* Optimizer: **Adam**
* Loss: **Mean Squared Error (MSE)**
* Initial learning rate: `1e-5`
* LR scheduler: **ReduceLROnPlateau**
* Epochs: `5000`
* Batch size: `32`

### Run Training

```bash
cd src
python train.py
```

During training, the following are saved:

* intermediate checkpoints (`model_x*_epoch*.pth`)
* final models (`model_x*_final.pth`)
* training loss & learning-rate curves

---

## 📊 Training Curves

The plot below shows **training loss** and **learning-rate decay** for both scale factors:

![Loss & LR Curves](loss_lr_curve.png)

---

## 🧪 Evaluation

Evaluation is performed on **full-resolution test images** from Set5 and Set14.

Metrics:

* **PSNR** (Peak Signal-to-Noise Ratio)
* **SSIM** (Structural Similarity Index)

### Run Evaluation

```bash
cd src
python evaluate.py
```

For each test image, the pipeline:

1. compares **HR vs LR**
2. compares **HR vs Super-Resolved output**
3. reports absolute improvement (ΔPSNR, ΔSSIM)

---

## 🖼️ Qualitative Results

The `results/` directory contains:

* full image comparisons (Original / LR / SR)
* cropped high-detail regions
* learned **first-layer filter activations**

Example outputs:

```
results/Set5_*_comparison.png
results/Set5_*_crop.png
results/first_layer_filters_x2.png
results/first_layer_filters_x3.png
```

These visualizations help interpret **what the network learns** at early layers.

---

## 🎯 Key Learning Outcomes

* Understanding classical single-image super-resolution pipelines
* Working with YCbCr color space for low-level vision tasks
* Patch-based CNN training strategies
* Interpreting PSNR and SSIM improvements
* Visualizing learned convolutional filters

---

## 🛠️ Technologies Used

* Python
* PyTorch
* NumPy
* PIL
* scikit-image
* Matplotlib

---

## 📌 Notes

* This is a **baseline CNN approach**, not GAN- or transformer-based
* Focus is on **fundamentals and correctness**, not state-of-the-art performance
* Easily extendable to deeper networks or perceptual losses

---

## 📜 License

This project is intended for **academic and educational use**.
