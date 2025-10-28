# ============================================================
# TRAINING SCRIPT FOR SUPER-RESOLUTION MODEL (with LR Decay)
# ============================================================

import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from model import SuperResolutionNet, print_model_summary


def train(scale=2, epochs=5000, batch_size=32, lr=1e-5):
    """
    Train the super-resolution model for a given scale factor.

    Parameters
    ----------
    scale : int
        Upscaling factor (2 or 3).
    epochs : int
        Number of training epochs.
    batch_size : int
        Batch size for training.
    lr : float
        Initial learning rate for the Adam optimizer.

    Returns
    -------
    losses : list of float
        Training loss per epoch.
    lrs : list of float
        Learning rate per epoch after scheduler updates.
    """
    DATA_DIR = "prepared_data"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    print("\n" + "=" * 70)
    print(f"TRAINING SUPER-RESOLUTION MODEL (Scale ×{scale})")
    print("=" * 70)
    print(f"Device          : {DEVICE}")
    print(f"Epochs          : {epochs}")
    print(f"Batch size      : {batch_size}")
    print(f"Initial LR      : {lr}")
    print(f"Optimizer       : Adam with LR decay")
    print(f"Loss function   : MSE (Mean Squared Error)")
    print("=" * 70 + "\n")

    # ------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------
    print("Loading training data...")
    lr_data = np.load(os.path.join(DATA_DIR, f"lr_y_x{scale}.npy"))
    hr_data = np.load(os.path.join(DATA_DIR, f"hr_y_x{scale}.npy"))

    print(f"  LR data shape : {lr_data.shape}")
    print(f"  HR data shape : {hr_data.shape}")
    print(f"  Total samples : {len(lr_data)}\n")

    # Convert to PyTorch tensors
    X = torch.tensor(lr_data, dtype=torch.float32).unsqueeze(1)
    Y = torch.tensor(hr_data, dtype=torch.float32).unsqueeze(1)

    dataset = torch.utils.data.TensorDataset(X, Y)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE == "cuda"),
    )

    print(f"  Batches per epoch : {len(loader)}\n")

    # ------------------------------------------------------------
    # Initialize model, loss, optimizer, scheduler
    # ------------------------------------------------------------
    model = SuperResolutionNet().to(DEVICE)
    print_model_summary(model)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,       # Reduce LR by half
        patience=200,     # Wait 200 epochs before reducing
        min_lr=1e-7,      # Minimum learning rate
    )

    losses, lrs = [], []

    print("Starting training...\n")

    # ------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        progress_bar = tqdm(loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for batch_x, batch_y in progress_bar:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)

            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            progress_bar.set_postfix({"loss": f"{loss.item():.6f}"})

        avg_loss = epoch_loss / len(loader)
        losses.append(avg_loss)

        scheduler.step(avg_loss)
        current_lr = optimizer.param_groups[0]["lr"]
        lrs.append(current_lr)

        # Print progress periodically
        if epoch % 100 == 0 or epoch == 1:
            print(
                f"Epoch [{epoch:4d}/{epochs}] - "
                f"Avg Loss: {avg_loss:.6f} - LR: {current_lr:.2e}"
            )

        # Save checkpoints every 1000 epochs
        if epoch % 1000 == 0:
            checkpoint_path = f"model_x{scale}_epoch{epoch}.pth"
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  Checkpoint saved: {checkpoint_path}")

    # ------------------------------------------------------------
    # Save final model
    # ------------------------------------------------------------
    final_path = f"model_x{scale}_final.pth"
    torch.save(model.state_dict(), final_path)
    print("\nTraining complete.")
    print(f"  Final model saved: {final_path}")
    print(f"  Final loss: {losses[-1]:.6f}\n")

    return losses, lrs


def plot_loss_curves(losses_x2, losses_x3, lrs_x2, lrs_x3):
    """
    Plot training loss and learning rate curves for both scale factors.
    """
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Plot losses
    ax1.plot(losses_x2, label="Loss ×2", color="blue", linewidth=1.5)
    ax1.plot(losses_x3, label="Loss ×3", color="green", linewidth=1.5)
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("MSE Loss", fontsize=12)
    ax1.grid(True, alpha=0.3)

    # Plot learning rate on secondary axis
    ax2 = ax1.twinx()
    ax2.plot(lrs_x2, label="LR ×2", color="blue", linestyle="--", alpha=0.5)
    ax2.plot(lrs_x3, label="LR ×3", color="green", linestyle="--", alpha=0.5)
    ax2.set_ylabel("Learning Rate", fontsize=12)
    ax2.set_yscale("log")

    fig.suptitle(
        "Training Loss and Learning Rate Curves - Super-Resolution",
        fontsize=14,
        fontweight="bold",
    )
    fig.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig("loss_lr_curve.png", dpi=150)
    plt.close()
    print("Loss and learning-rate curve saved: loss_lr_curve.png\n")


def main():
    """Main training pipeline for ×2 and ×3 super-resolution models."""
    EPOCHS = 5000
    BATCH_SIZE = 32
    LR = 1e-5

    print("\n" + "=" * 70)
    print("SUPER-RESOLUTION MODEL TRAINING")
    print("=" * 70)
    print("Training for scale factors ×2 and ×3")
    print(f"Total iterations: approximately {EPOCHS * 2}")
    print("=" * 70 + "\n")

    # Train ×2 model
    losses_x2, lrs_x2 = train(scale=2, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR)

    # Train ×3 model
    losses_x3, lrs_x3 = train(scale=3, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR)

    # Plot results
    plot_loss_curves(losses_x2, losses_x3, lrs_x2, lrs_x3)

    print("=" * 70)
    print("ALL TRAINING COMPLETE")
    print("=" * 70)
    print("Generated files:")
    print("  model_x2_final.pth")
    print("  model_x3_final.pth")
    print("  loss_lr_curve.png")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
