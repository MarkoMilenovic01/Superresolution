# ============================================================
# SUPER-RESOLUTION CNN — PyTorch Implementation
# ============================================================
# Architecture (as per assignment specification):
#   Conv2d(1 → 64, kernel=9x9, padding=4) → ReLU
#   Conv2d(64 → 32, kernel=5x5, padding=2) → ReLU
#   Conv2d(32 → 1, kernel=5x5, padding=2)
#
# Padding ensures that output height and width equal input size.
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class SuperResolutionNet(nn.Module):
    """
    Simple CNN for single-channel (Y-channel) image super-resolution.
    Input and output are normalized to [0, 1].
    """

    def __init__(self):
        super(SuperResolutionNet, self).__init__()

        # First convolution: 1 → 64 channels
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=64, kernel_size=9, padding=4)

        # Second convolution: 64 → 32 channels
        self.conv2 = nn.Conv2d(in_channels=64, out_channels=32, kernel_size=5, padding=2)

        # Output convolution: 32 → 1 channel
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=1, kernel_size=5, padding=2)

    def forward(self, x):
        """
        Forward pass through the three convolutional layers with ReLU activations.
        """
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.conv3(x)
        return torch.clamp(x, 0.0, 1.0)


def print_model_summary(model):
    """
    Print detailed model architecture and parameter statistics.
    """
    print("\n" + "=" * 70)
    print("MODEL ARCHITECTURE")
    print("=" * 70)
    print(model)
    print("=" * 70)

    total_params = 0
    print("\nPARAMETER COUNT PER LAYER")
    print("-" * 70)

    for name, param in model.named_parameters():
        num_params = param.numel()
        total_params += num_params
        print(f"{name:30s} : {num_params:>12,} parameters")

    print("-" * 70)
    print(f"{'TOTAL PARAMETERS':30s} : {total_params:>12,}")
    print("=" * 70 + "\n")

    return total_params


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":
    print("Testing Super-Resolution Model Implementation\n")

    model = SuperResolutionNet()
    print_model_summary(model)

    # Dummy forward pass
    print("Running forward pass test...")
    x = torch.rand((1, 1, 33, 33))  # batch=1, channel=1, patch=33×33
    y = model(x)

    print("Forward pass completed successfully.")
    print(f"Input shape : {tuple(x.shape)}")
    print(f"Output shape: {tuple(y.shape)}")
    print(f"Output range: [{y.min().item():.4f}, {y.max().item():.4f}]")

    # Additional shape verification
    print("\nTesting with multiple input sizes:")
    test_sizes = [(1, 1, 64, 64), (1, 1, 128, 128), (2, 1, 33, 33)]
    for size in test_sizes:
        x_test = torch.rand(size)
        y_test = model(x_test)
        print(f"  Input {size} -> Output {tuple(y_test.shape)}")

    print("\nAll model tests completed successfully.")
