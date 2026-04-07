"""
model.py
Chest X-Ray Pneumonia Classification — Model Definition
"""

import torch
import torch.nn as nn
from torchvision import models


# ─────────────────────────────────────────────
# 1.  MODEL
# ─────────────────────────────────────────────

class PneumoniaClassifier(nn.Module):
    """
    Binary classifier (NORMAL vs PNEUMONIA) built on a pretrained ResNet-18 backbone.

    Strategy — transfer learning:
      - Load ResNet-18 weights trained on ImageNet.
      - Freeze all convolutional layers so we keep the general visual features.
      - Replace the final fully-connected layer with a new head for 2 classes.
      - Only the new head is trained by default; optionally unfreeze the whole
        network for fine-tuning once the head has warmed up.

    Args:
        num_classes:  Number of output classes (2 for binary classification).
        freeze_backbone: If True, only the classification head is trainable.
                         Set to False to fine-tune the entire network.
        dropout_p:    Dropout probability before the final linear layer.
    """

    def __init__(
        self,
        num_classes: int = 2,
        freeze_backbone: bool = True,
        dropout_p: float = 0.5,
        pretrained: bool = True,
    ):
        super().__init__()

        # ── Load backbone (pretrained or randomly initialised) ────────────
        weights  = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)

        # ── Optionally freeze convolutional layers ────────────────────────
        if freeze_backbone:
            for param in backbone.parameters():
                param.requires_grad = False

        # ── Replace the classification head ──────────────────────────────
        # ResNet-18's fc layer: Linear(512 → 1000). We swap it for our head.
        in_features = backbone.fc.in_features   # 512 for ResNet-18

        backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, num_classes),
        )

        self.model = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def unfreeze_backbone(self) -> None:
        """
        Unfreeze all backbone parameters for full fine-tuning.
        Call this after initial head-only training has converged,
        then continue training with a lower learning rate (e.g. 1e-5).
        """
        for param in self.model.parameters():
            param.requires_grad = True
        print("Backbone unfrozen — all parameters are now trainable.")

    def count_trainable_params(self) -> int:
        """Print and return the number of trainable parameters."""
        n = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Trainable parameters: {n:,}")
        return n


# ─────────────────────────────────────────────
# 2.  FACTORY FUNCTION
# ─────────────────────────────────────────────

def build_model(
    num_classes: int = 2,
    freeze_backbone: bool = True,
    dropout_p: float = 0.5,
    pretrained: bool = True,
    device: str | None = None,
) -> tuple[PneumoniaClassifier, torch.device]:
    """
    Instantiate the model and move it to the best available device.

    Args:
        num_classes:      Number of output classes.
        freeze_backbone:  Whether to freeze the ResNet backbone.
        dropout_p:        Dropout probability in the classifier head.
        device:           Force a specific device ('cpu', 'cuda', 'mps').
                          If None, auto-selects GPU > MPS > CPU.

    Returns:
        (model, device) tuple.
    """
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")   # Apple Silicon
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device)

    model = PneumoniaClassifier(
        num_classes=num_classes,
        freeze_backbone=freeze_backbone,
        dropout_p=dropout_p,
        pretrained=pretrained,
    )
    model = model.to(device)

    print(f"Model on device : {device}")
    model.count_trainable_params()

    return model, device


# ─────────────────────────────────────────────
# 3.  ENTRY POINT  (run directly for a quick check)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    model, device = build_model(freeze_backbone=True)

    # Pass a random batch through to confirm shapes are correct
    dummy_input = torch.randn(4, 3, 224, 224).to(device)  # (batch, C, H, W)
    output = model(dummy_input)

    print(f"Input shape  : {dummy_input.shape}")
    print(f"Output shape : {output.shape}")   # Expected: (4, 2)
    assert output.shape == (4, 2), "Unexpected output shape!"
    print("Forward pass OK.")
