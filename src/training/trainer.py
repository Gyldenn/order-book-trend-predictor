"""
Training loop for TrendGRU.

Saves a checkpoint whenever validation loss improves.
Logs metrics per epoch to stdout (no external logging dependency).
"""

import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    learning_rate: float,
    checkpoint_path: Path,
    device: torch.device,
) -> dict:
    """
    Train the model and save the best checkpoint by validation MSE.

    Returns a dict with training history: lists of train_loss and val_loss per epoch.
    """
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        # --- Training ---
        model.train()
        total_train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            # Gradient clipping prevents exploding gradients common in RNNs
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_train_loss += loss.item() * len(xb)

        avg_train = total_train_loss / len(train_loader.dataset)

        # --- Validation ---
        avg_val = evaluate_loss(model, val_loader, criterion, device)

        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)

        improved = ""
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), checkpoint_path)
            improved = "  ← saved"

        logger.info(
            f"Epoch {epoch:3d}/{epochs}  "
            f"train_loss={avg_train:.6f}  val_loss={avg_val:.6f}{improved}"
        )
        print(
            f"Epoch {epoch:3d}/{epochs}  "
            f"train_loss={avg_train:.6f}  val_loss={avg_val:.6f}{improved}"
        )

    return history


def evaluate_loss(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Compute average MSE loss over a DataLoader."""
    model.eval()
    total = 0.0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            total += criterion(pred, yb).item() * len(xb)
    return total / len(loader.dataset)


def compute_direction_accuracy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """
    Fraction of predictions where the sign of the predicted log-return
    matches the sign of the actual log-return.

    This is the primary metric for trend-change prediction: MSE tells us
    how far off we are in magnitude; direction accuracy tells us whether
    the model is useful for directional trading signals.
    """
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            # Both tensors have shape (batch, 1)
            pred_sign = (pred >= 0).float()
            true_sign = (yb >= 0).float()
            correct += (pred_sign == true_sign).sum().item()
            total += yb.numel()
    return correct / total if total > 0 else 0.0
