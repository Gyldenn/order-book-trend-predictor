"""
Evaluate a trained model on the test set and generate diagnostic plots.

Metrics reported
----------------
- MSE on log-returns
- Direction accuracy: fraction of predictions with correct sign
- Confusion matrix for up/down/flat (flat = |log_return| < threshold)

Usage
-----
    python scripts/evaluate.py
    python scripts/evaluate.py --model models/best_model.pt --device cpu
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.gru import TrendGRU
from src.training.dataset import make_loaders, SequenceDataset
from src.training.trainer import evaluate_loss, compute_direction_accuracy
from torch.utils.data import DataLoader


def main(model_path: str, device_str: str, flat_threshold: float) -> None:
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    with open("configs/model_config.yaml") as f:
        model_cfg = yaml.safe_load(f)
    with open("configs/dataset_config.yaml") as f:
        data_cfg = yaml.safe_load(f)

    model_features = data_cfg["features"]["model_features"]
    seq_len = model_cfg["training"]["seq_len"]
    batch_size = model_cfg["training"]["batch_size"]

    # Load model
    m = model_cfg["model"]
    model = TrendGRU(
        input_size=m["input_size"],
        hidden_size=m["hidden_size"],
        num_layers=m["num_layers"],
        dropout=m["dropout"],
        output_size=m["output_size"],
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # Load test set
    test_df = pd.read_csv("data/processed/test.csv")
    X = test_df[model_features].values.astype(np.float32)
    y = test_df["log_return"].values.astype(np.float32)

    test_loader = DataLoader(
        SequenceDataset(X, y, seq_len),
        batch_size=batch_size,
        shuffle=False,
    )

    # Collect predictions
    all_preds, all_targets = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            pred = model(xb).squeeze().cpu().numpy()
            all_preds.append(pred)
            all_targets.append(yb.squeeze().numpy())

    preds   = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)

    # --- Metrics ---
    mse = float(np.mean((preds - targets) ** 2))
    # Direction accuracy: fraction of predictions where sign matches target.
    # Uses >= 0 (not np.sign) because ~48% of log-returns are exactly 0.0
    # (mid price unchanged over the lookahead window). np.sign(0) = 0 which
    # never equals np.sign(nonzero_prediction), artificially deflating accuracy.
    dir_acc = float(np.mean((preds >= 0) == (targets >= 0)))

    # 3-class accuracy: up / flat / down
    # Note: with flat_threshold=1e-5 and ~48% of targets at exactly 0.0,
    # most "flat" targets will fall in the flat bucket, so this metric is
    # dominated by how well the model identifies the flat class.
    def label_3(x, thr):
        return np.where(x > thr, 2, np.where(x < -thr, 0, 1))

    t_labels = label_3(targets, flat_threshold)
    p_labels = label_3(preds,   flat_threshold)
    acc_3 = float(np.mean(t_labels == p_labels))
    pct_flat_true = float(np.mean(t_labels == 1)) * 100

    print("\n--- Evaluation results ---")
    print(f"  Test MSE:              {mse:.8f}")
    print(f"  Direction accuracy:    {dir_acc*100:.2f}%  (binary: non-negative vs negative)")
    print(f"  3-class accuracy:      {acc_3*100:.2f}%  (up/flat/down, threshold={flat_threshold})")
    print(f"  Flat targets:          {pct_flat_true:.1f}%  (log_return == 0: mid price unchanged)")
    print(f"  Samples evaluated:     {len(preds):,}")

    # --- Plots ---
    Path("outputs").mkdir(exist_ok=True)

    # Predicted vs actual scatter (subsample to avoid overplotting)
    n_plot = min(5000, len(preds))
    idx = np.random.choice(len(preds), n_plot, replace=False)
    plt.figure(figsize=(6, 6))
    plt.scatter(targets[idx], preds[idx], alpha=0.2, s=4)
    lims = [min(targets.min(), preds.min()), max(targets.max(), preds.max())]
    plt.plot(lims, lims, "r--", linewidth=1, label="perfect")
    plt.xlabel("Actual log-return")
    plt.ylabel("Predicted log-return")
    plt.title("Predicted vs actual")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/pred_vs_actual.png", dpi=120)
    plt.close()

    # Cumulative sign accuracy over time
    sign_correct = (np.sign(preds) == np.sign(targets)).astype(float)
    cum_acc = np.cumsum(sign_correct) / (np.arange(len(sign_correct)) + 1)
    plt.figure(figsize=(10, 3))
    plt.plot(cum_acc, linewidth=0.8)
    plt.axhline(0.5, color="r", linestyle="--", linewidth=1, label="random baseline")
    plt.xlabel("Test sample index")
    plt.ylabel("Cumulative direction accuracy")
    plt.title("Cumulative direction accuracy over test set")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/cumulative_accuracy.png", dpi=120)
    plt.close()

    print(f"\n  Plots saved to outputs/")

    # Save evaluation metrics
    with open("outputs/eval_metrics.json", "w") as f:
        json.dump({
            "test_mse": mse,
            "direction_accuracy": dir_acc,
            "three_class_accuracy": acc_3,
            "flat_threshold": flat_threshold,
            "pct_flat_targets": pct_flat_true,
            "n_samples": len(preds),
        }, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  default="models/best_model.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--flat-threshold", type=float, default=1e-5,
        help="Log-return threshold below which a move is considered flat"
    )
    args = parser.parse_args()
    main(args.model, args.device, args.flat_threshold)
