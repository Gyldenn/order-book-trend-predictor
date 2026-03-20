"""
Train TrendGRU on the processed dataset.

Reads data from data/processed/{train,val}.csv, trains for the configured
number of epochs, and saves the best checkpoint (by val loss) to models/.

After training it also exports the model as TorchScript for C++ inference.

Usage
-----
    python scripts/train.py
    python scripts/train.py --config configs/model_config.yaml
    python scripts/train.py --device cuda
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch
import numpy as np
import yaml
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.gru import TrendGRU
from src.training.dataset import make_loaders
from src.training.trainer import train, compute_direction_accuracy

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main(config_path: str, device_str: str) -> None:
    import pandas as pd

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # Reproducibility
    seed = cfg["training"]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    logger.info(f"Seed: {seed}")

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Load processed data
    proc_dir = Path("data/processed")
    with open("configs/dataset_config.yaml") as f:
        data_cfg = yaml.safe_load(f)
    model_features = data_cfg["features"]["model_features"]

    logger.info("Loading datasets...")
    train_df = pd.read_csv(proc_dir / "train.csv")
    val_df   = pd.read_csv(proc_dir / "val.csv")
    test_df  = pd.read_csv(proc_dir / "test.csv")

    seq_len    = cfg["training"]["seq_len"]
    batch_size = cfg["training"]["batch_size"]

    train_loader, val_loader, test_loader = make_loaders(
        train_df, val_df, test_df,
        seq_len=seq_len,
        batch_size=batch_size,
        model_features=model_features,
    )
    logger.info(
        f"Loaders — train: {len(train_loader.dataset):,}  "
        f"val: {len(val_loader.dataset):,}  "
        f"test: {len(test_loader.dataset):,}"
    )

    # Build model
    model_cfg = cfg["model"]
    model = TrendGRU(
        input_size=model_cfg["input_size"],
        hidden_size=model_cfg["hidden_size"],
        num_layers=model_cfg["num_layers"],
        dropout=model_cfg["dropout"],
        output_size=model_cfg["output_size"],
    )
    logger.info(f"Model: {model_cfg['type'].upper()}  params={model.count_parameters():,}")

    checkpoint_dir = Path(cfg["training"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / cfg["training"]["best_model_name"]

    # Train
    t0 = time.time()
    history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=cfg["training"]["epochs"],
        learning_rate=cfg["training"]["learning_rate"],
        checkpoint_path=checkpoint_path,
        device=device,
    )
    elapsed = time.time() - t0
    logger.info(f"Training finished in {elapsed:.1f}s")

    # Evaluate on test set
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)

    from src.training.trainer import evaluate_loss
    import torch.nn as nn
    test_loss = evaluate_loss(model, test_loader, nn.MSELoss(), device)
    dir_acc   = compute_direction_accuracy(model, test_loader, device)

    print("\n--- Test results ---")
    print(f"  MSE loss:            {test_loss:.6f}")
    print(f"  Direction accuracy:  {dir_acc*100:.2f}%")
    print(f"  (random baseline ~50%)")

    # Save metrics
    metrics = {
        "test_mse": test_loss,
        "direction_accuracy": dir_acc,
        "epochs": cfg["training"]["epochs"],
        "seed": seed,
        "train_loss_history": history["train_loss"],
        "val_loss_history": history["val_loss"],
    }
    metrics_path = Path("outputs/metrics.json")
    metrics_path.parent.mkdir(exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {metrics_path}")

    # Plot loss curves
    plt.figure(figsize=(8, 4))
    plt.plot(history["train_loss"], label="train")
    plt.plot(history["val_loss"],   label="val")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training and validation loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/loss_curves.png", dpi=120)
    plt.close()
    logger.info("Loss curve saved to outputs/loss_curves.png")

    # Export TorchScript for C++ inference
    model.eval()
    scripted = torch.jit.script(model)
    script_path = checkpoint_dir / "best_model_scripted.pt"
    scripted.save(str(script_path))
    logger.info(f"TorchScript model saved to {script_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/model_config.yaml")
    parser.add_argument("--device", default="cuda", help="'cuda' or 'cpu'")
    args = parser.parse_args()
    main(args.config, args.device)
