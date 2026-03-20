"""
Build the feature dataset from raw market data CSVs.

Steps
-----
1. For each configured CSV file: reconstruct the order book event by event
   and extract one feature vector per update (after warmup).
2. Compute the log-return target with the configured lookahead.
3. Split into train / val / test (temporal, no shuffle).
4. Fit normalization parameters on the train set only.
5. Apply normalization to all splits.
6. Save processed splits to data/processed/.
7. Save scaler parameters to configs/scaler_params.json.

Usage
-----
    python scripts/build_dataset.py
    python scripts/build_dataset.py --config configs/dataset_config.yaml
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

# Allow running from the project root without installing as a package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features.builder import (
    build_feature_matrix,
    add_log_return_target,
    compute_scaler_params,
    apply_normalization,
    save_scaler_params,
)
from src.training.dataset import temporal_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main(config_path: str = "configs/dataset_config.yaml") -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    raw_dir = Path(cfg["data"]["raw_dir"])
    proc_dir = Path(cfg["data"]["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)

    warmup = cfg["data"]["warmup_events"]
    lookahead = cfg["target"]["lookahead"]
    train_frac = cfg["split"]["train"]
    val_frac = cfg["split"]["val"]
    model_features = cfg["features"]["model_features"]

    # --- 1. Build feature matrix ---
    all_dfs = []
    for fname in cfg["data"]["files"]:
        fpath = raw_dir / fname
        if not fpath.exists():
            logger.error(f"File not found: {fpath}")
            sys.exit(1)
        t0 = time.time()
        df = build_feature_matrix(fpath, warmup_events=warmup)
        logger.info(f"  Done in {time.time()-t0:.1f}s")
        all_dfs.append(df)

    features_df = pd.concat(all_dfs, ignore_index=True)
    logger.info(f"Total feature vectors: {len(features_df):,}")

    # --- 2. Add log-return target ---
    features_df = add_log_return_target(features_df, lookahead=lookahead)
    logger.info(f"After dropping NaN targets: {len(features_df):,}")

    # --- 3. Temporal split ---
    train_df, val_df, test_df = temporal_split(features_df, train_frac, val_frac)
    logger.info(
        f"Split sizes — train: {len(train_df):,}  "
        f"val: {len(val_df):,}  test: {len(test_df):,}"
    )

    # --- 4. Fit scaler on train only ---
    scaler_params = compute_scaler_params(train_df)

    # --- 5. Apply normalization ---
    train_norm = apply_normalization(train_df, scaler_params)
    val_norm   = apply_normalization(val_df,   scaler_params)
    test_norm  = apply_normalization(test_df,  scaler_params)

    # --- 6. Save splits ---
    train_norm.to_csv(proc_dir / "train.csv", index=False)
    val_norm.to_csv(proc_dir / "val.csv",     index=False)
    test_norm.to_csv(proc_dir / "test.csv",   index=False)
    logger.info(f"Processed splits saved to {proc_dir}/")

    # --- 7. Save scaler params ---
    scaler_out = Path("configs/scaler_params.json")
    save_scaler_params(scaler_params, scaler_out)

    # --- Summary ---
    print("\n--- Dataset summary ---")
    print(f"  Total samples:  {len(features_df):,}")
    print(f"  Train:          {len(train_df):,}")
    print(f"  Val:            {len(val_df):,}")
    print(f"  Test:           {len(test_df):,}")
    print(f"  Features:       {len(model_features)}")
    print(f"  Target:         log_return (h={lookahead})")
    print(f"  Scaler params:  {scaler_out}")
    print(f"  Output dir:     {proc_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/dataset_config.yaml",
        help="Path to dataset config YAML",
    )
    args = parser.parse_args()
    main(args.config)
