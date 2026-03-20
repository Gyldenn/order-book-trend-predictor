"""
Feature extraction pipeline.

Iterates over a raw market-data CSV, reconstructs the order book event by
event, and builds the feature matrix used for training.

Also handles:
- Target variable construction (log-return with configurable lookahead)
- Normalization parameter estimation (fit on train set only)
- Persistence of scaler parameters for use in C++ inference
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from src.orderbook.orderbook import OrderBook, FEATURE_NAMES

logger = logging.getLogger(__name__)


def build_feature_matrix(
    raw_path: Path,
    warmup_events: int = 200,
) -> pd.DataFrame:
    """
    Reconstruct the order book from a raw CSV and extract one feature vector
    per book update (after the warmup period).

    Parameters
    ----------
    raw_path : Path
        Path to a CSV file with columns: side, fecha_nano, position, price, quantity.
        Metadata columns (key, symbol, settlement) are dropped if present.
    warmup_events : int
        Number of initial updates to process without collecting features.
        Necessary because the book is empty at startup and the first features
        would be meaningless zeros.

    Returns
    -------
    pd.DataFrame
        One row per book update with FEATURE_NAMES as columns.
    """
    logger.info(f"Loading {raw_path}")
    df = pd.read_csv(raw_path)
    df.drop(columns=[c for c in ("key", "symbol", "settlement") if c in df.columns], inplace=True)
    logger.info(f"  {len(df):,} raw events")

    book = OrderBook(df)
    rows = []

    # Warmup: advance the book without collecting features
    for _ in range(warmup_events):
        if not book.has_next():
            break
        book.update()

    logger.info(f"  Warmup done ({warmup_events} events). Extracting features...")

    while book.has_next():
        book.update()
        rows.append(book.get_features())

    features_df = pd.DataFrame(np.vstack(rows), columns=FEATURE_NAMES)
    logger.info(f"  Extracted {len(features_df):,} feature vectors")
    return features_df


def add_log_return_target(df: pd.DataFrame, lookahead: int = 40) -> pd.DataFrame:
    """
    Add a `log_return` column: log(mid_price[t+h] / mid_price[t]).

    The last `lookahead` rows cannot have a valid target and are dropped.

    Parameters
    ----------
    df : pd.DataFrame
        Feature matrix including a `mid_price` column.
    lookahead : int
        Number of steps forward to compute the return over.
    """
    mid = df["mid_price"].astype(float).values
    n = len(mid)

    log_returns = np.full(n, np.nan)
    for i in range(n - lookahead):
        if mid[i] > 0:
            log_returns[i] = np.log(mid[i + lookahead] / mid[i])

    df = df.copy()
    df["log_return"] = log_returns
    df.dropna(subset=["log_return"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def compute_scaler_params(df_train: pd.DataFrame) -> dict:
    """
    Fit RobustScaler on the features that require normalization.
    Returns a dict of {feature_name: {center, scale}} suitable for
    JSON serialization and use in C++.

    Only features with large or skewed scales are normalized; binary
    and already-bounded features are left as-is (center=0, scale=1).

    Parameters
    ----------
    df_train : pd.DataFrame
        Training split of the feature matrix (must NOT include val/test rows).
    """
    # Features that benefit from normalization
    to_scale = {
        "time_since_last_trade": None,
        "time_since_last_update": None,
        "volumen_bid": None,
        "volumen_off": None,
        "price_imbalance": None,
        "depth_ratio": None,
    }

    model_features = [f for f in FEATURE_NAMES if f != "mid_price"]
    params = {}

    for feat in model_features:
        if feat in to_scale:
            scaler = RobustScaler()
            scaler.fit(df_train[[feat]].values)
            params[feat] = {
                "center": float(scaler.center_[0]),
                "scale": float(scaler.scale_[0]),
            }
        else:
            params[feat] = {"center": 0.0, "scale": 1.0}

    return params


def apply_normalization(df: pd.DataFrame, scaler_params: dict) -> pd.DataFrame:
    """
    Apply pre-computed normalization parameters to a feature DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Feature matrix with model feature columns.
    scaler_params : dict
        Output of `compute_scaler_params` or loaded from scaler_params.json.
    """
    df = df.copy()
    for feat, p in scaler_params.items():
        if feat in df.columns and p["scale"] != 0:
            df[feat] = (df[feat] - p["center"]) / p["scale"]
    return df


def save_scaler_params(params: dict, path: Path) -> None:
    """Save scaler parameters to JSON, including the feature index in the model input."""
    model_features = [f for f in FEATURE_NAMES if f != "mid_price"]
    output = {}
    for i, feat in enumerate(model_features):
        output[feat] = {
            "index": i,
            "center": params[feat]["center"],
            "scale": params[feat]["scale"],
        }
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    logger.info(f"Scaler params saved to {path}")


def load_scaler_params(path: Path) -> dict:
    """Load scaler parameters from JSON."""
    with open(path) as f:
        raw = json.load(f)
    # Return as {feat: {center, scale}} (drop the index field)
    return {k: {"center": v["center"], "scale": v["scale"]} for k, v in raw.items()}
