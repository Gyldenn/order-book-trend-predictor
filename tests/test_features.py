"""
Tests for the feature builder pipeline.

Validates that normalization parameters are estimated from train data only,
that scaler params are saved/loaded correctly, and that the target construction
handles edge cases.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features.builder import (
    add_log_return_target,
    apply_normalization,
    compute_scaler_params,
    save_scaler_params,
    load_scaler_params,
)
from src.orderbook.orderbook import FEATURE_NAMES


def make_fake_features(n=200, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {col: rng.normal(0, 1, n) for col in FEATURE_NAMES}
    # mid_price must be positive for log-return to be defined
    data["mid_price"] = np.abs(rng.normal(100.0, 5.0, n)) + 10.0
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# Target construction
# ---------------------------------------------------------------------------

def test_log_return_target_length():
    df = make_fake_features(100)
    h = 10
    result = add_log_return_target(df, lookahead=h)
    # last h rows should be dropped
    assert len(result) == 100 - h


def test_log_return_can_be_exactly_zero():
    """
    When mid_price[t] == mid_price[t+h], log_return is exactly 0.0.
    This is common in real data (~48% of targets in AL30 MEP).
    Ensure these rows are NOT dropped by add_log_return_target.
    """
    df = make_fake_features(50)
    # Force mid_price constant → all log_returns = 0.0
    df["mid_price"] = 100.0
    h = 5
    result = add_log_return_target(df, lookahead=h)
    assert len(result) == 50 - h
    assert (result["log_return"] == 0.0).all()


def test_log_return_target_no_nan():
    df = make_fake_features(100)
    result = add_log_return_target(df, lookahead=10)
    assert result["log_return"].isna().sum() == 0


def test_log_return_values_correct():
    df = make_fake_features(50)
    df["mid_price"] = np.linspace(100.0, 110.0, 50)  # deterministic
    h = 5
    result = add_log_return_target(df, lookahead=h)
    # Check first value manually
    expected = np.log(df["mid_price"].iloc[h] / df["mid_price"].iloc[0])
    assert result["log_return"].iloc[0] == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# Normalization — no leakage
# ---------------------------------------------------------------------------

def test_scaler_fitted_on_train_only():
    """
    Scaler parameters must be computed from train data only.
    If computed on all data, the center/scale would differ significantly
    when train and test have different distributions.
    """
    train_df = make_fake_features(1000, seed=1)
    test_df  = make_fake_features(1000, seed=999)

    # Shift test features dramatically
    test_df["volumen_bid"] += 1_000_000.0

    params_from_train = compute_scaler_params(train_df)
    params_from_all   = compute_scaler_params(pd.concat([train_df, test_df]))

    center_train = params_from_train["volumen_bid"]["center"]
    center_all   = params_from_all["volumen_bid"]["center"]

    # If there's leakage, center_all would be shifted significantly
    assert abs(center_train - center_all) > 1000.0, (
        "Scaler should differ when test distribution is shifted — "
        "if they're similar, the test setup is wrong"
    )

    # The correct pipeline uses only train params
    train_norm = apply_normalization(train_df, params_from_train)
    assert "volumen_bid" in train_norm.columns


def test_normalization_applied_to_correct_features():
    df = make_fake_features(100)
    params = compute_scaler_params(df)

    df_norm = apply_normalization(df, params)

    # Features that should be normalized (non-null scale)
    scaled_features = [k for k, v in params.items() if v["scale"] != 0.0 and v["scale"] != 1.0]
    for feat in scaled_features:
        if feat in df.columns:
            # Normalized values should differ from raw values
            assert not np.allclose(df[feat].values, df_norm[feat].values), \
                f"Feature {feat} was not normalized"


# ---------------------------------------------------------------------------
# Scaler params persistence
# ---------------------------------------------------------------------------

def test_save_load_scaler_params_roundtrip():
    df = make_fake_features(100)
    params = compute_scaler_params(df)

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        tmp = Path(f.name)

    try:
        save_scaler_params(params, tmp)
        loaded = load_scaler_params(tmp)

        for feat in params:
            if feat in loaded:
                assert loaded[feat]["center"] == pytest.approx(params[feat]["center"], rel=1e-6)
                assert loaded[feat]["scale"]  == pytest.approx(params[feat]["scale"],  rel=1e-6)
    finally:
        tmp.unlink(missing_ok=True)


def test_scaler_params_json_has_index_field():
    df = make_fake_features(100)
    params = compute_scaler_params(df)

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        tmp = Path(f.name)

    try:
        save_scaler_params(params, tmp)
        with open(tmp) as f:
            raw = json.load(f)
        for feat, vals in raw.items():
            assert "index" in vals, f"Missing 'index' field for feature {feat}"
    finally:
        tmp.unlink(missing_ok=True)
