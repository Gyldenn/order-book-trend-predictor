"""
Tests for the TrendGRU model and training utilities.

These are shape/contract tests — they verify the model runs without errors
on correctly-shaped input and produces output of the expected shape.
They do not test model accuracy (that requires training data).
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.gru import TrendGRU
from src.training.dataset import SequenceDataset, temporal_split
import pandas as pd


# ---------------------------------------------------------------------------
# TrendGRU shape contracts
# ---------------------------------------------------------------------------

def test_forward_output_shape():
    model = TrendGRU(input_size=14, hidden_size=32, num_layers=2)
    x = torch.randn(8, 50, 14)   # (batch=8, seq_len=50, features=14)
    out = model(x)
    assert out.shape == (8, 1)


def test_forward_batch_size_1():
    model = TrendGRU(input_size=14, hidden_size=32, num_layers=2)
    x = torch.randn(1, 50, 14)
    out = model(x)
    assert out.shape == (1, 1)


def test_forward_single_layer_no_dropout():
    # dropout is silently ignored for num_layers=1 in PyTorch
    model = TrendGRU(input_size=14, hidden_size=32, num_layers=1, dropout=0.5)
    x = torch.randn(4, 50, 14)
    out = model(x)
    assert out.shape == (4, 1)


def test_parameter_count_reasonable():
    model = TrendGRU(input_size=14, hidden_size=64, num_layers=2)
    n_params = model.count_parameters()
    # Sanity check: GRU with these settings should have ~50k-100k params
    assert 20_000 < n_params < 500_000, f"Unexpected param count: {n_params}"


def test_torchscript_export():
    """Model must be exportable to TorchScript (required for C++ inference)."""
    model = TrendGRU(input_size=14, hidden_size=32, num_layers=2)
    model.eval()
    scripted = torch.jit.script(model)
    x = torch.randn(1, 50, 14)
    out = scripted(x)
    assert out.shape == (1, 1)


def test_eval_mode_is_deterministic():
    """In eval mode, same input should always give same output."""
    model = TrendGRU(input_size=14, hidden_size=32, num_layers=2, dropout=0.5)
    model.eval()
    x = torch.randn(2, 50, 14)
    out1 = model(x)
    out2 = model(x)
    assert torch.allclose(out1, out2)


# ---------------------------------------------------------------------------
# SequenceDataset
# ---------------------------------------------------------------------------

def test_sequence_dataset_length():
    n, f, seq = 1000, 14, 50
    X = np.random.randn(n, f).astype(np.float32)
    y = np.random.randn(n).astype(np.float32)
    ds = SequenceDataset(X, y, seq_len=seq)
    assert len(ds) == n - seq


def test_sequence_dataset_shapes():
    X = np.random.randn(200, 14).astype(np.float32)
    y = np.random.randn(200).astype(np.float32)
    ds = SequenceDataset(X, y, seq_len=50)
    x_seq, y_val = ds[0]
    assert x_seq.shape == (50, 14)
    assert y_val.shape == (1,)


def test_sequence_dataset_no_future_leakage():
    """
    For sample at index i, target should correspond to position i + seq_len - 1.
    No target from a position earlier than i + seq_len should appear.
    """
    n, seq = 100, 10
    y = np.arange(n, dtype=np.float32)
    X = np.zeros((n, 2), dtype=np.float32)
    ds = SequenceDataset(X, y, seq_len=seq)

    # Sample 0: input = rows 0..9, target = y[9] = 9.0
    _, y0 = ds[0]
    assert y0.item() == pytest.approx(float(seq - 1))

    # Sample 1: input = rows 1..10, target = y[10] = 10.0
    _, y1 = ds[1]
    assert y1.item() == pytest.approx(float(seq))


# ---------------------------------------------------------------------------
# temporal_split
# ---------------------------------------------------------------------------

def test_temporal_split_sizes():
    df = pd.DataFrame({"x": range(1000)})
    train, val, test = temporal_split(df, train_frac=0.7, val_frac=0.15)
    assert len(train) == 700
    assert len(val)   == 150
    assert len(test)  == 150


def test_temporal_split_no_overlap():
    df = pd.DataFrame({"x": range(1000), "idx": range(1000)})
    train, val, test = temporal_split(df, train_frac=0.7, val_frac=0.15)
    train_idx = set(train["idx"])
    val_idx   = set(val["idx"])
    test_idx  = set(test["idx"])
    assert train_idx.isdisjoint(val_idx)
    assert train_idx.isdisjoint(test_idx)
    assert val_idx.isdisjoint(test_idx)


def test_temporal_split_order_preserved():
    """Train comes before val which comes before test."""
    df = pd.DataFrame({"x": range(1000), "idx": range(1000)})
    train, val, test = temporal_split(df, train_frac=0.7, val_frac=0.15)
    assert train["idx"].max() < val["idx"].min()
    assert val["idx"].max()   < test["idx"].min()
