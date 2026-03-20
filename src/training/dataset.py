"""
Dataset construction for sequence-to-scalar training.

Converts a flat feature matrix (one row per book update) into sliding-window
sequences suitable for the GRU model.

Split strategy
--------------
Train / validation / test are defined by temporal position, not random sampling.
Shuffling would leak future information into earlier splits since sequences
overlap by (seq_len - 1) rows.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple


class SequenceDataset(Dataset):
    """
    Sliding-window dataset over a pre-normalized feature matrix.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
        Normalized feature matrix.
    y : np.ndarray, shape (n_samples,)
        Target values (log-returns).
    seq_len : int
        Number of timesteps per input sequence.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, seq_len: int) -> None:
        assert len(X) == len(y), "X and y must have the same number of rows"
        assert seq_len < len(X), f"seq_len ({seq_len}) must be smaller than dataset length ({len(X)})"

        self.seq_len = seq_len
        # Each sample i uses X[i : i+seq_len] as input and y[i+seq_len-1] as target
        n = len(X) - seq_len
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x_seq = self.X[idx : idx + self.seq_len]          # (seq_len, n_features)
        y_val = self.y[idx + self.seq_len - 1].unsqueeze(0)  # (1,)
        return x_seq, y_val


def temporal_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split a DataFrame into train / val / test by row position (temporal order).

    The split is strict: no row from val or test appears in train.
    """
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train = df.iloc[:train_end].reset_index(drop=True)
    val = df.iloc[train_end:val_end].reset_index(drop=True)
    test = df.iloc[val_end:].reset_index(drop=True)

    return train, val, test


def make_loaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seq_len: int,
    batch_size: int,
    model_features: list[str],
    target_col: str = "log_return",
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build DataLoaders from split DataFrames.

    Shuffling is disabled for all splits to preserve temporal order
    and make evaluation deterministic.
    """
    def _to_arrays(df):
        X = df[model_features].values.astype(np.float32)
        y = df[target_col].values.astype(np.float32)
        return X, y

    X_tr, y_tr = _to_arrays(train_df)
    X_va, y_va = _to_arrays(val_df)
    X_te, y_te = _to_arrays(test_df)

    train_loader = DataLoader(
        SequenceDataset(X_tr, y_tr, seq_len),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(
        SequenceDataset(X_va, y_va, seq_len),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        SequenceDataset(X_te, y_te, seq_len),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, val_loader, test_loader
