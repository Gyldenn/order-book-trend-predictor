"""
Online inference with a rolling feature buffer.

The predictor maintains a circular buffer of the last `seq_len` normalized
feature vectors. Every time a new market event arrives, it:
  1. Updates the order book
  2. Extracts features
  3. Normalizes
  4. Pushes into the buffer
  5. Runs the GRU forward pass if the buffer is full

This mirrors exactly what the C++ inference engine does, which makes
Python the reference implementation for validating the C++ output.
"""

from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from src.features.builder import load_scaler_params, apply_normalization
from src.models.gru import TrendGRU
from src.orderbook.orderbook import OrderBook, FEATURE_NAMES

# Feature names used as model input (mid_price excluded)
MODEL_FEATURE_NAMES = [f for f in FEATURE_NAMES if f != "mid_price"]


class OnlinePredictor:
    """
    Wraps a trained TrendGRU for event-by-event inference.

    Parameters
    ----------
    model_path : Path
        Path to a TorchScript (.pt) file exported with torch.jit.script().
    scaler_params_path : Path
        Path to the scaler_params.json produced by build_dataset.py.
    seq_len : int
        Sequence length the model was trained on.
    device : str
        'cpu' or 'cuda'.
    """

    def __init__(
        self,
        model_path: Path,
        scaler_params_path: Path,
        seq_len: int = 50,
        device: str = "cpu",
    ) -> None:
        self._device = torch.device(device)
        self._seq_len = seq_len
        self._scaler_params = load_scaler_params(scaler_params_path)
        self._buffer: deque = deque(maxlen=seq_len)

        self._model = torch.jit.load(str(model_path), map_location=self._device)
        self._model.eval()

    def push_event(self, feature_vector: np.ndarray) -> Optional[float]:
        """
        Accept a 15-element raw feature vector (output of OrderBook.get_features()),
        normalize it, and return a prediction if the buffer is full.

        Parameters
        ----------
        feature_vector : np.ndarray, shape (15,)
            Raw features including mid_price at index 2.

        Returns
        -------
        float or None
            Predicted log-return, or None if the buffer is not yet full.
        """
        # Build a one-row DataFrame to apply normalization consistently
        row = pd.DataFrame([feature_vector], columns=FEATURE_NAMES)
        row_norm = apply_normalization(row, self._scaler_params)

        # Drop mid_price (not used by model)
        vec = row_norm[MODEL_FEATURE_NAMES].values[0].astype(np.float32)
        self._buffer.append(vec)

        if len(self._buffer) < self._seq_len:
            return None

        seq = np.array(self._buffer, dtype=np.float32)  # (seq_len, n_features)
        x = torch.from_numpy(seq).unsqueeze(0).to(self._device)  # (1, seq_len, n_features)

        with torch.no_grad():
            pred = self._model(x)

        return float(pred.squeeze())

    @property
    def buffer_fill(self) -> int:
        """How many steps the buffer currently holds (max = seq_len)."""
        return len(self._buffer)

    @property
    def is_ready(self) -> bool:
        """True once the buffer has been filled for the first time."""
        return len(self._buffer) == self._seq_len


class BookPredictor:
    """
    Higher-level wrapper that accepts raw market events (as rows of a DataFrame)
    and manages the OrderBook internally.

    Useful for backtesting or replaying a full CSV file.

    Parameters
    ----------
    events : pd.DataFrame
        Raw market events DataFrame.
    model_path, scaler_params_path, seq_len, device : see OnlinePredictor.
    """

    def __init__(
        self,
        events: pd.DataFrame,
        model_path: Path,
        scaler_params_path: Path,
        seq_len: int = 50,
        device: str = "cpu",
    ) -> None:
        self._book = OrderBook(events)
        self._predictor = OnlinePredictor(model_path, scaler_params_path, seq_len, device)

    def step(self) -> Optional[float]:
        """Advance one book update and return a prediction (or None if buffer not full)."""
        if not self._book.has_next():
            return None
        self._book.update()
        features = self._book.get_features()
        return self._predictor.push_event(features)

    def has_next(self) -> bool:
        return self._book.has_next()
