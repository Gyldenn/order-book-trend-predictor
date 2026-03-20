"""
GRU-based sequence model for order book log-return prediction.

Architecture
------------
Input:  (batch, seq_len, input_size)  — normalized feature sequences
Hidden: 2-layer GRU with configurable hidden_size
Output: (batch, 1)  — scalar log-return prediction

Design decisions
----------------
- GRU over RNN: captures longer-range dependencies without vanishing gradient,
  fewer parameters than LSTM, empirically faster to converge on financial sequences.
- 2 layers: enough capacity for microstructure patterns; 3+ layers overfit with
  a single day of data and slow down TorchScript inference.
- No normalization inside forward(): normalization is the pipeline's responsibility,
  not the model's. Embedding it in forward() couples the model to a specific dataset
  and breaks portability.
- Output is a raw scalar (no sigmoid/tanh): the target is log-return which is
  unbounded, so no output activation.
"""

import torch
import torch.nn as nn


class TrendGRU(nn.Module):
    """
    Parameters
    ----------
    input_size : int
        Number of features per timestep. Default 14 (all features except mid_price).
    hidden_size : int
        GRU hidden dimension.
    num_layers : int
        Number of stacked GRU layers.
    dropout : float
        Dropout probability applied between GRU layers (ignored if num_layers == 1).
    output_size : int
        Output dimension. 1 for scalar log-return regression.
    """

    def __init__(
        self,
        input_size: int = 14,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        output_size: int = 1,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor, shape (batch, seq_len, input_size)

        Returns
        -------
        torch.Tensor, shape (batch, output_size)
        """
        out, _ = self.gru(x)          # (batch, seq_len, hidden_size)
        return self.fc(out[:, -1, :]) # use last timestep hidden state

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
