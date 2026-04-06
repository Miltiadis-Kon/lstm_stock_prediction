"""
model.py — TradingLSTM architecture.

Architecture:
  LSTM (hidden_dim=64, num_layers=2, batch_first=True, dropout=0.2)
    └─ takes the LAST hidden state
       └─ Linear(hidden_dim → 1)  → predicted scaled log return

The class inherits PyTorchModelHubMixin so weights can be saved/loaded via
  model.save_pretrained("artifacts/TradingLSTM")
  model = TradingLSTM.from_pretrained("artifacts/TradingLSTM")
"""

from __future__ import annotations

import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin


class TradingLSTM(nn.Module, PyTorchModelHubMixin):
    """
    LSTM regression model for predicting the next 5-minute log return.

    Args:
        input_dim:  Number of input features (determined at runtime from the dataset).
        hidden_dim: Number of LSTM hidden units (default 64).
        num_layers: Number of stacked LSTM layers (default 2).
        dropout:    Dropout probability applied between LSTM layers (default 0.2).
                    Note: PyTorch ignores dropout when num_layers == 1.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,       # input shape: (batch, seq_len, features)
            dropout=dropout,
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, lookback, input_dim).

        Returns:
            Predicted scaled log returns of shape (batch_size, 1).
        """
        # lstm_out: (batch, seq_len, hidden_dim)
        lstm_out, _ = self.lstm(x)

        # Take the output at the final time step only
        last_hidden = lstm_out[:, -1, :]     # (batch, hidden_dim)

        return self.fc(last_hidden)           # (batch, 1)
