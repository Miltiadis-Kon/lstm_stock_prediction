"""
model.py — TradingLSTM architecture.

Architecture:
  LSTM (hidden_dim=64, num_layers=2, batch_first=True, dropout=0.2)
    └─ takes the LAST hidden state
       └─ Linear(hidden_dim → 1)  → predicted scaled log return

Save / Load (no safetensors dependency required):
    model.save_pretrained("artifacts/TradingLSTM")  → writes pytorch_model.pt + config.json
    model = TradingLSTM.from_pretrained("artifacts/TradingLSTM")
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin


class TradingLSTM(nn.Module, PyTorchModelHubMixin):
    """
    LSTM regression model for predicting the next-candle log return.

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

        # Store so _save_pretrained / _from_pretrained can reconstruct the model
        self._config = {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
        }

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
        lstm_out, _ = self.lstm(x)          # (batch, seq_len, hidden_dim)
        last_hidden  = lstm_out[:, -1, :]   # take final timestep
        return self.fc(last_hidden)          # (batch, 1)

    # ──────────────────────────────────────────────────────────
    # HuggingFace Hub Mixin — plain torch.save (no safetensors)
    # ──────────────────────────────────────────────────────────

    def _save_pretrained(self, save_directory: Path) -> None:  # type: ignore[override]
        """Persist weights + config without requiring the safetensors package."""
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)

        # Weights
        torch.save(self.state_dict(), save_directory / "pytorch_model.pt")
        # Architecture config (needed to reconstruct on load)
        with open(save_directory / "config.json", "w") as f:
            json.dump(self._config, f, indent=2)

    @classmethod
    def _from_pretrained(  # type: ignore[override]
        cls,
        model_id: str,
        *,
        map_location: Optional[str] = None,
        **kwargs,
    ) -> "TradingLSTM":
        """Load weights + config saved by _save_pretrained."""
        model_dir = Path(model_id)
        with open(model_dir / "config.json") as f:
            config = json.load(f)

        model = cls(**config)
        state_dict = torch.load(
            model_dir / "pytorch_model.pt",
            map_location=map_location or "cpu",
            weights_only=True,   # safe load (PyTorch >= 2.0)
        )
        model.load_state_dict(state_dict)
        return model
