"""
Tests for ml_training.data: data fetching, alignment, and feature engineering.
"""
import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch

from src.ml_training.data import fetch_and_align_data


def _make_ohlcv(close_values, index):
    """Helper: build a yfinance-style DataFrame with all OHLCV columns."""
    n = len(close_values)
    return pd.DataFrame(
        {
            "Open": close_values,
            "High": [c * 1.001 for c in close_values],
            "Low": [c * 0.999 for c in close_values],
            "Close": close_values,
            "Volume": [100_000] * n,
        },
        index=index,
    )


def test_fetch_and_align_data():
    idx = pd.date_range("2023-01-03 09:30", periods=4, freq="5min")
    mock_target = _make_ohlcv([150.0, 151.0, 152.0, 153.0], idx)
    mock_index = _make_ohlcv([300.0, 302.0, 304.0, 306.0], idx)

    with patch("src.ml_training.data.yf.download") as mock_dl:
        mock_dl.side_effect = [mock_target, mock_index]
        df = fetch_and_align_data("AAPL", "QQQ", days=1)

    assert "Close_target" in df.columns, "Missing Close_target"
    assert "Close_index" in df.columns, "Missing Close_index"
    assert "Log_Relative_Strength" in df.columns, "Missing Log_Relative_Strength"
    assert df["Log_Relative_Strength"].isna().sum() == 0, "NaNs found in LRS"
    # LRS = ln(150/300) ≈ -0.693
    expected_lrs = np.log(150.0 / 300.0)
    assert abs(df["Log_Relative_Strength"].iloc[0] - expected_lrs) < 1e-6
