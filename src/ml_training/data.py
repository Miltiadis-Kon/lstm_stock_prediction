"""
data.py — Data Acquisition, Feature Engineering, Scaling, and Dataset.

Pipeline flow:
  1. fetch_and_align_data()  → raw OHLCV merged on timestamps
  2. engineer_features()     → stationary indicators; raw price columns removed
  3. scale_data()            → MinMaxScaler for indicators, StandardScaler for volume
                               and target Log Return
  4. FinancialDataset        → memory-efficient on-the-fly windowing (lookback=60)
"""

from __future__ import annotations

import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import pandas_ta as ta
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
# 1. Data Acquisition & Alignment
# ──────────────────────────────────────────────────────────────

def fetch_and_align_data(
    target_ticker: str,
    index_ticker: str,
    days: int = 60,
) -> pd.DataFrame:
    """
    Fetch 5-minute OHLCV data for both tickers and return a merged DataFrame.

    Steps:
      - Download up to `days` days of 5-min data for target and benchmark.
      - Inner-join on timestamps to guarantee exact alignment.
      - Forward-fill residual NaNs produced by the merge.
      - Compute Log Relative Strength: ln(target_close / index_close).

    Args:
        target_ticker: Ticker symbol for the stock to predict (e.g. 'AAPL').
        index_ticker:  Benchmark ticker symbol (e.g. 'QQQ').
        days:          Number of calendar days of history to fetch (max 60 for 5-min).

    Returns:
        pd.DataFrame with columns:
            Open, High, Low, Close_target, Volume_target,
            Close_index, Volume_index, Log_Relative_Strength
    """
    period = f"{days}d"
    logger.info("Downloading %s (%s, 5-min) …", target_ticker, period)
    target_df = yf.download(target_ticker, period=period, interval="5m", auto_adjust=True)

    logger.info("Downloading %s (%s, 5-min) …", index_ticker, period)
    index_df = yf.download(index_ticker, period=period, interval="5m", auto_adjust=True)

    # Flatten multi-level columns that yfinance sometimes returns
    for df in (target_df, index_df):
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

    # Select and rename to avoid collisions after merge
    target_cols = target_df[["Open", "High", "Low", "Close", "Volume"]].rename(
        columns={"Close": "Close_target", "Volume": "Volume_target"}
    )
    index_cols = index_df[["Close", "Volume"]].rename(
        columns={"Close": "Close_index", "Volume": "Volume_index"}
    )

    # Inner join — only keep candles where BOTH tickers have a value
    df = pd.merge(
        target_cols,
        index_cols,
        left_index=True,
        right_index=True,
        how="inner",
    )

    # Forward-fill any internal gaps (e.g. brief data feed outages)
    df.ffill(inplace=True)

    # Log Relative Strength: maintains log-normal consistency with the target
    df["Log_Relative_Strength"] = np.log(df["Close_target"] / df["Close_index"])

    logger.info("Aligned dataset: %d rows, %d columns", len(df), len(df.columns))
    return df


# ──────────────────────────────────────────────────────────────
# 2. Feature Engineering
# ──────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all technical indicators and the prediction target, then drop raw prices.

    Indicator groups:
      Momentum   : RSI(14), MACD(12,26,9)
      Volatility : ATR(14), Bollinger Bands %B(20), Rolling Volatility(20)
      Volume     : OBV, Volume SMA(20)
      Statistical: Log Return of Close, Rolling Volatility of Log Returns
      Relative   : Log_Relative_Strength (already in df)

    Target:
      Target_Log_Return = ln(Close_t / Close_{t-1})  — the NEXT candle's return
      (shifted back by 1 so that row i contains the return FOR candle i)

    Args:
        df: Output of fetch_and_align_data().

    Returns:
        pd.DataFrame with raw price/volume columns removed and NaN rows dropped.
    """
    df = df.copy()

    close = df["Close_target"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume_target"]

    # ── Momentum ──────────────────────────────────────────────
    df["RSI_14"] = ta.rsi(close, length=14)

    macd_df = ta.macd(close, fast=12, slow=26, signal=9)
    # pandas_ta returns columns: MACD_12_26_9, MACDh_12_26_9, MACDs_12_26_9
    df = pd.concat([df, macd_df], axis=1)

    # ── Volatility ────────────────────────────────────────────
    df["ATR_14"] = ta.atr(high=high, low=low, close=close, length=14)

    bb = ta.bbands(close, length=20)
    # pandas_ta returns: BBL_, BBM_, BBU_, BBB_, BBP_  (we want %B = BBP)
    bbp_col = [c for c in bb.columns if c.startswith("BBP")]
    if bbp_col:
        df["BB_PCT_B"] = bb[bbp_col[0]]

    # ── Volume ────────────────────────────────────────────────
    df["OBV"] = ta.obv(close=close, volume=volume)
    df["Volume_SMA_20"] = ta.sma(volume, length=20)

    # ── Statistical ───────────────────────────────────────────
    log_returns = np.log(close / close.shift(1))
    df["Log_Return"] = log_returns
    df["Rolling_Vol_20"] = log_returns.rolling(20).std()

    # ── Target (next-candle log return) ───────────────────────
    # shift(-1): row i holds the return of candle i+1 (what we're predicting)
    df["Target_Log_Return"] = log_returns.shift(-1)

    # ── Drop raw price & volume columns ───────────────────────
    raw_cols = ["Open", "High", "Low", "Close_target", "Close_index",
                "Volume_target", "Volume_index"]
    df.drop(columns=raw_cols, inplace=True, errors="ignore")

    # Drop any row that has a NaN (warm-up periods, last row with shifted target)
    df.dropna(inplace=True)

    logger.info("Feature matrix: %d rows × %d features", len(df), len(df.columns))
    return df


# ──────────────────────────────────────────────────────────────
# 3. Scaling
# ──────────────────────────────────────────────────────────────

# Column groups for scaling strategy
# MinMaxScaler(0,1)  → price-derived / bounded indicators
MINMAX_FEATURES = [
    "RSI_14",
    "BB_PCT_B",
    "Log_Relative_Strength",
    "Log_Return",
    "Rolling_Vol_20",
]

# Standard columns that are price-derived but unbounded (MACD family, ATR)
PRICE_INDICATOR_FEATURES = [
    "MACD_12_26_9",
    "MACDh_12_26_9",
    "MACDs_12_26_9",
    "ATR_14",
]

# StandardScaler → volume-based features (heavy right skew)
VOLUME_FEATURES = [
    "OBV",
    "Volume_SMA_20",
]


def scale_data(
    df: pd.DataFrame,
    target_col: str = "Target_Log_Return",
) -> Tuple[pd.DataFrame, Dict]:
    """
    Fit and apply scalers to the feature DataFrame.

    Scaling strategy (all scalers fitted on the provided df — caller must pass
    only the TRAIN split to avoid data leakage):

      MinMaxScaler(0,1)  → bounded indicators (RSI, BB %B, log returns, LRS)
      StandardScaler     → unbounded price indicators (MACD, ATR) + volume cols
      StandardScaler     → target log return (independent scaler, needed for
                           inverse-transforming predictions at inference time)

    Args:
        df:         Feature DataFrame produced by engineer_features().
        target_col: Name of the prediction target column.

    Returns:
        (scaled_df, scalers) where scalers is a dict with keys:
            'minmax'   → fitted MinMaxScaler
            'standard' → fitted StandardScaler for price indicators + volume
            'target'   → fitted StandardScaler for the target variable
    """
    df = df.copy()

    scalers: Dict = {}

    # ── MinMax features ───────────────────────────────────────
    mm_cols = [c for c in MINMAX_FEATURES if c in df.columns]
    if mm_cols:
        scalers["minmax"] = MinMaxScaler(feature_range=(0, 1))
        df[mm_cols] = scalers["minmax"].fit_transform(df[mm_cols])

    # ── Standard price-indicator + volume features ─────────────
    std_cols = [c for c in PRICE_INDICATOR_FEATURES + VOLUME_FEATURES if c in df.columns]
    if std_cols:
        scalers["standard"] = StandardScaler()
        df[std_cols] = scalers["standard"].fit_transform(df[std_cols])

    # ── Target variable (independent StandardScaler) ───────────
    scalers["target"] = StandardScaler()
    df[[target_col]] = scalers["target"].fit_transform(df[[target_col]])

    logger.info(
        "Scaled: %d MinMax cols, %d Standard cols, target='%s'",
        len(mm_cols),
        len(std_cols),
        target_col,
    )
    return df, scalers


# ──────────────────────────────────────────────────────────────
# 4. PyTorch Dataset — on-the-fly windowing
# ──────────────────────────────────────────────────────────────

class FinancialDataset(Dataset):
    """
    Memory-efficient sliding-window Dataset for time-series LSTM training.

    Instead of pre-allocating all windows upfront (O(N × lookback × features)),
    each window is sliced from the underlying numpy array on demand in __getitem__.

    Args:
        df:         Scaled feature DataFrame (output of scale_data).
        lookback:   Number of 5-minute candles per input sequence (default 60).
        target_col: Column name of the prediction target.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        lookback: int = 60,
        target_col: str = "Target_Log_Return",
    ) -> None:
        self.lookback = lookback
        # Separate features and targets as contiguous numpy arrays
        self.features = df.drop(columns=[target_col]).values.astype(np.float32)
        self.targets = df[target_col].values.astype(np.float32)

    def __len__(self) -> int:
        # Each sample needs lookback rows of features + 1 target row ahead
        return len(self.features) - self.lookback

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.features[idx : idx + self.lookback]          # (lookback, n_features)
        y = self.targets[idx + self.lookback]                  # scalar — next candle
        return (
            torch.from_numpy(x),
            torch.tensor([y], dtype=torch.float32),
        )
