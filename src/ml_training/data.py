"""
data.py — Data Acquisition, Feature Engineering, Scaling, and Dataset.

Pipeline flow:
  1. load_ohlcv()            → load a single OHLCV series (yfinance OR CSV)
  2. fetch_and_align_data()  → load both tickers, inner-join, compute LRS
  3. engineer_features()     → stationary indicators; raw price columns removed
  4. scale_data()            → MinMaxScaler for indicators, StandardScaler for volume
                               and target Log Return
  5. FinancialDataset        → memory-efficient on-the-fly windowing

─────────────────────────────────────────────────────────────────
Expected CSV format (when using --target-csv / --index-csv):
─────────────────────────────────────────────────────────────────
The CSV must have at minimum these five columns (any case):
    Open, High, Low, Close, Volume

The timestamp must be either:
  • The first column (any name), parsed as datetime, OR
  • A column named "Datetime" or "Date"

Example (yfinance export):
    Datetime,Open,High,Low,Close,Volume
    2023-01-03 09:30:00-05:00,125.02,125.35,124.89,125.07,1234567
    2023-01-03 09:35:00-05:00,125.08,125.40,124.95,125.22,987654
    ...

The interval / frequency is detected automatically from the timestamps, so the same
CSV format works for 5-minute, hourly, daily, or any other granularity.
─────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import pandas_ta as ta
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# 1. Single-series loader  (yfinance  OR  CSV)
# ──────────────────────────────────────────────────────────────

def load_ohlcv(
    ticker: str,
    *,
    csv_path: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    days: Optional[int] = None,
    interval: str = "5m",
) -> pd.DataFrame:
    """
    Load a single OHLCV time-series from yfinance or a CSV file.

    Priority logic:
      1. If ``csv_path`` is provided → load from file (ticker name used for logging only).
      2. Else if ``start`` / ``end`` are given → yf.download(start=..., end=...).
      3. Else if ``days`` is given → yf.download(period="{days}d").
      4. Else default to ``period="60d"`` (yfinance 5-min limit).

    Args:
        ticker:   Ticker label (used for logging and column naming).
        csv_path: Optional path to a CSV file (see module docstring for format).
        start:    Optional start date string, e.g. ``"2020-01-01"``.
        end:      Optional end date string, e.g. ``"2024-12-31"``.
        days:     Optional look-back window in calendar days (used only when
                  start/end are not specified).
        interval: yfinance interval string, e.g. ``"5m"``, ``"1h"``, ``"1d"``.
                  Ignored when loading from CSV (frequency is inferred).

    Returns:
        pd.DataFrame with a DatetimeIndex and columns:
            Open, High, Low, Close, Volume  (standardised capitalisation).
    """
    if csv_path:
        logger.info("Loading %s from CSV: %s", ticker, csv_path)
        df = _load_csv(csv_path)
    else:
        if start and end:
            logger.info(
                "Downloading %s via yfinance  interval=%s  %s → %s",
                ticker, interval, start, end,
            )
            df = yf.download(
                ticker, start=start, end=end,
                interval=interval, auto_adjust=True, progress=False,
            )
        else:
            period = f"{days}d" if days else "60d"
            logger.info(
                "Downloading %s via yfinance  interval=%s  period=%s",
                ticker, interval, period,
            )
            df = yf.download(
                ticker, period=period,
                interval=interval, auto_adjust=True, progress=False,
            )

        # yfinance sometimes returns a MultiIndex (ticker, field) — flatten it
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

    _validate_ohlcv(df, source=csv_path or ticker)
    logger.info("Loaded %d rows for %s", len(df), ticker)
    return df


def _load_csv(path: str) -> pd.DataFrame:
    """
    Load an OHLCV CSV into a DataFrame with a DatetimeIndex.

    Accepts any CSV where the datetime is the first column or a column named
    'Datetime' or 'Date'. Column names are normalised to title-case so that
    'open', 'OPEN', 'Open' all map to 'Open'.
    """
    df = pd.read_csv(path)

    # Normalise column names to title-case
    df.columns = [c.strip().title() for c in df.columns]

    # Identify the datetime column
    dt_candidates = [c for c in df.columns if c in ("Datetime", "Date", "Timestamp", "Time")]
    if dt_candidates:
        dt_col = dt_candidates[0]
    else:
        dt_col = df.columns[0]   # assume first column is the timestamp

    df[dt_col] = pd.to_datetime(df[dt_col], utc=True)
    df = df.set_index(dt_col).sort_index()
    df.index.name = "Datetime"
    return df


def _validate_ohlcv(df: pd.DataFrame, source: str) -> None:
    """Raise a clear error if required OHLCV columns are missing."""
    required = {"Open", "High", "Low", "Close", "Volume"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(
            f"OHLCV data from '{source}' is missing columns: {missing}. "
            f"Found: {list(df.columns)}"
        )
    if df.empty:
        raise ValueError(f"No data returned from '{source}'. Check ticker / date range.")


# ──────────────────────────────────────────────────────────────
# 2. Dual-series fetch + alignment
# ──────────────────────────────────────────────────────────────

def fetch_and_align_data(
    target_ticker: str,
    index_ticker: str,
    *,
    # ── yfinance options ──────────────────────────────────────
    start: Optional[str] = None,
    end: Optional[str] = None,
    days: Optional[int] = 60,
    interval: str = "5m",
    # ── CSV overrides ─────────────────────────────────────────
    target_csv: Optional[str] = None,
    index_csv: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load OHLCV data for a target stock and a benchmark index, align their
    timestamps via an inner join, and compute the Log Relative Strength.

    Data source (same logic applied independently to each ticker):
      • If ``*_csv`` is provided → load from CSV file.
      • Else if ``start`` / ``end`` are given → yf.download with date range.
      • Else → yf.download with ``period="{days}d"``.

    Args:
        target_ticker: Symbol for the stock to predict (e.g. ``"AAPL"``).
        index_ticker:  Benchmark symbol (e.g. ``"QQQ"`` or ``"SPY"``).
        start:         Start date string (``"YYYY-MM-DD"``). Works with any interval.
        end:           End date string  (``"YYYY-MM-DD"``).
        days:          Calendar-day look-back (used only when start/end absent).
                       yfinance limits: 5m→60d, 1h→730d, 1d→unlimited.
        interval:      Candle size: ``"5m"`` | ``"1h"`` | ``"1d"`` | etc.
        target_csv:    Path to CSV file for the target ticker (overrides yfinance).
        index_csv:     Path to CSV file for the benchmark (overrides yfinance).

    Returns:
        pd.DataFrame with columns:
            Open, High, Low, Close_target, Volume_target,
            Close_index, Volume_index, Log_Relative_Strength
    """
    # Load each series independently
    target_df = load_ohlcv(
        target_ticker, csv_path=target_csv,
        start=start, end=end, days=days, interval=interval,
    )
    index_df = load_ohlcv(
        index_ticker, csv_path=index_csv,
        start=start, end=end, days=days, interval=interval,
    )

    # Rename to avoid column collisions after merge
    target_cols = target_df[["Open", "High", "Low", "Close", "Volume"]].rename(
        columns={"Close": "Close_target", "Volume": "Volume_target"}
    )
    index_cols = index_df[["Close", "Volume"]].rename(
        columns={"Close": "Close_index", "Volume": "Volume_index"}
    )

    # Inner join — only keep timestamps present in BOTH series
    df = pd.merge(
        target_cols,
        index_cols,
        left_index=True,
        right_index=True,
        how="inner",
    )

    if df.empty:
        raise ValueError(
            "After inner-joining target and index the DataFrame is empty. "
            "Check that both data sources cover the same date range."
        )

    # Forward-fill any residual gaps (brief outages, early/late close days)
    df.ffill(inplace=True)

    # Log Relative Strength = ln(P_stock / P_index)
    # Keeps log-normal distribution consistent with the Log Return target.
    df["Log_Relative_Strength"] = np.log(df["Close_target"] / df["Close_index"])

    logger.info("Aligned dataset: %d rows, %d columns", len(df), len(df.columns))
    return df


# ──────────────────────────────────────────────────────────────
# 2. Feature Engineering
# ──────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
    """
    Compute technical indicators and the prediction target.

    Design follows the LSTM_CodeTrading_1.ipynb notebook approach:
      • Raw OHLC prices are KEPT as features (they are scaled, not log-transformed).
      • EMA trend indicators (fast/medium/slow) replace MACD for cleaner signals.
      • RSI(15) for momentum.
      • Target = next candle's (Close - Open) price deviation.
          - Positive → next candle closes above its open (bullish).
          - Negative → next candle closes below its open (bearish).
      • TargetClass = binary label (1 if Target > 0) — stored for optional
        classification use but NOT fed to the regressor.
      • Log_Relative_Strength is kept as an extra feature (our enhancement
        over the original notebook).

    Args:
        df:          Output of fetch_and_align_data().
        is_training: If True, drops the final row where Target is NaN. If False
                     (inference), fills the final Target with 0.0 to keep the
                     row so we can predict from it.

    Returns:
        pd.DataFrame ready for scale_data(), with columns:
            Open, High, Low, Close_target, RSI_15,
            EMA_20, EMA_100, EMA_150,
            Log_Relative_Strength,
            Target              ← next candle Close - Open  (regression target)
            TargetClass         ← 1/0 binary label (kept for reference)
    """
    df = df.copy()

    close = df["Close_target"]
    open_ = df["Open"]

    # ── Momentum ──────────────────────────────────────────────
    df["RSI_15"] = ta.rsi(close, length=15)

    # ── Trend (EMA family, matching notebook lengths) ──────────
    df["EMA_20"]  = ta.ema(close, length=20)
    df["EMA_100"] = ta.ema(close, length=100)
    df["EMA_150"] = ta.ema(close, length=150)

    # ── Target: next-candle price deviation (Close - Open) ─────
    # shift(-1): row i holds the deviation FOR candle i+1
    df["Target"]      = (close - open_).shift(-1)
    df["TargetClass"] = (df["Target"] > 0).astype(int)

    # ── Drop columns not used as model input ───────────────────
    # Keep: Open, High, Low, Close_target, RSI_15, EMA_20/100/150,
    #        Log_Relative_Strength, Target, TargetClass
    # Drop: raw index price, volume columns
    drop_cols = ["Close_index", "Volume_target", "Volume_index"]
    df.drop(columns=drop_cols, inplace=True, errors="ignore")

    # Drop warm-up NaN rows (EMA_150 needs 150 rows)
    # If inferencing (is_training=False), we MUST keep the last row
    # (where Target is NaN because the next candle hasn't occurred).
    if not is_training and len(df) > 0:
        df.iloc[-1, df.columns.get_loc("Target")] = 0.0
        df.iloc[-1, df.columns.get_loc("TargetClass")] = 0
    df.dropna(inplace=True)

    logger.info("Feature matrix: %d rows × %d columns", len(df), len(df.columns))
    return df


# ──────────────────────────────────────────────────────────────
# 3. Scaling
# ──────────────────────────────────────────────────────────────

# These lists are kept for backward-compat imports; the new scale_data
# applies a SINGLE MinMaxScaler across all numeric columns (including the
# target), mirroring the notebook approach.  They are no longer used
# internally but callers that import them won't break.
MINMAX_FEATURES: list = []
PRICE_INDICATOR_FEATURES: list = []
VOLUME_FEATURES: list = []


def scale_data(
    df: pd.DataFrame,
    target_col: str = "Target",
) -> Tuple[pd.DataFrame, Dict]:
    """
    Scale ALL numeric feature columns (including the target) with a single
    MinMaxScaler(0, 1), exactly as in the LSTM_CodeTrading_1.ipynb notebook.

    Why a single scaler?
      The notebook scales every column — raw prices, indicators, AND the target
      — together.  This preserves the relative magnitude relationships between
      price-level features (Open, High, Low, Close, EMA) and the target
      (Close - Open deviation), which are all in the same price-dollar space.
      A separate target scaler would distort these relationships.

    The 'target' key in the returned scalers dict is a view onto the same
    MinMaxScaler so that inference code can call
        scalers['target'].inverse_transform(pred)
    without changes.

    Args:
        df:         Feature DataFrame from engineer_features() (train split only).
        target_col: Column holding the regression target (default: "Target").

    Returns:
        (scaled_df, scalers) where scalers is:
            {'minmax': MinMaxScaler,   # fitted on ALL columns
             'target': MinMaxScaler}   # same object — for inverse_transform
    """
    df = df.copy()

    # Scale every numeric column (TargetClass is int 0/1 and also scales fine)
    sc = MinMaxScaler(feature_range=(0, 1))
    df[df.columns] = sc.fit_transform(df)

    scalers: Dict = {
        "minmax": sc,
        "target": sc,   # same object; inference calls scalers['target'].inverse_transform
    }

    logger.info(
        "Scaled %d columns with MinMaxScaler (including target='%s')",
        len(df.columns), target_col,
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
        target_col: str = "Target",
    ) -> None:
        self.lookback = lookback
        # TargetClass is kept in df but excluded from both X and y;
        # it can be used for post-hoc classification metrics externally.
        exclude = {target_col, "TargetClass"}
        feature_cols = [c for c in df.columns if c not in exclude]

        self.features = df[feature_cols].values.astype(np.float32)
        self.targets  = df[target_col].values.astype(np.float32)

    def __len__(self) -> int:
        # Each sample needs `lookback` rows of features + 1 target row ahead
        return len(self.features) - self.lookback

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.features[idx : idx + self.lookback]   # (lookback, n_features)
        y = self.targets[idx + self.lookback]           # scalar — next candle deviation
        return (
            torch.from_numpy(x),
            torch.tensor([y], dtype=torch.float32),
        )
