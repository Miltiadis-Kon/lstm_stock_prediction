"""
train.py — End-to-end training orchestrator.

─────────────────────────────────────────────────────────────────
Usage examples:
─────────────────────────────────────────────────────────────────

# 5-min data (last 60 days, yfinance default)
python -m src.ml_training.train --ticker AAPL --index QQQ

# Daily candles, multi-year history via yfinance date range
python -m src.ml_training.train --ticker AAPL --index SPY \\
    --interval 1d --start 2018-01-01 --end 2024-12-31 --epochs 50

# Hourly candles, last 2 years
python -m src.ml_training.train --ticker MSFT --index QQQ \\
    --interval 1h --days 730 --epochs 30

# Custom CSV files (any interval, any length — see data.py for format)
python -m src.ml_training.train --ticker AAPL --index SPY \\
    --target-csv data/AAPL_daily.csv --index-csv data/SPY_daily.csv \\
    --epochs 50

─────────────────────────────────────────────────────────────────
Saved artifacts (inside --output-dir, default: artifacts/):
─────────────────────────────────────────────────────────────────
    TradingLSTM/          → model weights (pytorch_model.pt) + config.json
    scalers.joblib        → dict of fitted sklearn scalers:
                              'minmax'   → MinMaxScaler  (bounded indicators)
                              'standard' → StandardScaler (MACD, ATR, volume)
                              'target'   → StandardScaler (target log return)

At inference time:
    from src.ml_training.model import TradingLSTM
    import joblib, torch

    model   = TradingLSTM.from_pretrained("artifacts/TradingLSTM")
    scalers = joblib.load("artifacts/scalers.joblib")
    # inverse-transform predictions back to real log-return space:
    pred_scaled = model(x).detach().numpy()
    pred_real   = scalers['target'].inverse_transform(pred_scaled)
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.ml_training.data import (
    FinancialDataset,
    engineer_features,
    fetch_and_align_data,
    scale_data,
)
from src.ml_training.model import TradingLSTM

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# Core training function
# ──────────────────────────────────────────────────────────────

def train_pipeline(
    target_ticker: str = "AAPL",
    index_ticker: str = "QQQ",
    # ── Data source ────────────────────────────────────────────
    start: str | None = None,
    end: str | None = None,
    days: int | None = 60,
    interval: str = "5m",
    target_csv: str | None = None,
    index_csv: str | None = None,
    # ── Model hyper-parameters ─────────────────────────────────
    lookback: int = 60,
    train_ratio: float = 0.80,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.2,
    # ── Training ───────────────────────────────────────────────
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    # ── Output ─────────────────────────────────────────────────
    output_dir: str = "artifacts",
    device: str | None = None,
) -> None:
    """
    Full training pipeline: fetch → engineer → scale → train → save.

    The chronological 80/20 split is applied BEFORE fitting any scaler so that
    test-set statistics never leak into the training scalers.

    See module docstring for CLI usage examples and CSV format specification.
    """
    # ── Device selection ──────────────────────────────────────
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    dev = torch.device(device)
    logger.info("Using device: %s", dev)

    # ── 1. Fetch & align ──────────────────────────────────────
    df_raw = fetch_and_align_data(
        target_ticker,
        index_ticker,
        start=start,
        end=end,
        days=days,
        interval=interval,
        target_csv=target_csv,
        index_csv=index_csv,
    )

    # ── 2. Feature engineering ────────────────────────────────
    logger.info("Engineering features …")
    df_feat = engineer_features(df_raw)
    logger.info("Feature matrix: %d rows × %d columns", *df_feat.shape)

    # ── 3. Chronological train / test split ───────────────────
    split_idx = int(len(df_feat) * train_ratio)
    train_df = df_feat.iloc[:split_idx]
    test_df  = df_feat.iloc[split_idx:]
    logger.info("Split: %d train rows / %d test rows", len(train_df), len(test_df))

    # ── 4. Scale — fit ONLY on train data ─────────────────────
    logger.info("Scaling (fit on train) …")
    train_scaled, scalers = scale_data(train_df, target_col="Target")

    # Apply the same fitted scaler to test — transform only, no re-fit
    test_scaled = test_df.copy()
    test_scaled[test_df.columns] = scalers["minmax"].transform(test_df)

    # ── 5. PyTorch Datasets & DataLoaders ─────────────────────
    train_dataset = FinancialDataset(train_scaled, lookback=lookback, target_col="Target")
    test_dataset  = FinancialDataset(test_scaled,  lookback=lookback, target_col="Target")

    # shuffle=True is safe here: windows are independently sampled from the
    # training portion, and there's no future-data leakage between windows.
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)

    logger.info(
        "Dataset: %d train samples / %d test samples",
        len(train_dataset), len(test_dataset),
    )

    # ── 6. Model ──────────────────────────────────────────────
    input_dim = train_dataset.features.shape[1]
    model = TradingLSTM(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(dev)
    logger.info(
        "TradingLSTM  input_dim=%d  hidden=%d  layers=%d  params=%d",
        input_dim, hidden_dim, num_layers,
        sum(p.numel() for p in model.parameters()),
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # ── 7. Training loop ──────────────────────────────────────
    logger.info("Training for %d epochs …", epochs)
    for epoch in range(1, epochs + 1):
        # ── Train ──
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(dev), y_batch.to(dev)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # ── Validate ──
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch, y_batch = X_batch.to(dev), y_batch.to(dev)
                val_loss += criterion(model(X_batch), y_batch).item()

        logger.info(
            "Epoch %3d/%d  train_loss=%.6f  val_loss=%.6f",
            epoch, epochs,
            train_loss / max(len(train_loader), 1),
            val_loss   / max(len(test_loader),  1),
        )

    # ── 8. Persist artifacts ──────────────────────────────────
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model_dir = out_path / "TradingLSTM"
    model.save_pretrained(str(model_dir))
    logger.info("Model saved → %s", model_dir)

    scaler_path = out_path / "scalers.joblib"
    joblib.dump(scalers, scaler_path)
    logger.info("Scalers saved → %s", scaler_path)

    logger.info("Pipeline complete.")


# ──────────────────────────────────────────────────────────────
# CLI entry-point
# ──────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train the intraday LSTM pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Tickers ────────────────────────────────────────────────
    g = p.add_argument_group("Tickers")
    g.add_argument("--ticker",      default="AAPL", help="Target stock ticker")
    g.add_argument("--index",       default="QQQ",  help="Benchmark index ticker")

    # ── Data source ────────────────────────────────────────────
    g = p.add_argument_group(
        "Data source",
        "Use --start/--end (or --days) to fetch from yfinance, "
        "or --target-csv/--index-csv to load local CSV files.",
    )
    g.add_argument("--interval",    default="5m",
                   help="Candle interval: 5m | 1h | 1d | ... (yfinance notation)")
    g.add_argument("--start",       default=None,
                   help="Start date YYYY-MM-DD (enables multi-year history)")
    g.add_argument("--end",         default=None,
                   help="End date YYYY-MM-DD")
    g.add_argument("--days",        type=int, default=60,
                   help="Look-back days when --start/--end not given "
                        "(5m limit=60, 1h limit=730, 1d=unlimited)")
    g.add_argument("--target-csv",  default=None, metavar="PATH",
                   help="CSV file for target ticker (overrides yfinance)")
    g.add_argument("--index-csv",   default=None, metavar="PATH",
                   help="CSV file for benchmark ticker (overrides yfinance)")

    # ── Model ──────────────────────────────────────────────────
    g = p.add_argument_group("Model hyper-parameters")
    g.add_argument("--lookback",    type=int,   default=60,   help="LSTM sequence length (candles)")
    g.add_argument("--hidden-dim",  type=int,   default=64,   help="LSTM hidden units")
    g.add_argument("--num-layers",  type=int,   default=2,    help="Stacked LSTM layers")
    g.add_argument("--dropout",     type=float, default=0.2,  help="Inter-layer dropout")

    # ── Training ───────────────────────────────────────────────
    g = p.add_argument_group("Training")
    g.add_argument("--epochs",      type=int,   default=10,   help="Training epochs")
    g.add_argument("--batch-size",  type=int,   default=64,   help="DataLoader batch size")
    g.add_argument("--lr",          type=float, default=1e-3, help="Adam learning rate")
    g.add_argument("--train-ratio", type=float, default=0.80, help="Chronological train split")

    # ── Output ─────────────────────────────────────────────────
    g = p.add_argument_group("Output")
    g.add_argument("--output-dir",  default="artifacts", help="Where to save model + scalers")
    g.add_argument("--device",      default=None,
                   help="Force device: cuda | mps | cpu (auto-detected if omitted)")

    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train_pipeline(
        target_ticker=args.ticker,
        index_ticker=args.index,
        start=args.start,
        end=args.end,
        days=args.days,
        interval=args.interval,
        target_csv=args.target_csv,
        index_csv=args.index_csv,
        lookback=args.lookback,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        train_ratio=args.train_ratio,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        output_dir=args.output_dir,
        device=args.device,
    )
