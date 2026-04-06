"""
train.py — End-to-end training orchestrator.

Usage:
    python -m src.ml_training.train
    python -m src.ml_training.train --ticker MSFT --index SPY --epochs 20

Saved artifacts (inside --output-dir, default: artifacts/):
    TradingLSTM/          → model weights + config (HuggingFace Hub format)
    scalers.joblib        → dict of fitted sklearn scalers:
                              'minmax'   → MinMaxScaler  (bounded indicators)
                              'standard' → StandardScaler (MACD, ATR, volume)
                              'target'   → StandardScaler (target log return)

At inference time load with:
    from src.ml_training.model import TradingLSTM
    import joblib, torch

    model   = TradingLSTM.from_pretrained("artifacts/TradingLSTM")
    scalers = joblib.load("artifacts/scalers.joblib")
    # inverse-transform predictions:
    raw_pred = scalers['target'].inverse_transform(model(x).detach().numpy())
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
    days: int = 60,
    lookback: int = 60,
    train_ratio: float = 0.80,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.2,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    output_dir: str = "artifacts",
    device: str | None = None,
) -> None:
    """
    Full training pipeline: fetch → engineer → scale → train → save.

    The chronological 80/20 split is applied BEFORE fitting any scaler so that
    test-set statistics never leak into the training scalers.

    Args:
        target_ticker: Stock ticker to predict (e.g. 'AAPL').
        index_ticker:  Benchmark ticker (e.g. 'QQQ').
        days:          Days of 5-min history to fetch (yfinance max = 60).
        lookback:      Candles per input window fed to the LSTM.
        train_ratio:   Fraction of rows used for training (chronological).
        hidden_dim:    LSTM hidden units.
        num_layers:    Stacked LSTM layers.
        dropout:       Inter-layer dropout (ignored when num_layers == 1).
        epochs:        Training epochs.
        batch_size:    DataLoader batch size.
        lr:            Adam learning rate.
        output_dir:    Directory for saved model + scalers.
        device:        'cuda', 'mps', or 'cpu'. Auto-detected if None.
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
    logger.info("Fetching %s vs %s (%dd, 5-min) …", target_ticker, index_ticker, days)
    df_raw = fetch_and_align_data(target_ticker, index_ticker, days=days)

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
    train_scaled, scalers = scale_data(train_df, target_col="Target_Log_Return")

    # Apply the same (already-fitted) scalers to the test split
    from src.ml_training.data import MINMAX_FEATURES, PRICE_INDICATOR_FEATURES, VOLUME_FEATURES
    test_scaled = test_df.copy()
    mm_cols  = [c for c in MINMAX_FEATURES if c in test_scaled.columns]
    std_cols = [c for c in PRICE_INDICATOR_FEATURES + VOLUME_FEATURES if c in test_scaled.columns]
    if mm_cols:
        test_scaled[mm_cols]  = scalers["minmax"].transform(test_df[mm_cols])
    if std_cols:
        test_scaled[std_cols] = scalers["standard"].transform(test_df[std_cols])
    test_scaled[["Target_Log_Return"]] = scalers["target"].transform(
        test_df[["Target_Log_Return"]]
    )

    # ── 5. PyTorch Datasets & DataLoaders ─────────────────────
    train_dataset = FinancialDataset(train_scaled, lookback=lookback)
    test_dataset  = FinancialDataset(test_scaled,  lookback=lookback)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)

    logger.info(
        "Dataset: %d train samples / %d test samples",
        len(train_dataset), len(test_dataset),
    )

    # ── 6. Model, loss, optimizer ─────────────────────────────
    input_dim = train_dataset.features.shape[1]
    model = TradingLSTM(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(dev)
    logger.info("Model input_dim=%d | params=%d", input_dim,
                sum(p.numel() for p in model.parameters()))

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # ── 7. Training loop ──────────────────────────────────────
    logger.info("Training for %d epochs …", epochs)
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(dev), y_batch.to(dev)
            optimizer.zero_grad()
            preds = model(X_batch)
            loss  = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # ── Validation pass (no gradient) ─────────────────────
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
            val_loss  / max(len(test_loader),  1),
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
    p = argparse.ArgumentParser(description="Train the intraday LSTM pipeline.")
    p.add_argument("--ticker",      default="AAPL",      help="Target ticker (default: AAPL)")
    p.add_argument("--index",       default="QQQ",       help="Benchmark ticker (default: QQQ)")
    p.add_argument("--days",        type=int, default=60, help="Days of 5-min history")
    p.add_argument("--lookback",    type=int, default=60, help="Candles per LSTM window")
    p.add_argument("--epochs",      type=int, default=10, help="Training epochs")
    p.add_argument("--batch-size",  type=int, default=64, help="DataLoader batch size")
    p.add_argument("--lr",          type=float, default=1e-3, help="Adam learning rate")
    p.add_argument("--output-dir",  default="artifacts",  help="Where to save model + scalers")
    p.add_argument("--device",      default=None,         help="cuda / mps / cpu (auto if omitted)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train_pipeline(
        target_ticker=args.ticker,
        index_ticker=args.index,
        days=args.days,
        lookback=args.lookback,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        output_dir=args.output_dir,
        device=args.device,
    )
