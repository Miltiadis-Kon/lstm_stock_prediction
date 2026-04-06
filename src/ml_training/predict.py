"""
predict.py — Inference script for TradingLSTM.

Usage examples:
    # Predict the next candle for AAPL using live yfinance data (default)
    python -m src.ml_training.predict --ticker AAPL --index QQQ

    # Predict using custom CSV data
    python -m src.ml_training.predict --ticker AAPL --index QQQ \\
        --target-csv data/AAPL_live.csv --index-csv data/QQQ_live.csv

    # Specify a custom model directory
    python -m src.ml_training.predict --ticker MSFT --model-dir artifacts
"""

import argparse
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd
import torch

from src.ml_training.data import engineer_features, fetch_and_align_data
from src.ml_training.model import TradingLSTM


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def predict_next_candle(
    ticker: str,
    index_ticker: str,
    model_dir: str = "artifacts",
    target_csv: str | None = None,
    index_csv: str | None = None,
    interval: str = "5m",
) -> None:
    """
    Load the trained model and scalers, fetch recent data, and predict the
    price deviation for the NEXT candle.
    """
    model_path = Path(model_dir) / "TradingLSTM"
    scaler_path = Path(model_dir) / "scalers.joblib"

    if not model_path.exists() or not scaler_path.exists():
        logger.error(f"Cannot find model or scalers in {model_dir}/")
        logger.error("Please run the training pipeline first to generate them.")
        sys.exit(1)

    # 1. Load model and scalers
    logger.info("Loading model from %s ...", model_path)
    model = TradingLSTM.from_pretrained(str(model_path))
    model.eval()

    logger.info("Loading scalers from %s ...", scaler_path)
    scalers = joblib.load(scaler_path)
    minmax_scaler = scalers["minmax"]
    
    # The lookback window length is saved in the model config during training.
    # We also need minimum 150 rows extra to compute the EMA_150 correctly.
    lookback = model._config.get("lookback", 60)
    required_rows = lookback + 150
    # Add a buffer just in case of missing index data after inner join
    fetch_days = 20 if interval == "5m" else 60

    # 2. Fetch recent data
    logger.info("Fetching recent data for %s (interval=%s) ...", ticker, interval)
    df_raw = fetch_and_align_data(
        ticker,
        index_ticker,
        days=fetch_days,
        interval=interval,
        target_csv=target_csv,
        index_csv=index_csv,
    )

    if len(df_raw) < required_rows:
        logger.error(
            f"Not enough data fetched. Need at least {required_rows} rows to "
            f"compute indicators and form a window, but got {len(df_raw)}."
        )
        sys.exit(1)

    # 3. Engineer features (is_training=False prevents dropping the final row)
    logger.info("Engineering features ...")
    df_feat = engineer_features(df_raw, is_training=False)
    
    if len(df_feat) < lookback:
        logger.error(f"After dropping NaNs, only {len(df_feat)} rows remain. Need {lookback}.")
        sys.exit(1)

    # The most recent `lookback` rows form our inference window block
    df_recent = df_feat.iloc[-lookback:].copy()

    # Get the timestamp of the last closed candle
    last_timestamp = df_recent.index[-1]
    current_close = df_recent["Close_target"].iloc[-1]

    # 4. Scale features using the loaded scaler
    cols_to_scale = df_recent.columns
    df_recent[cols_to_scale] = minmax_scaler.transform(df_recent[cols_to_scale])

    # 5. Prepare PyTorch tensor
    # FinancialDataset logic dictates: features don't include Target and TargetClass
    exclude_cols = {"Target", "TargetClass"}
    feature_cols = [c for c in df_recent.columns if c not in exclude_cols]
    
    x_numpy = df_recent[feature_cols].values.astype("float32")
    # Shape needs to be (batch_size, lookback, input_dim) -> (1, 60, n_features)
    x_tensor = torch.from_numpy(x_numpy).unsqueeze(0)

    # 6. Predict
    logger.info("Running inference ...")
    with torch.no_grad():
        pred_scaled = model(x_tensor)  # shape (1, 1)

    # 7. Inverse transform the prediction
    # Our scaler was fitted on the entire DataFrame of features. To inverse-transform
    # just the Target, we create a dummy array with the same shape, place our prediction
    # in the Target column, inverse transform the whole array, and extract it back.
    dummy_array = pd.DataFrame(0.0, index=[0], columns=cols_to_scale)
    dummy_array["Target"] = pred_scaled.item()
    
    inversed_array = minmax_scaler.inverse_transform(dummy_array)
    target_idx = cols_to_scale.get_loc("Target")
    pred_real = inversed_array[0, target_idx]

    # 8. Report results
    print("\n" + "="*50)
    print(f"   INFERENCE RESULTS FOR {ticker}")
    print("="*50)
    print(f"Timestamp of current candle : {last_timestamp}")
    print(f"Current candle Close Price  : ${current_close:.2f}")
    print("-" * 50)
    print(f"Predicted Next-Candle Deviation : ${pred_real:+.4f}")
    if pred_real > 0:
        print(f"Model Expectation               : BULLISH (Next Close > Next Open)")
    else:
        print(f"Model Expectation               : BEARISH (Next Close < Next Open)")
    print("="*50 + "\n")


def _parse_args():
    p = argparse.ArgumentParser(description="Run inference using the trained TradingLSTM model.")
    p.add_argument("--ticker", required=True, help="Target stock ticker")
    p.add_argument("--index", required=True, help="Benchmark index ticker")
    p.add_argument("--model-dir", default="artifacts", help="Directory containing the saved model")
    p.add_argument("--target-csv", default=None, help="Optional CSV for target")
    p.add_argument("--index-csv", default=None, help="Optional CSV for index")
    p.add_argument("--interval", default="5m", help="Candle interval (5m, 1h, 1d)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    predict_next_candle(
        ticker=args.ticker,
        index_ticker=args.index,
        model_dir=args.model_dir,
        target_csv=args.target_csv,
        index_csv=args.index_csv,
        interval=args.interval,
    )
