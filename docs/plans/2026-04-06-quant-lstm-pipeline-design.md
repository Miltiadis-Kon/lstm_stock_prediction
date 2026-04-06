# Quant-Research LSTM Pipeline Design

## Overview
A robust Python pipeline utilizing PyTorch, `yfinance`, and `pandas_ta` to train an LSTM model for 5-minute intraday trading. The goal is to predict the "Log Return" of the next 5-minute candle based on the last 60 candles with advanced technical indicators and relative index strength.

## Architecture
The codebase will adopt a fully modular package structure within `ml_training/`:
1. `data.py`: Handles data fetching, indicator generation, transformations, and window sequencing.
2. `model.py`: Defines the Neural Network architecture.
3. `train.py`: The orchestration script that trains the model and saves the artifacts.

## Components Breakdown

### 1. Data Fetching & Alignment (`data.py`)
- **Sources:** Fetch up to 60 days of 5-minute interval data via `yfinance` for a given Target Ticker (e.g., 'AAPL') and an Index Benchmark (e.g., 'QQQ').
- **Alignment:** Perform an inner join on timestamps via `pd.merge` to ensure exact time alignment. Any resulting internal NaNs inside the series will be forward-filled (`ffill`).
- **Log Relative Strength:** We will calculate `LS = ln(Target_Close / Index_Close)` to measure benchmark correlation while maintaining log-normal distribution properties.

### 2. Feature Engineering & Preprocessing (`data.py`)
- **Indicators (`pandas_ta`):**
  - **Momentum:** RSI (14), MACD (12, 26, 9)
  - **Volatility:** ATR (14), Bollinger Bands %B
  - **Volume:** OBV, Volume SMA (20)
- **Statistical Features:** Log Return of the Close price, and 20-period Rolling Volatility (std dev) of Log Returns.
- **Stationarity:** Raw prices will be dropped prior to sequence generation; the model will rely strictly on log returns, relative log strength, and stationary indicators.
- **Scaling (`scikit-learn`):**
  - `MinMaxScaler(0, 1)`: Applied to technical indicators.
  - `StandardScaler`: Applied independently to volume features AND the target `Log Return` variable. 

### 3. PyTorch Windowing & Dataset (`data.py`)
- **Train/Test Split:** Standard chronological split (e.g., 80% train, 20% test) with NO random shuffling to definitively prevent data leakage.
- **Custom Dataset:** A subclass of `torch.utils.data.Dataset` that takes the preprocessed dataframe and lookback length (`60`). Its `__getitem__` method will slice the dataframe on-the-fly to return `X_seq` (`[60, num_features]`) and `y_target` (`[1]`).

### 4. Model Architecture & Persistence (`model.py` & `train.py`)
- **TradingLSTM (`model.py`):**
  - Inherits from `nn.Module` and the requested `PyTorchModelHubMixin`.
  - Architecture: Passes the sequence through an `LSTM` layer (`hidden_dim=64, num_layers=2, batch_first=True, dropout=0.2`), taking the final hidden state into a fully connected `Linear` layer outputting a single regression value.
- **Training Orchestration (`train.py`):**
  - A clean loop using `MSELoss` (computed on scaled targets) optimized via `Adam`.
  - **Artifacts:** Upon completion, the model weights will be persisted locally via the Hub Mixin (`save_pretrained`), and the fitted scalers will be serialized strictly using `joblib` allowing immediate reuse in a separate inference repo.
