# Quant LSTM Pipeline Implementation Plan

> **For Antigravity:** REQUIRED WORKFLOW: Use `.agent/workflows/execute-plan.md` to execute this plan in single-flow mode.

**Goal:** Build a robust, modular PyTorch LSTM training pipeline for 5-minute stock return predictions.

**Architecture:** A custom PyTorch `Dataset` processes 60-period overlapping windows on-the-fly. The pipeline leverages `yfinance` for intraday data, `pandas_ta` for indicators, and `scikit-learn` for separated feature scaling and target normalization. Model persistence relies on `PyTorchModelHubMixin`.

**Tech Stack:** `torch`, `yfinance`, `pandas_ta`, `scikit-learn`, `joblib`, `pytest`

---

### Task 1: Setup and Data Acquisition

**Files:**
- Create: `ml_training/__init__.py`
- Create: `ml_training/data.py`
- Create: `tests/test_data.py`

**Step 1: Write the failing test**
```python
import pandas as pd
from unittest.mock import patch
from ml_training.data import fetch_and_align_data

def test_fetch_and_align_data():
    idx = pd.date_range("2023-01-01 09:30", periods=2, freq="5min")
    mock_target = pd.DataFrame({"Close": [150.0, 151.0]}, index=idx)
    mock_index = pd.DataFrame({"Close": [300.0, 303.0]}, index=idx)
    
    with patch("yfinance.download") as mock_download:
        mock_download.side_effect = [mock_target, mock_index]
        df = fetch_and_align_data("AAPL", "QQQ", days=1)
        
        assert "Close_target" in df.columns
        assert "Log_Relative_Strength" in df.columns
        assert df["Log_Relative_Strength"].isna().sum() == 0
```

**Step 2: Run test to verify it fails**
Run: `pytest tests/test_data.py -v`
Expected: FAIL with ImportError or Function not defined.

**Step 3: Write minimal implementation**
```python
import yfinance as yf
import pandas as pd
import numpy as np

def fetch_and_align_data(target_ticker: str, index_ticker: str, days: int = 60) -> pd.DataFrame:
    target = yf.download(target_ticker, period=f"{days}d", interval="5m")
    benchmark = yf.download(index_ticker, period=f"{days}d", interval="5m")
    
    df = pd.merge(
        target[["Close"]].rename(columns={"Close": "Close_target"}),
        benchmark[["Close"]].rename(columns={"Close": "Close_index"}),
        left_index=True,
        right_index=True,
        how="inner"
    )
    df.fillna(method="ffill", inplace=True)
    df["Log_Relative_Strength"] = np.log(df["Close_target"] / df["Close_index"])
    return df
```

**Step 4: Run test to verify it passes**
Run: `pytest tests/test_data.py -v`
Expected: PASS

**Step 5: Commit**
```bash
git add ml_training/ tests/
git commit -m "feat(data): implement exact timeframe alignment and log relative strength"
```

---

### Task 2: Feature Engineering & Preprocessing

**Files:**
- Modify: `ml_training/data.py`
- Modify: `tests/test_data.py`

**Step 1: Write the failing test**
```python
from ml_training.data import engineer_features

def test_engineer_features():
    idx = pd.date_range("2023-01-01", periods=100, freq="5min")
    df = pd.DataFrame({
        "Close_target": np.linspace(100, 150, 100),
        "Volume": np.random.randint(1000, 5000, 100),
        "Log_Relative_Strength": np.random.randn(100)
    }, index=idx)
    
    processed_df = engineer_features(df)
    
    # Check that raw close was removed and indicators added
    assert "Close_target" not in processed_df.columns
    assert "RSI_14" in processed_df.columns
    assert "Target_Log_Return" in processed_df.columns
    assert processed_df.isna().sum().sum() == 0 # Check NaNs dropped
```

**Step 2: Run test to verify it fails**
Run: `pytest tests/test_data.py::test_engineer_features -v`
Expected: FAIL 

**Step 3: Write minimal implementation**
```python
import pandas_ta as ta

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    # 1. Momentum
    df["RSI_14"] = ta.rsi(df["Close_target"], length=14)
    macd = ta.macd(df["Close_target"], fast=12, slow=26, signal=9)
    df = pd.concat([df, macd], axis=1)
    
    # 2. Volatility
    df["ATR_14"] = ta.atr(high=df["Close_target"], low=df["Close_target"], close=df["Close_target"], length=14) # Pseudo high/low using close
    # More precise logic would require high/low. If unavailable, use std dev. We'll fallback to rolling std.
    df["Rolling_Vol_20"] = df["Close_target"].pct_change().rolling(20).std()
    
    # 3. Volume
    if "Volume" in df.columns:
        df["Volume_SMA_20"] = ta.sma(df["Volume"], length=20)
        
    # 4. Target & Stationarity
    df["Target_Log_Return"] = np.log(df["Close_target"] / df["Close_target"].shift(1))
    
    df.drop(columns=["Close_target", "Close_index"], inplace=True, errors="ignore")
    df.dropna(inplace=True)
    return df
```
*(Adjust ATR in final implementation if High/Low data is passed from yfinance. Assuming Close-only proxy for now per brainstorm specs).*

**Step 4: Run test to verify it passes**
Run: `pytest tests/test_data.py::test_engineer_features -v`
Expected: PASS

**Step 5: Commit**
```bash
git add ml_training/data.py tests/test_data.py
git commit -m "feat(data): implement stationary technical indicators via pandas_ta"
```

---

### Task 3: Dataset Windowing and Scaling

**Files:**
- Modify: `ml_training/data.py`
- Modify: `tests/test_data.py`

**Step 1: Write the failing test**
```python
from ml_training.data import FinancialDataset, scale_data

def test_financial_dataset():
    df = pd.DataFrame({
        "RSI_14": np.random.rand(100),
        "Target_Log_Return": np.random.randn(100)
    })
    
    df_scaled, scalers = scale_data(df, target_col="Target_Log_Return")
    dataset = FinancialDataset(df_scaled, lookback=60, target_col="Target_Log_Return")
    
    assert len(dataset) == 100 - 60
    X, y = dataset[0]
    assert X.shape == (60, df_scaled.shape[1] - 1)
    assert y.shape == (1,)
```

**Step 2: Run test to verify it fails**
Run: `pytest tests/test_data.py::test_financial_dataset -v`
Expected: FAIL 

**Step 3: Write minimal implementation**
```python
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import torch
from torch.utils.data import Dataset
from typing import Tuple, Dict

def scale_data(df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, Dict]:
    df_scaled = df.copy()
    scalers = {"features": MinMaxScaler(), "target": StandardScaler()}
    
    features = [c for c in df.columns if c != target_col]
    df_scaled[features] = scalers["features"].fit_transform(df[features])
    df_scaled[[target_col]] = scalers["target"].fit_transform(df[[target_col]])
    
    return df_scaled, scalers

class FinancialDataset(Dataset):
    def __init__(self, df: pd.DataFrame, lookback: int, target_col: str):
        self.lookback = lookback
        self.target_col = target_col
        
        self.features = df.drop(columns=[target_col]).values
        self.targets = df[target_col].values
        
    def __len__(self):
        return len(self.features) - self.lookback
        
    def __getitem__(self, idx):
        x = self.features[idx: idx + self.lookback]
        # Target is the next candle after the window
        y = self.targets[idx + self.lookback]
        
        return torch.tensor(x, dtype=torch.float32), torch.tensor([y], dtype=torch.float32)
```

**Step 4: Run test to verify it passes**
Run: `pytest tests/test_data.py::test_financial_dataset -v`
Expected: PASS

**Step 5: Commit**
```bash
git add ml_training/data.py tests/test_data.py
git commit -m "feat(data): implement memory-efficient PyTorch dataset and scalers"
```

---

### Task 4: PyTorch Model Architecture

**Files:**
- Create: `ml_training/model.py`
- Create: `tests/test_model.py`

**Step 1: Write the failing test**
```python
import torch
from ml_training.model import TradingLSTM

def test_trading_lstm_forward():
    model = TradingLSTM(input_dim=10, hidden_dim=64, num_layers=2)
    x = torch.randn(32, 60, 10) # Batch Size 32, Sequence 60, Features 10
    out = model(x)
    assert out.shape == (32, 1)
```

**Step 2: Run test to verify it fails**
Run: `pytest tests/test_model.py -v`
Expected: FAIL 

**Step 3: Write minimal implementation**
```python
import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin

class TradingLSTM(nn.Module, PyTorchModelHubMixin):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )
        self.linear = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        # Extract the final hidden state of the sequence
        last_hidden = lstm_out[:, -1, :]
        return self.linear(last_hidden)
```

**Step 4: Run test to verify it passes**
Run: `pytest tests/test_model.py -v`
Expected: PASS

**Step 5: Commit**
```bash
git add ml_training/model.py tests/test_model.py
git commit -m "feat(model): build TradingLSTM architecture with PyTorchModelHubMixin"
```

---

### Task 5: Training Orchestration Script

**Files:**
- Create: `ml_training/train.py`

**Step 1: Write the implementation script directly** (Integration level)
```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import joblib
from ml_training.data import fetch_and_align_data, engineer_features, scale_data, FinancialDataset
from ml_training.model import TradingLSTM
import os

def train_pipeline(target_ticker="AAPL", index_ticker="QQQ", epochs=10):
    print("Fetching data...")
    df = fetch_and_align_data(target_ticker, index_ticker, days=60)
    
    print("Engineering features...")
    df = engineer_features(df)
    
    print("Scaling...")
    df_scaled, scalers = scale_data(df, target_col="Target_Log_Return")
    
    # Train / Test split (80/20 chronological constraint)
    split_idx = int(len(df_scaled) * 0.8)
    train_df = df_scaled.iloc[:split_idx]
    
    dataset = FinancialDataset(train_df, lookback=60, target_col="Target_Log_Return")
    loader = DataLoader(dataset, batch_size=64, shuffle=True) # Shuffle OK over independent overlapping windows in train
    
    input_dim = dataset.features.shape[1]
    model = TradingLSTM(input_dim=input_dim)
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    print("Training...")
    model.train()
    for ep in range(epochs):
        epoch_loss = 0.0
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            out = model(X_batch)
            loss = criterion(out, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"Epoch {ep+1}/{epochs} - Loss: {epoch_loss/len(loader):.6f}")
        
    print("Saving artifacts...")
    os.makedirs("artifacts", exist_ok=True)
    model.save_pretrained("artifacts/TradingLSTM")
    joblib.dump(scalers, "artifacts/scalers.joblib")
    print("Pipeline complete.")

if __name__ == "__main__":
    train_pipeline()
```

**Step 2: Commit**
```bash
git add ml_training/train.py
git commit -m "feat(train): complete end-to-end training orchestrator pipeline"
```
