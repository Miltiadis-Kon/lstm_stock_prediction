import yfinance as yf
import numpy as np
from sklearn.preprocessing import MinMaxScaler


def load_stock_data(ticker, start, end):
    df = yf.download(ticker, start=start, end=end, interval="1d")[["Close"]]
    df.dropna(inplace=True)
    df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
    return df


def scale_data(df):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df.values)
    return scaled, scaler


def create_sequences(data, seq_length=50):
    x, y = [], []
    for i in range(len(data) - seq_length):
        x.append(data[i : i + seq_length])
        y.append(data[i + seq_length])
    return np.array(x), np.array(y)