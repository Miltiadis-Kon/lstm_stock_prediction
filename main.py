import torch
from models.lstm import StockLSTM
from src.data_loader import create_sequences, load_stock_data, scale_data
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn


def load_data(start: str = "2022-01-01", end: str = "2026-04-02"):
    # 1. Load stock data
    df = load_stock_data("MDB", start=start, end=end)
    df.reset_index(inplace=True)

    # 2. Scale the "Close" data
    scaled_data, scaler = scale_data(df[["Close"]])
    df["ScaledClose"] = scaled_data

    # 3. Create input sequences for the model
    X_np, y_np = create_sequences(scaled_data, seq_length=50)

    # 4. Convert to PyTorch tensors
    X_tensor = torch.tensor(X_np, dtype=torch.float32)
    y_tensor = torch.tensor(y_np, dtype=torch.float32)

    # 5. Setup DataLoader
    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    # 6. Define model, loss, optimizer
    model = StockLSTM(input_size=1, hidden_size=64, num_layers=2)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # 7. Train the model
    loss_history = []
    for epoch in range(10):
        epoch_loss = 0.0
        for X_batch, y_batch in loader:
            output = model(X_batch)
            loss = loss_fn(output, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(loader)
        loss_history.append(avg_loss)

    # 8. Predict the next price
    with torch.no_grad():
        last_seq = torch.tensor(scaled_data[-50:], dtype=torch.float32).unsqueeze(0)
        predicted = model(last_seq).numpy()
        predicted_price = scaler.inverse_transform(predicted)[0][0]

    return {
        "loss_history": [float(l) for l in loss_history],
        "predicted_next_price": float(predicted_price),
    }

    # return df.to_dict(orient="records")


if __name__ == "__main__":
    print(load_data())


