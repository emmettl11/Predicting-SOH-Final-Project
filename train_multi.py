
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy.io import loadmat
from torch import nn

def load_soh(file_path):
    battery = loadmat(file_path, simplify_cells=True)
    cycles = battery[file_path.stem]["cycle"]

    capacities = [
        float(np.asarray(c["data"]["Capacity"]).item())
        for c in cycles
        if c["type"] == "discharge"
    ]

    capacities = np.asarray(capacities, dtype=np.float32)
    return capacities / capacities[0]


def create_sequences(soh, window=25, horizon=10):
    inputs = []
    targets = []
    target_cycles = []

    for start in range(len(soh) - window - horizon + 1):
        end = start + window
        inputs.append(soh[start:end])
        targets.append(soh[end + horizon - 1])
        target_cycles.append(end + horizon)

    return (
        np.asarray(inputs, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        np.asarray(target_cycles),
    )


class BatteryCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    folder = Path(__file__).resolve().parent
    soh = load_soh(folder / "B0005.mat")

    x, y, cycles = create_sequences(soh)

    # Chronological split: later targets are held out.
    split = int(len(x) * 0.8)

    x_train = torch.tensor(x[:split]).unsqueeze(1)
    y_train = torch.tensor(y[:split])

    x_test = torch.tensor(x[split:]).unsqueeze(1)
    y_test = torch.tensor(y[split:])

    model = BatteryCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    losses = []

    for epoch in range(500):
        model.train()
        optimizer.zero_grad()

        predictions = model(x_train)
        loss = loss_fn(predictions, y_train)

        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if (epoch + 1) % 100 == 0:
            print(
                f"Epoch {epoch + 1}/500 "
                f"- Training Loss: {loss.item():.6f}"
            )

    model.eval()

    with torch.no_grad():
        predicted = model(x_test).numpy()
        actual = y_test.numpy()

    mae = np.mean(np.abs(predicted - actual)) * 100
    rmse = np.sqrt(np.mean((predicted - actual) ** 2)) * 100

    print("\nTraining complete!")
    print("Training samples:", len(x_train))
    print("Testing samples:", len(x_test))
    print(f"Test MAE: {mae:.2f} SOH percentage points")
    print(f"Test RMSE: {rmse:.2f} SOH percentage points")

    plt.figure(figsize=(9, 5))
    plt.plot(cycles[split:], actual * 100,
             label="Actual SOH", marker="o")
    plt.plot(cycles[split:], predicted * 100,
             label="Predicted SOH", marker="x")

    plt.xlabel("Discharge Cycle Number")
    plt.ylabel("State of Health (%)")
    plt.title("1D-CNN: Predicted vs Actual Future SOH")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(folder / "cnn_predictions.png", dpi=300)

    plt.figure(figsize=(9, 5))
    plt.plot(losses)
    plt.xlabel("Epoch")
    plt.ylabel("Training MSE Loss")
    plt.title("1D-CNN Training Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(folder / "cnn_training_loss.png", dpi=300)

    torch.save(model.state_dict(), folder / "battery_cnn.pth")

    plt.show()


if __name__ == "__main__":
    main()

