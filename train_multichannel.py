from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt


class MultiChannelCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv1d(5, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


def create_sequences(features, mean, std,
                     window=25, horizon=10):

    normalized = (features - mean) / std

    x, y, cycles = [], [], []

    for start in range(len(features)-window-horizon+1):
        end = start + window
        x.append(normalized[start:end].T)
        y.append(features[end+horizon-1, 0])
        cycles.append(end+horizon)

    return (
        np.asarray(x, dtype=np.float32),
        np.asarray(y, dtype=np.float32),
        np.asarray(cycles)
    )


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)

    folder = Path("datasets/NASA_features")
    results = Path("multichannel_results")
    results.mkdir(exist_ok=True)

    training = [
        np.load(folder / f"{name}.npy")
        for name in ["B0005", "B0006", "B0007"]
    ]

    combined = np.concatenate(training)

    mean = combined.mean(axis=0)
    std = combined.std(axis=0)
    std[std < 1e-8] = 1

    sequences = [
        create_sequences(battery, mean, std)
        for battery in training
    ]

    x_train = torch.tensor(
        np.concatenate([s[0] for s in sequences])
    )

    y_train = torch.tensor(
        np.concatenate([s[1] for s in sequences])
    )

    test = np.load(folder / "B0018.npy")

    x, actual, cycles = create_sequences(
        test, mean, std
    )

    x_test = torch.tensor(x)

    model = MultiChannelCNN()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    loss_fn = nn.MSELoss()
    losses = []

    print("Training shape:", x_train.shape)
    print("Testing shape:", x_test.shape)

    for epoch in range(500):
        model.train()
        optimizer.zero_grad()

        prediction = model(x_train)
        loss = loss_fn(prediction, y_train)

        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if (epoch + 1) % 100 == 0:
            print(
                f"Epoch {epoch+1}/500 "
                f"- Loss: {loss.item():.6f}"
            )

    model.eval()

    with torch.no_grad():
        predicted = model(x_test).numpy()

    mae = np.mean(
        np.abs(predicted-actual)
    ) * 100

    rmse = np.sqrt(
        np.mean((predicted-actual)**2)
    ) * 100

    persistence = test[24:24+len(actual), 0]

    baseline_mae = np.mean(
        np.abs(persistence-actual)
    ) * 100

    baseline_rmse = np.sqrt(
        np.mean((persistence-actual)**2)
    ) * 100

    print("\nMULTI-CHANNEL RESULTS")
    print(f"CNN MAE: {mae:.3f}")
    print(f"CNN RMSE: {rmse:.3f}")
    print(f"Persistence MAE: {baseline_mae:.3f}")
    print(f"Persistence RMSE: {baseline_rmse:.3f}")

    plt.figure(figsize=(10, 5))
    plt.plot(cycles, actual*100, label="Actual SOH")
    plt.plot(cycles, predicted*100, label="CNN Prediction")
    plt.plot(cycles, persistence*100,
             "--", label="Persistence")
    plt.xlabel("Discharge Cycle")
    plt.ylabel("SOH (%)")
    plt.title("Multi-Channel CNN - B0018")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(results / "predictions.png", dpi=300)
    plt.close()

    plt.figure()
    plt.plot(losses)
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Multi-Channel Training Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(results / "training_loss.png", dpi=300)
    plt.close()

    torch.save(
        model.state_dict(),
        results / "multichannel_cnn.pth"
    )

    np.savez(
        results / "normalization.npz",
        mean=mean, std=std
    )


if __name__ == "__main__":
    main()
