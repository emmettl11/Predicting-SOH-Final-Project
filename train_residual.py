from pathlib import Path
import numpy as np
import torch
from torch import nn
import csv


def train_model(training, test, channels):
    torch.manual_seed(42)

    combined = np.concatenate(training)[:, channels]
    mean = combined.mean(axis=0)
    std = combined.std(axis=0)
    std[std < 1e-8] = 1

    def sequences(data):
        normalized = (data[:, channels] - mean) / std
        x, y = [], []

        for i in range(len(data) - 34):
            x.append(normalized[i:i+25].T)
            y.append(data[i+34, 0] - data[i+24, 0])

        return (
            np.asarray(x, dtype=np.float32),
            np.asarray(y, dtype=np.float32)
        )

    samples = [sequences(b) for b in training]

    x_train = torch.tensor(
        np.concatenate([s[0] for s in samples])
    )

    y_train = torch.tensor(
        np.concatenate([s[1] for s in samples])
    )

    x_test, actual = sequences(test)

    model = nn.Sequential(
        nn.Conv1d(len(channels), 16, 3, padding=1),
        nn.ReLU(),
        nn.Conv1d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(32, 1)
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    loss_fn = nn.MSELoss()

    for epoch in range(500):
        optimizer.zero_grad()
        prediction = model(x_train).squeeze(-1)
        loss = loss_fn(prediction, y_train)
        loss.backward()
        optimizer.step()

    model.eval()

    with torch.no_grad():
        predicted = model(
            torch.tensor(x_test)
        ).squeeze(-1).numpy()

    last_soh = test[24:24+len(actual), 0]
    predicted = predicted + last_soh
    actual = actual + last_soh

    persistence_mae = np.mean(np.abs(last_soh-actual))*100
    persistence_rmse = np.sqrt(np.mean((last_soh-actual)**2))*100

    print(f"Persistence MAE: {persistence_mae:.3f}")
    print(f"Persistence RMSE: {persistence_rmse:.3f}")

    mae = np.mean(np.abs(predicted-actual))*100
    rmse = np.sqrt(np.mean((predicted-actual)**2))*100

    return mae, rmse


def main():
    torch.set_num_threads(2)

    folder = Path("datasets/NASA_features")
    output = Path("residual_results")
    output.mkdir(exist_ok=True)

    batteries = [
        np.load(folder / f"{name}.npy")
        for name in ["B0005", "B0006", "B0007"]
    ]

    experiments = [
        ("SOH only", [0]),
        ("SOH + Voltage", [0, 1]),
        ("SOH + Current", [0, 2]),
        ("SOH + Temperature", [0, 3]),
        ("SOH + Cycle", [0, 4]),
        ("All features", [0, 1, 2, 3, 4])
    ]

    rows = []

    for name, channels in experiments:
        print(f"\nTesting {name}", flush=True)
        scores = []

        for i in range(len(batteries)):
            training = [
                b for j, b in enumerate(batteries)
                if j != i
            ]

            mae, rmse = train_model(
                training, batteries[i], channels
            )

            scores.append([mae, rmse])

            print(
                f"Validation fold {i+1}: "
                f"MAE={mae:.3f}, RMSE={rmse:.3f}",
                flush=True
            )

        mae, rmse = np.mean(scores, axis=0)
        rows.append([name, mae, rmse])

        print(f"Average MAE: {mae:.3f}")
        print(f"Average RMSE: {rmse:.3f}")

    with open(output / "comparison.csv",
              "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Model", "MAE", "RMSE"])
        writer.writerows(rows)

    print("\nFINAL COMPARISON")

    for name, mae, rmse in sorted(
        rows, key=lambda r: r[1]
    ):
        print(f"{name}: MAE={mae:.3f}, RMSE={rmse:.3f}")


if __name__ == "__main__":
    main()
