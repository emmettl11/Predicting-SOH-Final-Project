from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

def prepare(paths):
    samples, targets, anchors, weights = [], [], [], []

    for path in paths:
        data = np.load(path).copy()
        soh = data[:, 0].copy()

        data[:, 1:4] = (
            data[:, 1:4] - data[0, 1:4]
        ) / np.maximum(np.abs(data[0, 1:4]), 1e-6)

        data[:, 4] /= 100

        count = len(data) - 34

        for i in range(count):
            samples.append(data[i:i+25].T)
            targets.append(soh[i+34] - soh[i+24])
            anchors.append(soh[i+24])
            weights.append(1 / count)

    return tuple(
        torch.tensor(np.asarray(a), dtype=torch.float32)
        for a in [samples, targets, anchors, weights]
    )

def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)

    splits = json.loads(
        Path("dataset_split.json").read_text()
    )

    x, y, anchor, weights = prepare(splits["train"])
    xv, yv, av, wv = prepare(splits["validation"])

    mean = x.mean(dim=(0, 2), keepdim=True)
    std = x.std(dim=(0, 2), keepdim=True).clamp_min(1e-6)

    x = (x - mean) / std
    xv = (xv - mean) / std

    weights = weights / weights.mean()

    loader = DataLoader(
        TensorDataset(x, y, weights),
        batch_size=256,
        shuffle=True
    )

    model = nn.Sequential(
        nn.Conv1d(5, 16, 3, padding=1),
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

    output = Path("combined_results")
    output.mkdir(exist_ok=True)

    best = float("inf")
    patience = 0

    print("Training windows:", len(x))
    print("Validation windows:", len(xv))

    for epoch in range(500):
        model.train()

        for xb, yb, wb in loader:
            optimizer.zero_grad()
            prediction = model(xb).squeeze(-1)
            loss = (wb * (prediction-yb)**2).mean()
            loss.backward()
            optimizer.step()

        model.eval()

        with torch.no_grad():
            error = model(xv).squeeze(-1) - yv
            mae = (
                (error.abs()*wv).sum()/wv.sum()
            ).item()*100

        if mae < best:
            best = mae
            patience = 0

            torch.save({
                "model": model.state_dict(),
                "mean": mean,
                "std": std
            }, output / "combined_cnn.pth")
        else:
            patience += 1

        if (epoch+1) % 10 == 0:
            print(
                f"Epoch {epoch+1}: "
                f"Validation MAE={mae:.3f}",
                flush=True
            )

        if patience >= 30:
            print("Early stopping at epoch", epoch+1)
            break

    print("Best validation MAE:", round(best, 3))

    baseline = (
        (yv.abs()*wv).sum()/wv.sum()
    ).item()*100

    print("Persistence MAE:", round(baseline, 3))

if __name__ == "__main__":
    main()
