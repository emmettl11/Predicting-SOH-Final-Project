from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

def prepare(paths, window):
    samples, targets, weights = [], [], []

    counts = {}
    for path in paths:
        dataset = Path(path).parent.name
        counts[dataset] = counts.get(dataset, 0) + 1

    for path in paths:
        dataset = Path(path).parent.name
        data = np.load(path).copy()
        soh = data[:, 0].copy()

        data[:, 1:4] = (
            data[:, 1:4] - data[0, 1:4]
        ) / np.maximum(np.abs(data[0, 1:4]), 1e-6)

        data[:, 4] /= 100
        count = len(data) - window - 9

        for end in range(window, len(data)-9):
            samples.append(data[end-window:end].T)
            targets.append(soh[end+9]-soh[end-1])
            weights.append(1/(count*counts[dataset]))

    return tuple(
        torch.tensor(np.asarray(a), dtype=torch.float32)
        for a in [samples, targets, weights]
    )

def train(window, splits, output):
    torch.manual_seed(42)

    x, y, w = prepare(splits["train"], window)
    xv, yv, wv = prepare(splits["validation"], window)

    nw = w.reshape(-1,1,1)
    total = w.sum()*x.shape[2]
    mean = (x*nw).sum(dim=(0,2), keepdim=True)/total
    variance = ((x-mean)**2*nw).sum(dim=(0,2), keepdim=True)/total
    std = variance.sqrt().clamp_min(1e-6)

    x = (x-mean)/std
    xv = (xv-mean)/std
    w = w/w.mean()

    loader = DataLoader(
        TensorDataset(x,y,w),
        batch_size=256,
        shuffle=True
    )

    model = nn.Sequential(
        nn.Conv1d(5,16,3,padding=1),
        nn.ReLU(),
        nn.Conv1d(16,32,3,padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(32,1)
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    best = float("inf")
    patience = 0

    for epoch in range(500):
        model.train()

        for xb,yb,wb in loader:
            optimizer.zero_grad()
            prediction = model(xb).squeeze(-1)
            loss = (wb*(prediction-yb)**2).mean()
            loss.backward()
            optimizer.step()

        model.eval()

        with torch.no_grad():
            error = model(xv).squeeze(-1)-yv
            mae = ((error.abs()*wv).sum()/wv.sum()).item()*100

        if mae < best:
            best = mae
            patience = 0
            torch.save({
                "model": model.state_dict(),
                "mean": mean,
                "std": std,
                "window": window
            }, output/f"cnn_{window}.pth")
        else:
            patience += 1

        if (epoch+1)%10 == 0:
            print(f"Window {window}, Epoch {epoch+1}: MAE={mae:.3f}", flush=True)

        if patience >= 30:
            break

    print(f"Window {window}: Best validation MAE={best:.3f}", flush=True)
    return best

def main():
    torch.set_num_threads(2)

    splits = json.loads(
        Path("dataset_split.json").read_text()
    )

    output = Path("full_history_results")
    output.mkdir(exist_ok=True)

    results = []

    for window in [25,50,75,100]:
        print(f"\nTraining {window}-cycle model", flush=True)
        results.append([window, train(window,splits,output)])

    np.savetxt(
        output/"validation_comparison.csv",
        results,
        delimiter=",",
        header="Window,Validation_MAE",
        comments=""
    )

    print("\nFINAL VALIDATION RESULTS")
    for window, mae in results:
        print(f"{window} cycles: MAE={mae:.3f}")

if __name__ == "__main__":
    main()
