from pathlib import Path
import json
import csv
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt

def evaluate(path, window, checkpoint):
    data = np.load(path).copy()
    soh = data[:, 0].copy()
    cycles = data[:, 4].copy()

    data[:, 1:4] = (
        data[:, 1:4] - data[0, 1:4]
    ) / np.maximum(np.abs(data[0, 1:4]), 1e-6)

    data[:, 4] /= 100

    samples, actual, anchors = [], [], []

    for end in range(100, len(data)-9):
        if not np.all(np.diff(cycles[end-100:end+10]) == 1):
            continue

        samples.append(data[end-window:end].T)
        actual.append(soh[end+9]*100)
        anchors.append(soh[end-1]*100)

    x = torch.tensor(np.asarray(samples), dtype=torch.float32)
    x = (x-checkpoint["mean"])/checkpoint["std"]

    model = nn.Sequential(
        nn.Conv1d(5,16,3,padding=1),
        nn.ReLU(),
        nn.Conv1d(16,32,3,padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(32,1)
    )

    model.load_state_dict(checkpoint["model"])
    model.eval()

    actual = np.asarray(actual)
    anchors = np.asarray(anchors)

    with torch.no_grad():
        predicted = anchors + model(x).squeeze(-1).numpy()*100

    error = predicted-actual
    baseline = anchors-actual

    return [
        np.mean(np.abs(error)),
        np.sqrt(np.mean(error**2)),
        np.mean(np.abs(error)<=5)*100,
        np.mean(np.abs(baseline)),
        np.sqrt(np.mean(baseline**2)),
        len(actual)
    ]

def main():
    torch.set_num_threads(2)

    splits = json.loads(Path("dataset_split.json").read_text())

    datasets = {
        "MIT": splits["test"],
        "CALCE": ["datasets/CALCE_features/CX2_4_corrected.npy"]
    }

    output = Path("full_history_test_results")
    output.mkdir(exist_ok=True)

    rows = []
    summaries = []

    for window in [25,50,75,100]:
        checkpoint = torch.load(
            f"full_history_results/cnn_{window}.pth",
            map_location="cpu"
        )

        for dataset, paths in datasets.items():
            metrics = []

            for path in paths:
                result = evaluate(path, window, checkpoint)
                metrics.append(result)
                rows.append([
                    dataset, window, Path(path).stem, *result
                ])

            avg = np.mean(metrics, axis=0)

            summaries.append([dataset, window, *avg[:5]])

            print(
                f"{dataset} | {window} cycles | "
                f"MAE={avg[0]:.3f} | "
                f"RMSE={avg[1]:.3f} | "
                f"Within 5pp={avg[2]:.2f}% | "
                f"Baseline MAE={avg[3]:.3f}",
                flush=True
            )

    with (output/"detailed_results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Dataset","Window","Battery","MAE","RMSE",
            "Within_5pp","Baseline_MAE","Baseline_RMSE","Windows"
        ])
        writer.writerows(rows)

    with (output/"summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Dataset","Window","MAE","RMSE",
            "Within_5pp","Baseline_MAE","Baseline_RMSE"
        ])
        writer.writerows(summaries)

    for dataset in datasets:
        selected = [r for r in summaries if r[0]==dataset]

        plt.figure(figsize=(8,5))
        plt.plot(
            [r[1] for r in selected],
            [r[2] for r in selected],
            marker="o", label="CNN"
        )
        plt.plot(
            [r[1] for r in selected],
            [r[5] for r in selected],
            linestyle="--", label="Persistence"
        )
        plt.xticks([25,50,75,100])
        plt.xlabel("Input Window (Cycles)")
        plt.ylabel("MAE (Percentage Points)")
        plt.title(f"{dataset}: Window Length Comparison")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(output/f"{dataset}_comparison.png")
        plt.close()

if __name__ == "__main__":
    main()

