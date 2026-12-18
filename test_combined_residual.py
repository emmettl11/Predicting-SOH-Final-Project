from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from train_combined_residual import prepare

def main():
    splits = json.loads(
        Path("dataset_split.json").read_text()
    )

    output = Path("combined_test_results")
    output.mkdir(exist_ok=True)

    checkpoint = torch.load(
        "combined_results/combined_cnn.pth",
        map_location="cpu"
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

    model.load_state_dict(checkpoint["model"])
    model.eval()

    results = []

    for path in splits["test"]:
        x, y, anchor, weights = prepare([path])

        x = (
            x - checkpoint["mean"]
        ) / checkpoint["std"]

        with torch.no_grad():
            predicted = (
                model(x).squeeze(-1) + anchor
            ).numpy()*100

        actual = (y + anchor).numpy()*100
        persistence = anchor.numpy()*100

        error = predicted - actual

        mae = np.mean(np.abs(error))
        rmse = np.sqrt(np.mean(error**2))
        within5 = np.mean(np.abs(error) <= 5)*100

        baseline = np.mean(
            np.abs(persistence-actual)
        )

        name = Path(path).stem

        results.append([
            mae, rmse, within5, baseline
        ])

        print(
            f"{name}: MAE={mae:.3f}, "
            f"RMSE={rmse:.3f}, "
            f"Within 5 points={within5:.2f}%, "
            f"Persistence MAE={baseline:.3f}"
        )

        cycles = np.arange(35, 35+len(actual))

        plt.figure(figsize=(10, 5))
        plt.plot(cycles, actual, label="Actual SOH")
        plt.plot(cycles, predicted, label="CNN")
        plt.plot(cycles, persistence,
                 label="Persistence", alpha=0.6)
        plt.xlabel("Cycle Number")
        plt.ylabel("SOH (%)")
        plt.title(name)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output / f"{name}.png")
        plt.close()

    averages = np.mean(results, axis=0)

    print("\nFINAL TEST RESULTS")
    print(f"Average MAE: {averages[0]:.3f}")
    print(f"Average RMSE: {averages[1]:.3f}")
    print(f"Within 5 points: {averages[2]:.2f}%")
    print(f"Persistence MAE: {averages[3]:.3f}")

    np.savetxt(
        output / "test_metrics.csv",
        results,
        delimiter=",",
        header="MAE,RMSE,Within5,Persistence_MAE",
        comments=""
    )

if __name__ == "__main__":
    main()
