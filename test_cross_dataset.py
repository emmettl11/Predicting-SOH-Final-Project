from pathlib import Path
import numpy as np
import torch
import csv
from train_residual import train_model

def main():
    torch.set_num_threads(2)

    nasa = [
        np.load(p) for p in sorted(
            Path("datasets/NASA_features").glob("*.npy")
        )
    ]

    mit = [
        (p.stem, np.load(p)) for p in sorted(
            Path("datasets/MIT_features").glob("*.npy")
        )
    ]

    experiments = [
        ("SOH only", [0]),
        ("SOH + Temperature", [0, 3]),
        ("All features", [0, 1, 2, 3, 4])
    ]

    output = Path("cross_dataset_results")
    output.mkdir(exist_ok=True)
    rows = []

    for name, channels in experiments:
        print(f"\nTesting {name}", flush=True)
        scores = []

        for battery, data in mit:
            mae, rmse = train_model(nasa, data, channels)
            scores.append([mae, rmse])
            rows.append([name, battery, mae, rmse])

            print(
                f"{battery}: MAE={mae:.3f}, "
                f"RMSE={rmse:.3f}",
                flush=True
            )

        mae, rmse = np.mean(scores, axis=0)

        print(f"AVERAGE MAE: {mae:.3f}")
        print(f"AVERAGE RMSE: {rmse:.3f}")

    with open(output / "NASA_to_MIT.csv",
              "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Model", "Battery", "MAE", "RMSE"])
        writer.writerows(rows)

if __name__ == "__main__":
    main()
