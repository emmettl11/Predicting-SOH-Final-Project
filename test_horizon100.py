def main():
    from pathlib import Path
    import json
    import csv
    import numpy as np
    import torch
    from torch import nn

    splits = json.loads(Path("dataset_split.json").read_text())
    datasets = {
        "MIT": splits["test"], "XJTU": sorted(Path("datasets/XJTU_features").glob("*.npy")),
        "CALCE": ["datasets/CALCE_features/CX2_4_corrected.npy"]
    }

    output = Path("horizon100_early_life_results")
    output.mkdir(exist_ok=True)
    rows = []

    for window in [25]:
        ck = torch.load(
            f"horizon100_results/cnn_{window}.pth",
            map_location="cpu"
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

        model.load_state_dict(ck["model"])
        model.eval()

        for dataset, paths in datasets.items():
            errors, baseline = [], []

            for path in paths:
                d = np.load(path).copy()

                if len(d) < window+100:
                    continue

                if not np.all(np.diff(d[:window+100,4]) == 1):
                    continue

                actual = d[window+99,0]*100
                anchor = d[window-1,0]*100

                d[:,1:4] = (d[:,1:4]-d[0,1:4])/np.maximum(
                    np.abs(d[0,1:4]),1e-6
                )
                d[:,4] /= 100

                x = torch.tensor(d[:window].T[None],dtype=torch.float32)
                x = (x-ck["mean"])/ck["std"]

                with torch.no_grad():
                    pred = anchor+model(x).item()*100

                errors.append(abs(pred-actual))
                baseline.append(abs(anchor-actual))

            if errors:
                e = np.array(errors)
                result = [
                    dataset,window,e.mean(),
                    np.sqrt(np.mean(e**2)),
                    np.mean(e<=5)*100,
                    np.mean(baseline),len(e)
                ]
                rows.append(result)
                print(result)
            else:
                print(dataset, window, "No valid predictions")

    with (output/"summary.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Dataset","Window","MAE","RMSE",
            "Within_5pp","Baseline_MAE","Batteries"
        ])
        writer.writerows(rows)

if __name__ == "__main__":
    main()




