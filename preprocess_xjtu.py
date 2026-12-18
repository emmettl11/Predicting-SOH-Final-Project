from pathlib import Path
from scipy.io import loadmat
import numpy as np

def main():
    root = Path("datasets/XJTU/Battery Dataset")
    output = Path("datasets/XJTU_features")
    output.mkdir(parents=True, exist_ok=True)

    for batch in (1, 2):
        expected = f"{batch + 1}C charge and 1C discharge"

        for path in sorted((root / f"Batch-{batch}").glob("*.mat")):
            data = loadmat(path, simplify_cells=True)
            capacities = data["summary"]["discharge_capacity_Ah"]
            rows = []

            for i, cycle in enumerate(data["data"]):
                if str(cycle["description"]) != expected:
                    continue

                v = np.asarray(cycle["voltage_V"])
                a = np.asarray(cycle["current_A"])
                t = np.asarray(cycle["temperature_C"])
                mask = (a < -0.1) & np.isfinite(v) & np.isfinite(a) & np.isfinite(t)

                if not mask.any() or not np.isfinite(capacities[i]) or capacities[i] <= 0:
                    continue

                rows.append([capacities[i], v[mask].mean(),
                             a[mask].mean(), t[mask].mean(), i])

            if not rows:
                print(f"Skipped: {path.name}", flush=True)
                continue

            features = np.asarray(rows, dtype=np.float32)
            features[:, 0] /= features[0, 0]
            features[:, 4] -= features[0, 4] - 1

            name = f"Batch{batch}_{path.stem}"
            np.save(output / f"{name}.npy", features)
            print(f"{name}: {len(features)} cycles, final SOH = {features[-1,0]*100:.2f}%", flush=True)

if __name__ == "__main__":
    main()
