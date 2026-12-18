from pathlib import Path
from scipy.io import loadmat
import numpy as np


def load_features(path):
    battery = loadmat(path, simplify_cells=True)
    rows = []

    for cycle in battery[path.stem]["cycle"]:
        if cycle["type"] != "discharge":
            continue

        data = cycle["data"]

        rows.append([
            float(data["Capacity"]),
            np.mean(data["Voltage_measured"]),
            np.mean(data["Current_measured"]),
            np.mean(data["Temperature_measured"]),
            len(rows) + 1
        ])

    features = np.asarray(rows, dtype=np.float32)
    features[:, 0] /= features[0, 0]

    if not np.all(np.isfinite(features)):
        raise ValueError(f"Invalid measurements: {path.name}")

    return features


def main():
    folder = Path("datasets/NASA")
    output = Path("datasets/NASA_features")
    output.mkdir(exist_ok=True)

    for path in sorted(folder.glob("*.mat")):
        features = load_features(path)

        np.save(output / f"{path.stem}.npy", features)

        print(path.stem, features.shape)
        print("First cycle:", features[0])
        print("Last cycle:", features[-1])


if __name__ == "__main__":
    main()
