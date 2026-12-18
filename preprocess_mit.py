from pathlib import Path
import h5py
import numpy as np

def main():
    path = next(Path("datasets/MIT").glob("*.mat"))
    output = Path("datasets/MIT_features")
    output.mkdir(exist_ok=True)

    with h5py.File(path, "r") as file:
        batch = file["batch"]

        for b in range(batch["summary"].size):
            summary = file[batch["summary"][b, 0]]
            cycles = file[batch["cycles"][b, 0]]

            capacity = np.asarray(
                summary["QDischarge"]
            ).flatten()

            refs = {
                key: np.asarray(cycles[key]).flatten()
                for key in ["I", "V", "T"]
            }

            rows = []

            count = min(
                len(capacity),
                *[len(r) for r in refs.values()]
            )

            for i in range(count):
                if not np.isfinite(capacity[i]) or capacity[i] <= 0:
                    continue

                current, voltage, temp = [
                    np.asarray(file[refs[key][i]]).flatten()
                    for key in ["I", "V", "T"]
                ]

                if not len(current) == len(voltage) == len(temp):
                    continue

                mask = (
                    (current < -0.1)
                    & np.isfinite(current)
                    & np.isfinite(voltage)
                    & np.isfinite(temp)
                )

                if not np.any(mask):
                    continue

                rows.append([
                    capacity[i],
                    voltage[mask].mean(),
                    current[mask].mean(),
                    temp[mask].mean(),
                    i + 1
                ])

            features = np.asarray(rows, dtype=np.float32)

            if len(features) < 35:
                print(f"Battery {b+1}: insufficient data")
                continue

            features[:, 0] /= features[0, 0]

            features[:, 4] -= features[0, 4] - 1

            np.save(
                output / f"MIT_{b+1:02d}.npy",
                features
            )

            gaps = np.sum(np.diff(features[:, 4]) != 1)

            print(
                f"Battery {b+1}: {features.shape}, "
                f"Cycle gaps: {gaps}",
                flush=True
            )

    print("MIT preprocessing complete.")

if __name__ == "__main__":
    main()
