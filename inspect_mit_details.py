from pathlib import Path
import h5py
import numpy as np

def main():
    path = next(Path("datasets/MIT").glob("*.mat"))

    with h5py.File(path, "r") as file:
        batch = file["batch"]
        summary = file[batch["summary"][0, 0]]
        cycles = file[batch["cycles"][0, 0]]

        for name in ["cycle", "QDischarge"]:
            values = np.asarray(summary[name]).flatten()
            print(name, values.shape, values[:10])

        for name in ["I", "V", "T", "Qd"]:
            refs = np.asarray(cycles[name]).flatten()
            values = np.asarray(file[refs[1]]).flatten()

            print(name, "Cycle count:", len(refs))
            print("Samples:", len(values))
            print("Minimum:", np.min(values))
            print("Maximum:", np.max(values))
            print("First 10:", values[:10])

if __name__ == "__main__":
    main()
