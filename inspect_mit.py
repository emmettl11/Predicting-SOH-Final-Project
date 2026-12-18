from pathlib import Path
import h5py

def main():
    path = next(Path("datasets/MIT").glob("*.mat"))

    with h5py.File(path, "r") as file:
        batch = file["batch"]

        print("Battery count:", batch["summary"].size)
        print("Batch fields:", list(batch.keys()))

        summary = file[batch["summary"][0, 0]]
        print("Summary fields:", list(summary.keys()))

        cycles = file[batch["cycles"][0, 0]]
        print("Cycle fields:", list(cycles.keys()))

if __name__ == "__main__":
    main()
