from pathlib import Path
import numpy as np
import json

def main():
    nasa = sorted(Path("datasets/NASA_features").glob("*.npy"))
    mit = sorted(Path("datasets/MIT_features").glob("*.npy"))

    rng = np.random.default_rng(42)
    rng.shuffle(mit)

    splits = {
        "train": [str(p) for p in nasa + mit[:32]],
        "validation": [str(p) for p in mit[32:39]],
        "test": [str(p) for p in mit[39:46]]
    }

    Path("dataset_split.json").write_text(
        json.dumps(splits, indent=4)
    )

    for name, files in splits.items():
        print(f"{name}: {len(files)} batteries")

if __name__ == "__main__":
    main()
