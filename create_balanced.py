from pathlib import Path

def main():
    code = Path("train_windows.py").read_text()

    code = code.replace(
        "    for path in paths:",
        """    counts = {}
    for path in paths:
        dataset = Path(path).parent.name
        counts[dataset] = counts.get(dataset, 0) + 1

    for path in paths:
        dataset = Path(path).parent.name"""
    )

    code = code.replace(
        "weights.append(1/count)",
        "weights.append(1/(count*counts[dataset]))"
    )

    code = code.replace(
        """    mean = x.mean(dim=(0,2), keepdim=True)
    std = x.std(dim=(0,2), keepdim=True).clamp_min(1e-6)""",
        """    nw = w.reshape(-1,1,1)
    total = w.sum()*x.shape[2]
    mean = (x*nw).sum(dim=(0,2), keepdim=True)/total
    variance = ((x-mean)**2*nw).sum(dim=(0,2), keepdim=True)/total
    std = variance.sqrt().clamp_min(1e-6)"""
    )

    code = code.replace(
        'Path("window_results")',
        'Path("balanced_window_results")'
    )

    Path("train_windows_balanced.py").write_text(code)
    print("Balanced training script created.")

if __name__ == "__main__":
    main()
