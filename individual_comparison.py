def main():
    from pathlib import Path
    import csv
    import matplotlib.pyplot as plt

    output = Path("final_comparison_results")
    output.mkdir(exist_ok=True)

    rows = []
    for file in [
        "full_history_early_life_results/summary.csv",
        "xjtu_early_life_results/summary.csv"
    ]:
        with open(file, newline="") as f:
            rows.extend(csv.DictReader(f))

    for dataset in ["MIT", "CALCE", "XJTU"]:
        selected = sorted(
            [r for r in rows if r["Dataset"] == dataset],
            key=lambda r: int(r["Window"])
        )

        windows = [int(r["Window"]) for r in selected]
        cnn = [float(r["MAE"]) for r in selected]
        baseline = [float(r["Baseline_MAE"]) for r in selected]

        fig, ax = plt.subplots(figsize=(9, 5))
        x = list(range(len(windows)))

        a = ax.bar([i-0.18 for i in x], cnn,
                   width=0.36, label="CNN")
        b = ax.bar([i+0.18 for i in x], baseline,
                   width=0.36, label="Persistence")

        ax.bar_label(a, fmt="%.3f", padding=3)
        ax.bar_label(b, fmt="%.3f", padding=3)

        ax.set_xticks(x, windows)
        ax.set_xlabel("Initial Input Cycles")
        ax.set_ylabel("MAE (SOH Percentage Points)")
        ax.set_title(f"{dataset}: Early-Life Prediction")
        ax.set_ylim(0, max(cnn + baseline)*1.3)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        fig.tight_layout()
        fig.savefig(output/f"{dataset}_Early_Life.png", dpi=300)
        plt.close(fig)

        print(f"Saved {dataset} graph")

if __name__ == "__main__":
    main()
