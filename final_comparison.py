def main():
    from pathlib import Path
    import csv
    import matplotlib.pyplot as plt

    output = Path("final_comparison_results")
    output.mkdir(exist_ok=True)

    experiments = [
        ("Rolling Window", [
            "full_history_test_results/summary.csv",
            "xjtu_test_results/summary.csv"
        ]),
        ("Early Life", [
            "full_history_early_life_results/summary.csv",
            "xjtu_early_life_results/summary.csv"
        ])
    ]

    for title, files in experiments:
        rows = []

        for file in files:
            with open(file, newline="") as f:
                rows.extend(csv.DictReader(f))

        plt.figure(figsize=(10,6))

        for dataset in ["MIT", "CALCE", "XJTU"]:
            selected = sorted(
                [r for r in rows if r["Dataset"] == dataset],
                key=lambda r: int(r["Window"])
            )

            windows = [int(r["Window"]) for r in selected]
            mae = [float(r["MAE"]) for r in selected]
            baseline = [float(r["Baseline_MAE"]) for r in selected]

            line, = plt.plot(windows, mae, marker="o",
                             label=f"{dataset} CNN")

            plt.plot(windows, baseline, linestyle="--",
                     color=line.get_color(),
                     label=f"{dataset} Persistence")

        plt.xticks([25,50,75,100])
        plt.xlabel("Input Window (Cycles)")
        plt.ylabel("MAE (SOH Percentage Points)")
        plt.title(f"{title} Prediction Comparison")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(output / f"{title.replace(' ','_')}.png",
                    dpi=300)
        plt.close()

    print("Both comparison graphs saved.")

if __name__ == "__main__":
    main()
