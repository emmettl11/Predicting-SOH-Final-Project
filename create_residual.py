from pathlib import Path

def main():
    code = Path("train_ablation.py").read_text()

    code = code.replace(
        "y.append(data[i+34, 0])",
        "y.append(data[i+34, 0] - data[i+24, 0])"
    )

    code = code.replace(
        "mae = np.mean(np.abs(predicted-actual))*100",
        """last_soh = test[24:24+len(actual), 0]
    predicted = predicted + last_soh
    actual = actual + last_soh

    persistence_mae = np.mean(np.abs(last_soh-actual))*100
    persistence_rmse = np.sqrt(np.mean((last_soh-actual)**2))*100

    print(f"Persistence MAE: {persistence_mae:.3f}")
    print(f"Persistence RMSE: {persistence_rmse:.3f}")

    mae = np.mean(np.abs(predicted-actual))*100"""
    )

    code = code.replace(
        'Path("ablation_results")',
        'Path("residual_results")'
    )

    Path("train_residual.py").write_text(code)
    print("Residual CNN script created.")

if __name__ == "__main__":
    main()
