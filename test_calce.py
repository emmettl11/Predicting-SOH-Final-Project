from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from train_combined_residual import prepare

def main():
    path = "datasets/CALCE_features/CX2_4_corrected.npy"
    data = np.load(path)

    x, y, anchor, _ = prepare([path])

    valid = np.array([
        np.all(np.diff(data[i:i+35, 4]) == 1)
        for i in range(len(data)-34)
    ])

    x, y, anchor = x[valid], y[valid], anchor[valid]
    cycles = data[34:, 4][valid]

    checkpoint = torch.load(
        "combined_results/combined_cnn.pth",
        map_location="cpu"
    )

    model = nn.Sequential(
        nn.Conv1d(5,16,3,padding=1),
        nn.ReLU(),
        nn.Conv1d(16,32,3,padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(32,1)
    )

    model.load_state_dict(checkpoint["model"])
    model.eval()

    x = (x-checkpoint["mean"])/checkpoint["std"]

    with torch.no_grad():
        predicted = (model(x).squeeze(-1)+anchor).numpy()*100

    actual = (y+anchor).numpy()*100
    persistence = anchor.numpy()*100
    error = predicted-actual

    print("Valid prediction windows:", len(actual))
    print("CNN MAE:", np.mean(np.abs(error)))
    print("CNN RMSE:", np.sqrt(np.mean(error**2)))
    print("Within 5 percentage points:", np.mean(np.abs(error)<=5)*100)
    print("Persistence MAE:", np.mean(np.abs(persistence-actual)))
    print("Persistence RMSE:", np.sqrt(np.mean((persistence-actual)**2)))

    output = Path("calce_test_results")
    output.mkdir(exist_ok=True)

    plt.figure(figsize=(12,6))
    plt.plot(cycles,actual,label="Actual SOH")
    plt.plot(cycles,predicted,label="CNN Prediction")
    plt.plot(cycles,persistence,label="Persistence")
    plt.xlabel("Recorded Cycle")
    plt.ylabel("SOH (%)")
    plt.title("External CALCE Battery Prediction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output/"CALCE_predictions.png")
    plt.close()

if __name__ == "__main__":
    main()
