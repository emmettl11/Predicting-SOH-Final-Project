from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch import nn
from train_multi import load_soh, create_sequences, BatteryCNN


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(2)

    folder = Path(__file__).resolve().parent
    data = folder / "datasets" / "NASA"
    results = folder / "multi_dataset_results"
    results.mkdir(exist_ok=True)

    train_inputs = []
    train_targets = []

    for name in ["B0005", "B0006", "B0007"]:
        soh = load_soh(data / f"{name}.mat")
        x, y, cycles = create_sequences(soh)

        train_inputs.append(x)
        train_targets.append(y)

        print(f"Loaded {name}: {len(x)} samples")

    x_train = torch.tensor(
        np.concatenate(train_inputs)
    ).unsqueeze(1)

    y_train = torch.tensor(
        np.concatenate(train_targets)
    )

    soh = load_soh(data / "B0018.mat")
    x, y, cycles = create_sequences(soh)

    x_test = torch.tensor(x).unsqueeze(1)
    y_test = torch.tensor(y)

    model = BatteryCNN()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )
    loss_fn = nn.MSELoss()

    for epoch in range(500):
        model.train()
        optimizer.zero_grad()

        predictions = model(x_train)
        loss = loss_fn(predictions, y_train)

        loss.backward()
        optimizer.step()

        if (epoch + 1) % 100 == 0:
            print(
                f"Epoch {epoch + 1}/500 "
                f"- Loss: {loss.item():.6f}"
            )

    model.eval()

    with torch.no_grad():
        predicted = model(x_test).numpy()
        actual = y_test.numpy()

    persistence = x[:, -1]

    mae = np.mean(np.abs(predicted - actual)) * 100
    rmse = np.sqrt(np.mean((predicted - actual)**2)) * 100

    baseline_mae = np.mean(
        np.abs(persistence - actual)
    ) * 100

    baseline_rmse = np.sqrt(
        np.mean((persistence - actual)**2)
    ) * 100

    print("\nTraining complete!")
    print("Training samples:", len(x_train))
    print("Testing samples:", len(x_test))
    print(f"CNN MAE: {mae:.3f}")
    print(f"CNN RMSE: {rmse:.3f}")
    print(f"Persistence MAE: {baseline_mae:.3f}")
    print(f"Persistence RMSE: {baseline_rmse:.3f}")

    plt.figure(figsize=(10, 5))

    plt.plot(cycles, actual * 100,
             label="Actual SOH")

    plt.plot(cycles, predicted * 100,
             label="CNN Prediction")

    plt.plot(cycles, persistence * 100,
             label="Persistence", linestyle="--")

    plt.xlabel("Discharge Cycle Number")
    plt.ylabel("State of Health (%)")
    plt.title("Multi-Battery CNN: B0018 Testing")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        results / "B0018_multi_prediction.png",
        dpi=300
    )

    torch.save(
        model.state_dict(),
        results / "multi_nasa_cnn.pth"
    )

    plt.show()


if __name__ == "__main__":
    main()
