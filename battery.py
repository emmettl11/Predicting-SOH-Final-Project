
from pathlib import Path
from scipy.io import loadmat
import numpy as np
import matplotlib.pyplot as plt

def main():
    file_path = Path(__file__).resolve().parent / "B0005.mat"
    battery = loadmat(file_path, simplify_cells=True)
    cycles = battery["B0005"]["cycle"]

    capacities = []

    for cycle in cycles:
        if cycle["type"] == "discharge":
            capacity = float(
                np.asarray(cycle["data"]["Capacity"]).item()
            )
            capacities.append(capacity)

    capacities = np.array(capacities)

    initial_capacity = capacities[0]
    soh = (capacities / initial_capacity) * 100

    cycle_numbers = np.arange(1, len(capacities) + 1)

    print("Total discharge cycles:", len(capacities))
    print("Initial capacity:", initial_capacity, "Ah")
    print("Final capacity:", capacities[-1], "Ah")
    print("Final SOH:", round(soh[-1], 2), "%")

    plt.figure(figsize=(9, 5))
    plt.plot(cycle_numbers, soh, color="blue")
    plt.xlabel("Discharge Cycle Number")
    plt.ylabel("State of Health (%)")
    plt.title("NASA Battery B0005 - State of Health")
    plt.grid(True)

    output_path = file_path.parent / "battery_soh.png"
    plt.savefig(output_path, dpi=300)
    plt.show()

    print("Graph saved to:", output_path)

if __name__ == "__main__":
    main()
