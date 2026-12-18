from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

def main():
    folder = Path("datasets/CALCE_features")

    with (folder / "chronological_audit.csv").open() as f:
        rows = list(csv.DictReader(f))

    seen = set()
    records = []
    excluded = []
    cycle = 0

    for row in rows:
        values = tuple(float(row[k]) for k in [
            "Capacity_Ah", "Voltage_V", "Current_A",
            "Temperature_C", "Duration_min",
            "Final_voltage_V"
        ])

        if values in seen:
            excluded.append([row["File"], row["Discharge"], "Duplicate"])
            continue

        seen.add(values)
        cycle += 1

        capacity, voltage, current, temp, duration, final_v = values

        if final_v > 3.2 or voltage > 4.3:
            excluded.append([row["File"], row["Discharge"], "Questionable voltage"])
            continue

        records.append([
            capacity, voltage, current, temp, cycle
        ])

    data = np.asarray(records, dtype=np.float32)

    reference = data[0, 0]
    data = data.copy()
    data[:, 0] /= reference
    data[:, 4] -= data[0, 4] - 1

    np.save(folder / "CX2_4_corrected.npy", data)

    with (folder / "excluded_records_corrected.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["File", "Discharge", "Reason"])
        writer.writerows(excluded)

    plt.figure(figsize=(10, 5))
    plt.plot(data[:, 4], data[:, 0]*100)
    plt.xlabel("Recorded cycle number")
    plt.ylabel("SOH (%)")
    plt.title("CALCE CX2-4 Battery Degradation")
    plt.tight_layout()
    plt.savefig(folder / "CALCE_SOH_corrected.png")
    plt.close()

    print("Retained records:", len(data))
    print("Flagged records:", len(excluded))
    print("Reference capacity:", reference)
    print("Initial SOH:", data[0, 0]*100)
    print("Final SOH:", data[-1, 0]*100)
    print("Feature shape:", data.shape)

if __name__ == "__main__":
    main()

