from pathlib import Path
import csv
import numpy as np
import re
from datetime import datetime

def file_date(path):
    match = re.search(
        r"CX2_4_(\d+)_(\d+)_(\d+)", path.name
    )
    month, day, year = map(int, match.groups())
    return datetime(2000 + year, month, day)

def main():
    folder = Path("datasets/CALCE/CX2_4/source data")
    files = sorted(
        folder.glob("*CX2_4*.txt"),
        key=lambda p: (file_date(p), p.name)
    )

    records = []

    for path in files:
        groups = {}

        with path.open(errors="replace") as f:
            reader = csv.DictReader(f, delimiter="\t")

            for row in reader:
                try:
                    current = float(row["mA"]) / 1000

                    if current < -0.1:
                        count = row["Discharge count"]
                        groups.setdefault(count, []).append([
                            float(row["Time"]),
                            float(row["mV"]) / 1000,
                            current,
                            float(row["Temperature"])
                        ])
                except (ValueError, TypeError, KeyError):
                    continue

        for count, rows in groups.items():
            data = np.asarray(rows)
            duration = data[-1, 0] - data[0, 0]

            if len(data) < 10 or duration <= 0:
                continue

            capacity = np.trapezoid(
                -data[:, 2], data[:, 0] / 60
            )

            records.append([
                path.name,
                count,
                capacity,
                data[:, 1].mean(),
                data[:, 2].mean(),
                data[:, 3].mean(),
                duration,
                data[-1, 1]
            ])

    output = Path("datasets/CALCE_features")
    output.mkdir(exist_ok=True)

    with (output / "discharge_audit.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "File", "Discharge", "Capacity_Ah",
            "Voltage_V", "Current_A", "Temperature_C",
            "Duration_min", "Final_voltage_V"
        ])
        writer.writerows(records)

    print("Files processed:", len(files))
    print("Discharges extracted:", len(records))

    if records:
        capacities = np.array([r[2] for r in records])
        print("Minimum capacity:", capacities.min())
        print("Maximum capacity:", capacities.max())
        print("Median capacity:", np.median(capacities))
        print("First five records:")
        for record in records[:5]:
            print(record)

if __name__ == "__main__":
    main()
