from pathlib import Path
import csv

def main():
    source = Path("datasets/CALCE/CX2_4/source data")
    folder = Path("datasets/CALCE_features")

    with (folder / "discharge_audit.csv").open() as f:
        rows = list(csv.DictReader(f))

    rows.sort(key=lambda r: (
        (source / r["File"]).stat().st_mtime,
        int(r["Discharge"])
    ))

    with (folder / "chronological_audit.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("Records:", len(rows))
    print("First recording:", rows[0]["File"])
    print("Last recording:", rows[-1]["File"])

    for row in rows[:11]:
        print(row["Discharge"], row["Capacity_Ah"])

if __name__ == "__main__":
    main()
