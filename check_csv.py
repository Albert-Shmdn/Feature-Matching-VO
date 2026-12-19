import csv

CSV_PATH = "flight_telemetry.csv"

with open(CSV_PATH, "r", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    print("Column headers found in the CSV:")
    for col in reader.fieldnames:
        print(f"  '{col}'")

    print("\nFirst data row:")
    first_row = next(reader, None)
    if first_row:
        print(first_row)
    else:
        print("(No data rows found - file may be empty after the header)")
