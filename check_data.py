"""Check that the Olist dataset is in data/raw and looks as expected.

Run from the project folder, with the virtual environment active:
    python check_data.py
"""
import sys

from src.config import DATA_RAW
from src.data import EXPECTED_COLUMNS, RAW_FILES, TARGET, add_target, load_table

problems = []

print(f"Looking in {DATA_RAW}\n")
for name, filename in RAW_FILES.items():
    path = DATA_RAW / filename
    if not path.exists():
        print(f"  MISSING  {filename}")
        problems.append(f"{filename} is not in data/raw.")
        continue
    df = load_table(name)
    missing_cols = set(EXPECTED_COLUMNS[name]) - set(df.columns)
    status = "ok     " if not missing_cols else "COLUMNS"
    print(f"  {status}  {filename:<42} {len(df):>9,} rows")
    if missing_cols:
        problems.append(f"{filename} lacks columns: {sorted(missing_cols)}")

if problems:
    print("\nNot ready yet:")
    for p in problems:
        print(f"  - {p}")
    nested = [p for p in DATA_RAW.rglob("*.csv") if p.parent != DATA_RAW]
    if nested:
        print(f"\nSome CSV files are in a subfolder ({nested[0].parent}).")
        print("Move them directly into data/raw.")
    sys.exit(1)

orders = load_table("orders")
labelled = add_target(orders)
late = labelled[TARGET]
start = orders["order_purchase_timestamp"].min().date()
end = orders["order_purchase_timestamp"].max().date()

print(f"\nOrders:                   {len(orders):,} (purchased {start} to {end})")
print(f"With a known outcome:     {len(labelled):,} (delivered, with a delivery date)")
print(f"Late:                     {late.sum():,} ({late.mean():.1%})")
print(f"On time:                  {(late == 0).sum():,} ({1 - late.mean():.1%})")
print("\nDataset ready.")
