import pandas as pd
from pathlib import Path

raw = Path("data/raw")
for f in sorted(raw.glob("*.csv")):
    try:
        df = pd.read_csv(f)
        print(f"=== {f.name} ===")
        print(f"Shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        print(f"First 2 rows:")
        print(df.head(2).to_string())
        print()
    except Exception as e:
        print(f"=== {f.name} === ERROR: {e}")
        print()
