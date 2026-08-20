"""Load the VideoMME test parquet and print a quick look at what's inside."""

import pandas as pd

PARQUET_PATH = (
    "/home/tzetzun/maplecg_nfs_public/tzetzun/datasets/VideoMME/videomme/"
    "test-00000-of-00001.parquet"
)

df = pd.read_parquet(PARQUET_PATH)

print("=" * 80)
print(f"shape: {df.shape[0]} rows x {df.shape[1]} columns")
print("=" * 80)

print("\ncolumns and dtypes:")
print(df.dtypes)

print("\n" + "=" * 80)
print("first 5 rows")
print("=" * 80)
with pd.option_context("display.max_columns", None, "display.width", 200):
    print(df.head())

print("\n" + "=" * 80)
print("3 full samples")
print("=" * 80)
for i, row in df.head(3).iterrows():
    print(f"\n--- sample {i} ---")
    for col, val in row.items():
        print(f"{col}: {val!r}")

print("\n" + "=" * 80)
print("value counts for low-cardinality columns")
print("=" * 80)
for col in df.columns:
    n_unique = df[col].astype(str).nunique()
    if n_unique <= 20:
        print(f"\n{col} ({n_unique} unique):")
        print(df[col].astype(str).value_counts())
