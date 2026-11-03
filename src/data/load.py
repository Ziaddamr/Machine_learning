import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_raw(path=PROJECT_ROOT / "data" / "H2.csv"):
    df = pd.read_csv(path)
    if df.shape != (79330, 31):
        raise AssertionError(f"Unexpected shape: {df.shape}")
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()

    return df
