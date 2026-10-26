import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_raw(path=PROJECT_ROOT / "data" / "H2.csv"):
    df = pd.read_csv(path)
    if df.shape != (79330, 31):
        raise AssertionError(f"Unexpected shape: {df.shape}")
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()

    df["Agent"] = df["Agent"].replace("NULL", None)
    df["Company"] = df["Company"].replace("NULL", None)
    df["Country"] = df["Country"].fillna("UNKNOWN")
    df["Children"] = df["Children"].fillna(0).astype(int)

    total_guests = df["Adults"] + df["Children"] + df["Babies"]
    total_nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df = df[(total_guests > 0) & (total_nights > 0) & (df["ADR"] < 5000)]
    df = df.drop_duplicates()

    return df
