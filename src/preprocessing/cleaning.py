import pandas as pd

MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}

MAX_VALID_ADR = 5000
TEXT_DTYPES = ["object", "string"]


def _id_to_category(s: pd.Series) -> pd.Series:
    """Agent/Company are IDs, not quantities: turn them into string categories."""
    s = pd.to_numeric(s, errors="coerce")
    return s.map(lambda v: "MISSING" if pd.isna(v) else str(int(v)))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level cleaning. Returns a cleaned copy; the input is not modified."""
    df = df.copy()

    # Stray spaces would make "BB " and "BB" look like different categories.
    for col in df.select_dtypes(include=TEXT_DTYPES).columns:
        df[col] = df[col].str.strip()

    # IDs -> categories (a missing agent/company is information, not an error).
    df["Agent"] = _id_to_category(df["Agent"])
    df["Company"] = _id_to_category(df["Company"])

    # Fixed-constant fills (not learned from data, so no leakage).
    df["Country"] = df["Country"].fillna("UNKNOWN").astype(str)
    df["Children"] = df["Children"].fillna(0).astype(int)

    return df


def drop_invalid_rows(df: pd.DataFrame) -> pd.DataFrame:

    total_guests = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    total_nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]

    keep = (total_guests > 0) & (total_nights > 0) & (
        df["ADR"] < MAX_VALID_ADR)
    return df[keep].drop_duplicates().reset_index(drop=True)
