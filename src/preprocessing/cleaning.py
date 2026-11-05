import pandas as pd

from src.config import CONFIG

MAX_VALID_ADR = CONFIG["data"]["max_valid_adr"]


def _id_to_category(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    return s.map(lambda v: "MISSING" if pd.isna(v) else str(int(v))).astype(object)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Agent" in df:
        df["Agent"] = _id_to_category(df["Agent"])
    if "Company" in df:
        df["Company"] = _id_to_category(df["Company"])
    if "Country" in df:
        df["Country"] = df["Country"].fillna(
            "UNKNOWN").astype(str).astype(object)
    if "Children" in df:
        df["Children"] = df["Children"].fillna(0).astype(int)
    return df


def invalid_row_mask(df: pd.DataFrame) -> pd.Series:

    total_guests = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    total_nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    return (total_guests <= 0) | (total_nights <= 0) | (df["ADR"] >= MAX_VALID_ADR) | (df["ADR"] < 0)


def drop_invalid_rows(df: pd.DataFrame) -> pd.DataFrame:
    keep = ~invalid_row_mask(df)
    return df[keep].drop_duplicates().reset_index(drop=True)
