import pandas as pd
from src.preprocessing.cleaning import clean


MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"] + df["Babies"]
    df["ArrivalMonthNum"] = df["ArrivalDateMonth"].map(MONTHS)
    return df


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    return add_features(clean(df))
