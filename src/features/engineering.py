import pandas as pd

MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derived columns. Stateless, so safe on any split or a single booking."""
    df = df.copy()
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"] + df["Babies"]
    df["ArrivalMonthNum"] = df["ArrivalDateMonth"].map(MONTHS)
    return df
