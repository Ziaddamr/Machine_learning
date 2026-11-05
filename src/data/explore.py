import pandas as pd
from src.data.load import PROJECT_ROOT

df = pd.read_csv(PROJECT_ROOT / "data" / "H2.csv")
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].str.strip()

print("Shape:", df.shape)

df = pd.read_csv(PROJECT_ROOT / "data" / "H2.csv")

for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].str.strip()

print("Shape:", df.shape)

dups = df.duplicated()
print("\nDuplicate rows:", dups.sum())
print("Cancel rate (duplicates):", df[dups]["IsCanceled"].mean())
print("Cancel rate (non-duplicates):", df[~dups]["IsCanceled"].mean())

print("\nReal NaNs:")
print(df.isna().sum()[df.isna().sum() > 0])

print("\n'NULL' strings:")
print((df == "NULL").sum()[(df == "NULL").sum() > 0])

no_guests = (df["Adults"] == 0) & (df["Children"] == 0) & (df["Babies"] == 0)
print("\nBookings with 0 guests:", no_guests.sum())

no_nights = (df["StaysInWeekendNights"] + df["StaysInWeekNights"]) == 0
print("Bookings with 0 nights:", no_nights.sum())

print("\nADR summary:")
print(df["ADR"].describe())
print("ADR < 0:", (df["ADR"] < 0).sum())
print("ADR == 0:", (df["ADR"] == 0).sum())
top = train["Country"].value_counts().head(10).index
print(train[train["Country"].isin(top)].groupby(
    "Country")["IsCanceled"].mean())
