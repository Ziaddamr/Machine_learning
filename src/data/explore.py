
import numpy as np
import pandas as pd

from src.config import out_dir
from src.data.load import load_raw
from src.evaluation.plotting import BLUE, DIVERGING, ORANGE, TEXT_2, plt, save
from src.preprocessing.cleaning import MAX_VALID_ADR
from src.preprocessing.splits import read_split


NUMERIC_COLS = [
    "LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
    "PreviousCancellations", "PreviousBookingsNotCanceled", "BookingChanges",
    "DaysInWaitingList", "ADR", "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
]

CATEGORICAL_COLS = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "AssignedRoomType", "DepositType", "Agent", "Company",
    "CustomerType", "ReservationStatus",
]
BINARY_COLS = ["IsCanceled", "IsRepeatedGuest"]
TEMPORAL_COLS = ["ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
                 "ReservationStatusDate"]

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def column_role(col):
    if col in NUMERIC_COLS:
        return "numeric"
    if col in CATEGORICAL_COLS:
        return "categorical"
    if col in BINARY_COLS:
        return "binary"
    return "temporal"


def null_strings(df):
    """Count cells holding the text 'NULL' (how Agent/Company store 'no value')."""
    return (df == "NULL").sum()


# ======================================================================================
# Part 1 - data quality tables (all raw rows)
# ======================================================================================

def table_column_types(df):
    """One row per column: pandas type, role, number of distinct values, example."""
    rows = []
    for col in df.columns:
        rows.append({
            "column": col,
            "pandas_dtype": str(df[col].dtype),
            "role": column_role(col),
            "n_unique": df[col].nunique(),
            "example": df[col].iloc[0],
        })
    return pd.DataFrame(rows)


def table_missing(df):
    """Real NaNs plus 'NULL' strings, per column (only columns that have any)."""
    table = pd.DataFrame({
        "nan": df.isna().sum(),
        "null_string": null_strings(df),
    })
    table["total_missing"] = table["nan"] + table["null_string"]
    table["pct_missing"] = (100 * table["total_missing"] / len(df)).round(2)
    table = table[table["total_missing"] > 0].sort_values("pct_missing", ascending=False)
    return table.rename_axis("column").reset_index()


def table_duplicates(df):
    """How many rows are exact copies, and do copies behave differently?"""
    dup = df.duplicated()  # True for the 2nd, 3rd ... copy of a row
    return pd.DataFrame([
        {"group": "all rows", "rows": len(df), "cancel_rate": df["IsCanceled"].mean()},
        {"group": "duplicate copies", "rows": dup.sum(),
         "cancel_rate": df.loc[dup, "IsCanceled"].mean()},
        {"group": "non-duplicates", "rows": (~dup).sum(),
         "cancel_rate": df.loc[~dup, "IsCanceled"].mean()},
    ]).round(3)


def table_unusual_values(df):
    """Rows that break common sense. Each rule is a True/False mask over the rows."""
    guests = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    rules = {
        "0 guests (adults+children+babies)": guests == 0,
        "0 nights booked": nights == 0,
        "children/babies but 0 adults": (df["Adults"] == 0) & (guests > 0),
        "ADR < 0": df["ADR"] < 0,
        "ADR == 0": df["ADR"] == 0,
        f"ADR >= {MAX_VALID_ADR}": df["ADR"] >= MAX_VALID_ADR,
        "IsCanceled=1 but status Check-Out": (df["IsCanceled"] == 1)
                                              & (df["ReservationStatus"] == "Check-Out"),
        "IsCanceled=0 but status not Check-Out": (df["IsCanceled"] == 0)
                                                 & (df["ReservationStatus"] != "Check-Out"),
        "category value 'Undefined'": (df == "Undefined").any(axis=1),
    }
    rows = []
    for name, mask in rules.items():
        rows.append({"rule": name, "rows": int(mask.sum()),
                     "pct": round(100 * mask.mean(), 3)})
    return pd.DataFrame(rows)


def table_numeric_summary(df):
    """describe() + skew + share of zeros + IQR outliers, for each numeric column."""
    num = df[NUMERIC_COLS]
    table = num.describe().T  # count, mean, std, min, 25%, 50%, 75%, max

    q1, q3 = num.quantile(0.25), num.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    is_outlier = (num < low) | (num > high)   # same shape as num, True/False

    table["skew"] = num.skew()
    table["pct_zero"] = 100 * (num == 0).mean()
    table["iqr_outliers"] = is_outlier.sum()
    table["pct_outliers"] = 100 * is_outlier.mean()
    return table.round(3).rename_axis("column").reset_index()


def table_categorical_summary(df):
    """Cardinality and dominance of each categorical column."""
    rows = []
    for col in CATEGORICAL_COLS:
        shares = df[col].value_counts(normalize=True, dropna=False)
        rows.append({
            "column": col,
            "n_unique": df[col].nunique(dropna=False),
            "top_value": shares.index[0],
            "top_pct": round(100 * shares.iloc[0], 2),
            # one-hot encoding groups categories under 1% (config: onehot_min_frequency)
            "n_rare_under_1pct": int((shares < 0.01).sum()),
        })
    return pd.DataFrame(rows)


# ======================================================================================
# Part 1 - figures (all raw rows)
# ======================================================================================

def plot_missing(missing_table, path):
    fig, ax = plt.subplots(figsize=(7, 2.5))
    t = missing_table.sort_values("pct_missing")
    ax.barh(t["column"], t["pct_missing"], color=BLUE)
    for y, pct in enumerate(t["pct_missing"]):
        ax.text(pct, y, f" {pct:.2f}%", va="center", fontsize=8, color=TEXT_2)
    ax.set_xlabel("% of rows missing (NaN or 'NULL')")
    ax.set_title("Missing values per column")
    return save(fig, path)


def plot_target_balance(df, path):
    counts = df["IsCanceled"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.bar(["Not canceled (0)", "Canceled (1)"], counts.values, color=[BLUE, ORANGE], width=0.6)
    for x, n in enumerate(counts.values):
        ax.text(x, n, f"{n:,}\n({100 * n / len(df):.1f}%)", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("bookings")
    ax.set_title("IsCanceled class balance")
    ax.margins(y=0.2)
    return save(fig, path)


def plot_numeric_histograms(df, path):
    fig, axes = plt.subplots(4, 4, figsize=(13, 10))
    axes = axes.flatten()
    for ax, col in zip(axes, NUMERIC_COLS):
        ax.hist(df[col].dropna(), bins=40, color=BLUE)
        ax.set_yscale("log")  # log scale so the long right tails stay visible
        ax.set_title(col, fontsize=9)
    for ax in axes[len(NUMERIC_COLS):]:
        ax.set_visible(False)  # hide the unused panels
    fig.suptitle("Distributions of numeric columns (y axis is log scale)", fontweight="bold")
    fig.tight_layout()
    return save(fig, path)


def plot_skewness(numeric_table, path):
    t = numeric_table.sort_values("skew")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = [ORANGE if abs(s) > 1 else BLUE for s in t["skew"]]
    ax.barh(t["column"], t["skew"], color=colors)
    ax.axvline(1, color=TEXT_2, linestyle="--", linewidth=1)
    ax.text(1, len(t) - 0.5, " |skew| = 1", fontsize=8, color=TEXT_2)
    ax.set_xscale("symlog")  # a few columns have skew > 20
    ax.set_xlim(left=-1)
    ax.set_xlabel("skewness (symlog scale); orange = highly skewed (|skew| > 1)")
    ax.set_title("Skewness of numeric columns")
    return save(fig, path)


def plot_outlier_boxplots(df, path):
    fig, axes = plt.subplots(2, 7, figsize=(15, 6))
    axes = axes.flatten()
    for ax, col in zip(axes, NUMERIC_COLS):
        ax.boxplot(df[col].dropna(), widths=0.5,
                   flierprops={"marker": "o", "markersize": 2, "alpha": 0.3,
                               "markeredgecolor": ORANGE},
                   medianprops={"color": BLUE, "linewidth": 2})
        ax.set_title(col, fontsize=8)
        ax.set_xticks([])
    for ax in axes[len(NUMERIC_COLS):]:
        ax.set_visible(False)
    fig.suptitle("Outliers: points beyond 1.5 x IQR from the box are drawn as dots",
                 fontweight="bold")
    fig.tight_layout()
    return save(fig, path)


def plot_adr(df, path):
    adr = df["ADR"]
    n_high = int((adr >= MAX_VALID_ADR).sum())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.5))

    ax1.hist(adr[adr < 400], bins=80, color=BLUE)
    ax1.set_xlabel("ADR (rows with ADR < 400 shown)")
    ax1.set_ylabel("bookings")
    ax1.set_title("ADR distribution (regression target)")

    ax2.boxplot(adr, vert=False, widths=0.5,
                flierprops={"marker": "o", "markersize": 3, "markeredgecolor": ORANGE},
                medianprops={"color": BLUE, "linewidth": 2})
    ax2.set_xscale("symlog")
    ax2.set_yticks([])
    ax2.set_xlabel("ADR (symlog scale)")
    ax2.set_title(f"All ADR values; {n_high} row(s) >= {MAX_VALID_ADR}, "
                  f"{int((adr == 0).sum()):,} rows = 0")
    fig.tight_layout()
    return save(fig, path)


def plot_categorical_counts(df, path):
    cols = ["Meal", "MarketSegment", "DistributionChannel", "DepositType",
            "CustomerType", "ReservedRoomType"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col in zip(axes.flatten(), cols):
        counts = df[col].value_counts().sort_values()
        ax.barh(counts.index.astype(str), counts.values, color=BLUE)
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("bookings")
    fig.suptitle("Category counts (low-cardinality columns)", fontweight="bold")
    fig.tight_layout()
    return save(fig, path)


def plot_arrivals_by_month(df, path):
    counts = df["ArrivalDateMonth"].value_counts().reindex(MONTHS)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.bar([m[:3] for m in MONTHS], counts.values, color=BLUE, width=0.7)
    ax.set_ylabel("bookings")
    ax.set_title("Bookings by arrival month (all years, 2015-07 to 2017-08)")
    return save(fig, path)


# ======================================================================================
# Part 2 - feature vs target (TRAIN split only)
# ======================================================================================

def plot_correlation(train, path):
    cols = NUMERIC_COLS + BINARY_COLS
    corr = train[cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cols)), cols, fontsize=7)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=5.5)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson correlation")
    ax.set_title("Correlation of numeric columns (train split)")
    return save(fig, path)


def plot_cancel_rate(train, path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    overall = train["IsCanceled"].mean()

    # LeadTime is continuous, so group it into bins first
    lead_bins = pd.cut(train["LeadTime"], [-1, 7, 30, 90, 180, 365, 1000],
                       labels=["0-7", "8-30", "31-90", "91-180", "181-365", "365+"])
    top_countries = train["Country"].value_counts().head(10).index
    panels = [
        ("DepositType", train.groupby("DepositType")["IsCanceled"].mean()),
        ("MarketSegment", train.groupby("MarketSegment")["IsCanceled"].mean()),
        ("Country (10 most common)", train[train["Country"].isin(top_countries)]
         .groupby("Country")["IsCanceled"].mean()),
        ("LeadTime (days)", train.groupby(lead_bins, observed=True)["IsCanceled"].mean()),
    ]
    for ax, (title, rates) in zip(axes.flatten(), panels):
        if not title.startswith("LeadTime"):
            rates = rates.sort_values()
        ax.bar(rates.index.astype(str), rates.values, color=BLUE)
        ax.axhline(overall, color=ORANGE, linestyle="--", linewidth=1.5,
                   label=f"overall cancel rate ({overall:.2f})")
        ax.legend(loc="upper left")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("cancel rate")
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle("Cancellation rate by feature (train split)", fontweight="bold")
    fig.tight_layout()
    return save(fig, path)


# ======================================================================================
# Run everything
# ======================================================================================

def show(title, table):
    print(f"\n=== {title} ===")
    print(table.to_string(index=False))


def run_eda():
    folder = out_dir("eda")
    pd.set_option("display.width", 160)

    # ---------- Part 1: raw data ----------
    df = load_raw()  # checks shape + column names, strips padding spaces
    print(f"Rows: {df.shape[0]:,}   Columns: {df.shape[1]}")

    tables = {
        "column_types": table_column_types(df),
        "missing_values": table_missing(df),
        "duplicates": table_duplicates(df),
        "unusual_values": table_unusual_values(df),
        "numeric_summary": table_numeric_summary(df),
        "categorical_summary": table_categorical_summary(df),
    }
    for name, table in tables.items():
        show(name, table)
        table.to_csv(folder / f"{name}.csv", index=False)

    plot_missing(tables["missing_values"], folder / "01_missing_values.png")
    plot_target_balance(df, folder / "02_target_balance.png")
    plot_numeric_histograms(df, folder / "03_numeric_histograms.png")
    plot_skewness(tables["numeric_summary"], folder / "04_skewness.png")
    plot_outlier_boxplots(df, folder / "05_outlier_boxplots.png")
    plot_adr(df, folder / "06_adr_distribution.png")
    plot_categorical_counts(df, folder / "07_categorical_counts.png")
    plot_arrivals_by_month(df, folder / "08_arrivals_by_month.png")

    # ---------- Part 2: train split only ----------
    try:
        train = read_split("train")
    except FileNotFoundError as err:
        print(f"\nSkipping feature-vs-target plots: {err}")
    else:
        plot_correlation(train, folder / "09_correlation_heatmap.png")
        plot_cancel_rate(train, folder / "10_cancel_rate_by_feature.png")

    print(f"\nTables and figures saved to {folder}")
    return tables


if __name__ == "__main__":
    run_eda()