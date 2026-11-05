
import numpy as np
import pandas as pd

from src.config import out_dir
from src.data.load import load_raw
from src.evaluation.plotting import BLUE, DIVERGING, ORANGE, PALETTE, TEXT_2, plt, save
from src.features.engineering import MONTHS, prepare
from src.preprocessing.cleaning import MAX_VALID_ADR

TEXT_DTYPES = ["object", "string"]
MONTH_ORDER = list(MONTHS)


def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        s = df[col]
        numeric = pd.api.types.is_numeric_dtype(s)
        row = {
            "column": col,
            "dtype": str(s.dtype),
            "kind": "numeric" if numeric else "categorical/text",
            "missing_nan": int(s.isna().sum()),
            "missing_NULL_text": int((s.astype(str) == "NULL").sum()) if not numeric else 0,
            "n_unique": int(s.nunique(dropna=True)),
        }
        if numeric:
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3 - q1
            row.update({
                "min": s.min(), "max": s.max(), "mean": round(s.mean(), 3), "median": s.median(),
                "std": round(s.std(), 3), "skew": round(s.skew(), 2),
                "pct_zero": round((s == 0).mean() * 100, 1),
                "iqr_outliers": int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()),
            })
        else:
            top = s.value_counts()
            row.update({"top_level": top.index[0], "top_level_share_pct": round(
                top.iloc[0] / len(s) * 100, 1)})
        rows.append(row)
    return pd.DataFrame(rows)


def unusual_values(df: pd.DataFrame) -> pd.DataFrame:
    guests = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    checks = {
        "Bookings with 0 guests (adults+children+babies = 0)": guests == 0,
        "Bookings with 0 nights": nights == 0,
        "Children-only bookings (0 adults, >0 children/babies)": (df["Adults"] == 0) & (guests > 0),
        f"ADR >= {MAX_VALID_ADR} (data-entry error)": df["ADR"] >= MAX_VALID_ADR,
        "ADR < 0": df["ADR"] < 0,
        "ADR == 0 (mostly Complementary segment)": df["ADR"] == 0,
        "Meal == 'Undefined' (same meaning as SC per dataset paper)": df["Meal"] == "Undefined",
        "MarketSegment == 'Undefined'": df["MarketSegment"] == "Undefined",
        "DistributionChannel == 'Undefined'": df["DistributionChannel"] == "Undefined",
        "Country missing": df["Country"].isna(),
        "Children missing": df["Children"].isna(),
        "Agent == NULL (no travel agent)": df["Agent"].astype(str) == "NULL",
        "Company == NULL (no company)": df["Company"].astype(str) == "NULL",
        "AssignedRoomType != ReservedRoomType": df["AssignedRoomType"] != df["ReservedRoomType"],
    }
    return pd.DataFrame({"check": list(checks), "count": [int(m.sum()) for m in checks.values()],
                         "pct": [round(m.mean() * 100, 2) for m in checks.values()]})


def category_levels(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for col in df.select_dtypes(include=TEXT_DTYPES).columns:
        if col == "ReservationStatusDate":
            continue
        vc = df[col].value_counts()
        for level, n in vc.head(15).items():
            out.append({"column": col, "level": level, "count": int(
                n), "pct": round(n / len(df) * 100, 2)})
        if len(vc) > 15:
            rest = vc.iloc[15:].sum()
            out.append({"column": col, "level": f"<{len(vc) - 15} other levels>", "count": int(rest),
                        "pct": round(rest / len(df) * 100, 2)})
    return pd.DataFrame(out)


def duplicate_summary(df: pd.DataFrame) -> dict:
    dup = df.duplicated()
    return {
        "duplicate_rows": int(dup.sum()),
        "duplicate_pct": round(dup.mean() * 100, 1),
        "cancel_rate_duplicates": round(df.loc[dup, "IsCanceled"].mean(), 3),
        "cancel_rate_non_duplicates": round(df.loc[~dup, "IsCanceled"].mean(), 3),
    }


def _bar(ax, labels, values, color=BLUE, fmt="{:.0f}", horizontal=False):
    labels = [str(x) for x in labels]
    if horizontal:
        bars = ax.barh(labels, values, color=color, height=0.7)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        for b, v in zip(bars, values):
            ax.text(b.get_width(), b.get_y() + b.get_height() / 2, " " + fmt.format(v),
                    va="center", fontsize=7, color=TEXT_2)
    else:
        bars = ax.bar(labels, values, color=color, width=0.7)
        ax.grid(axis="x", visible=False)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v),
                    ha="center", va="bottom", fontsize=7, color=TEXT_2)


def plot_missing(raw, path):
    miss = pd.Series({c: raw[c].isna().sum(
    ) + (raw[c].astype(str) == "NULL").sum() for c in raw.columns})
    miss = miss[miss > 0].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(6, 2.6))
    _bar(ax, miss.index, miss.values, horizontal=True, fmt="{:,.0f}")
    ax.set_title("Missing values per column (NaN + 'NULL' text), full H2")
    ax.set_xlabel("rows")
    return save(fig, path)


def plot_target_balance(train, path):
    counts = train["IsCanceled"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4, 3))
    _bar(ax, ["Not canceled (0)", "Canceled (1)"],
         counts.values, fmt="{:,.0f}")
    ax.set_title(
        f"IsCanceled balance (train) - {counts[1] / counts.sum():.1%} canceled")
    ax.set_ylabel("bookings")
    return save(fig, path)


def plot_adr(train, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    axes[0].hist(train["ADR"], bins=80, color=BLUE)
    axes[0].set_title(f"ADR distribution (skew {train['ADR'].skew():.2f})")
    axes[0].set_xlabel("ADR")
    axes[1].hist(np.log1p(train["ADR"]), bins=80, color=BLUE)
    axes[1].set_title(f"log1p(ADR) (skew {np.log1p(train['ADR']).skew():.2f})")
    axes[1].set_xlabel("log1p(ADR)")
    axes[2].boxplot(train["ADR"], widths=0.5, flierprops={
                    "markersize": 2, "alpha": 0.3})
    axes[2].set_title("ADR boxplot (outliers beyond 1.5 x IQR)")
    axes[2].set_xticks([])
    axes[2].set_ylabel("ADR")
    fig.tight_layout()
    return save(fig, path)


def plot_numeric_histograms(train, path):
    cols = ["LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "TotalNights", "Adults", "Children",
            "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled", "BookingChanges",
            "DaysInWaitingList", "RequiredCarParkingSpaces", "TotalOfSpecialRequests", "TotalGuests",
            "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth"]
    fig, axes = plt.subplots(4, 4, figsize=(13, 10))
    for ax, col in zip(axes.flat, cols):
        s = train[col]
        ax.hist(s, bins=min(50, max(s.nunique(), 2)), color=BLUE)
        ax.set_title(
            f"{col}\nskew {s.skew():.2f}, {(s == 0).mean():.0%} zeros", fontsize=9)
    fig.suptitle("Numeric distributions (train split)", fontweight="bold")
    fig.tight_layout()
    return save(fig, path)


def plot_boxplots(train, path):
    cols = ["LeadTime", "TotalNights", "TotalGuests",
            "ADR", "DaysInWaitingList", "PreviousCancellations"]
    fig, axes = plt.subplots(1, len(cols), figsize=(14, 3.2))
    for ax, col in zip(axes, cols):
        ax.boxplot(train[col], widths=0.5, flierprops={
                   "markersize": 2, "alpha": 0.3})
        ax.set_title(col, fontsize=9)
        ax.set_xticks([])
    fig.suptitle("Outliers (1.5 x IQR whiskers, train split)",
                 fontweight="bold")
    fig.tight_layout()
    return save(fig, path)


def plot_categoricals(train, path):
    cols = ["Meal", "MarketSegment", "DistributionChannel",
            "DepositType", "CustomerType", "ReservedRoomType"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col in zip(axes.flat, cols):
        vc = train[col].value_counts()
        _bar(ax, vc.index, vc.values, horizontal=True, fmt="{:,.0f}")
        ax.set_title(col)
    fig.suptitle(
        "Categorical variables - level counts (train split)", fontweight="bold")
    fig.tight_layout()
    return save(fig, path)


def plot_cancel_rates(train, path):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    base = train["IsCanceled"].mean()
    lead_bins = pd.cut(train["LeadTime"], [-1, 7, 30, 90, 180, 365, 1000],
                       labels=["0-7", "8-30", "31-90", "91-180", "181-365", "365+"])
    groups = {"DepositType": train["DepositType"], "MarketSegment": train["MarketSegment"],
              "CustomerType": train["CustomerType"], "LeadTime (days)": lead_bins,
              "IsRepeatedGuest": train["IsRepeatedGuest"],
              "Country (top 8)": train["Country"].where(train["Country"].isin(
                  train["Country"].value_counts().head(8).index))}
    for ax, (name, key) in zip(axes.flat, groups.items()):
        rate = train.groupby(key, observed=True)["IsCanceled"].mean()
        if name != "LeadTime (days)":
            rate = rate.sort_values(ascending=False)
        _bar(ax, rate.index, rate.values * 100, fmt="{:.0f}%")
        ax.axhline(base * 100, color=ORANGE, lw=1.5, ls="--",
                   label=f"overall cancel rate {base:.0%}")
        ax.set_title(f"Cancel rate by {name}")
        ax.set_ylabel("% canceled")
        ax.tick_params(axis="x", rotation=30)
    axes.flat[0].legend(loc="upper right")
    fig.suptitle(
        "IsCanceled vs candidate predictors (train split)", fontweight="bold")
    fig.tight_layout()
    return save(fig, path)


def plot_adr_relationships(train, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    month_data = [train.loc[train["ArrivalDateMonth"] == m, "ADR"]
                  for m in MONTH_ORDER]
    axes[0].boxplot(month_data, tick_labels=[m[:3]
                    for m in MONTH_ORDER], showfliers=False, widths=0.6)
    axes[0].set_title("ADR by arrival month (seasonality)")
    order = train.groupby("ReservedRoomType")[
        "ADR"].median().sort_values().index
    axes[1].boxplot([train.loc[train["ReservedRoomType"] == r, "ADR"] for r in order],
                    tick_labels=list(order), showfliers=False, widths=0.6)
    axes[1].set_title("ADR by ReservedRoomType")
    seg = train.groupby("MarketSegment")["ADR"].median().sort_values()
    _bar(axes[2], seg.index, seg.values, horizontal=True, fmt="{:.0f}")
    axes[2].set_title("Median ADR by MarketSegment")
    for ax in axes[:2]:
        ax.set_ylabel("ADR")
    fig.tight_layout()
    return save(fig, path)


def plot_arrivals(train, path):
    counts = train.groupby(["ArrivalDateYear", "ArrivalMonthNum"]).size()
    labels = [
        f"{MONTH_ORDER[m - 1][:3]} {str(y)[2:]}" for y, m in counts.index]
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(range(len(counts)), counts.values,
            color=BLUE, marker="o", markersize=3)
    ax.set_xticks(range(len(counts)), labels, rotation=60)
    ax.set_title(
        "Bookings per arrival month (train split) - Jul 2015 to Aug 2017")
    ax.set_ylabel("bookings")
    return save(fig, path)


def plot_correlation(train, path):
    cols = ["IsCanceled", "ADR", "LeadTime", "ArrivalDateWeekNumber", "StaysInWeekendNights",
            "StaysInWeekNights", "Adults", "Children", "Babies", "IsRepeatedGuest", "PreviousCancellations",
            "PreviousBookingsNotCanceled", "BookingChanges", "DaysInWaitingList",
            "RequiredCarParkingSpaces", "TotalOfSpecialRequests"]
    corr = train[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=75)
    ax.set_yticks(range(len(cols)), cols)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}",
                    ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman correlation")
    ax.set_title("Spearman correlation of numeric columns (train split)")
    return save(fig, path)


def run_eda(verbose=True) -> dict:
    from src.data.split import make_split
    from src.preprocessing.splits import read_split

    eda = out_dir("eda")
    raw = load_raw()

    summary = column_summary(raw)
    unusual = unusual_values(raw)
    levels = category_levels(raw)
    dups = duplicate_summary(raw)
    summary.to_csv(eda / "column_summary.csv", index=False)
    unusual.to_csv(eda / "unusual_values.csv", index=False)
    levels.to_csv(eda / "category_levels.csv", index=False)

    make_split()
    train = prepare(read_split("train"))
    train_raw_like = read_split("train")
    train["Country"] = train_raw_like["Country"]

    figs = [
        plot_missing(raw, eda / "01_missing_values.png"),
        plot_target_balance(train, eda / "02_iscanceled_balance.png"),
        plot_adr(train, eda / "03_adr_distribution.png"),
        plot_numeric_histograms(train, eda / "04_numeric_histograms.png"),
        plot_boxplots(train, eda / "05_outlier_boxplots.png"),
        plot_categoricals(train, eda / "06_categorical_counts.png"),
        plot_cancel_rates(train, eda / "07_cancel_rate_by_feature.png"),
        plot_adr_relationships(train, eda / "08_adr_relationships.png"),
        plot_arrivals(train, eda / "09_bookings_per_month.png"),
        plot_correlation(train, eda / "10_correlation_heatmap.png"),
    ]

    num = summary[summary["kind"] == "numeric"].sort_values(
        "skew", ascending=False)
    lines = [
        "# EDA summary (generated by `python main.py analyze`)", "",
        f"- Raw shape: **{raw.shape[0]:,} rows x {raw.shape[1]} columns** (matches the H2 spec).",
        f"- Numeric columns: {int((summary['kind'] == 'numeric').sum())}, "
        f"categorical/text columns: {int((summary['kind'] != 'numeric').sum())}.",
        f"- Exact duplicate rows: **{dups['duplicate_rows']:,} ({dups['duplicate_pct']}%)** - "
        f"cancel rate among duplicates {dups['cancel_rate_duplicates']:.1%} vs "
        f"{dups['cancel_rate_non_duplicates']:.1%} among unique rows.",
        f"- Training split used for plots: {len(train):,} rows.", "",
        "## Unusual values (full raw file)", "", unusual.to_markdown(
            index=False), "",
        "## Most skewed numeric columns (full raw file)", "",
        num[["column", "min", "max", "median", "skew", "pct_zero",
            "iqr_outliers"]].head(10).to_markdown(index=False),
        "", "## Category cardinality", "",
        summary[summary["kind"] != "numeric"][["column", "n_unique", "missing_nan", "missing_NULL_text",
                                               "top_level", "top_level_share_pct"]].to_markdown(index=False),
        "", "## Figures", "", *[f"- `{p.name}`" for p in figs],
    ]
    (eda / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    if verbose:
        print("\n".join(lines[:6]))
        print(f"\nTables and {len(figs)} figures written to {eda}")
    return {"summary": summary, "unusual": unusual, "duplicates": dups, "figures": figs}


if __name__ == "__main__":
    run_eda()
