from sklearn.model_selection import train_test_split

from src.config import CONFIG, PROCESSED_DIR, SEED
from src.data.load import load_raw
from src.preprocessing.cleaning import drop_invalid_rows

SPLIT_NAMES = ("train", "validation", "test")


def make_split(overwrite: bool = False) -> dict:  # split data once into train / validation / test
    paths = {name: PROCESSED_DIR / f"{name}.csv" for name in SPLIT_NAMES}  # file path for each part
    if not overwrite and all(p.exists() for p in paths.values()):  # split already saved -> reuse it (keeps test fixed)
        print("Split already exists in", PROCESSED_DIR,
              "(use --overwrite to rebuild).")
        return paths

    raw = load_raw()                           # read raw data (79,330 rows)
    clean_df = drop_invalid_rows(raw)          # remove bad rows + duplicates (53,042) before splitting
    target = CONFIG["split"]["stratify_on"]    # "IsCanceled"

    train_val, test = train_test_split(        # cut 1: 20% -> test (locked until the end)
        clean_df, test_size=CONFIG["split"]["test_size"], random_state=SEED, stratify=clean_df[target])
    train, validation = train_test_split(      # cut 2: 20% of the rest -> validation (64/16/20)
        train_val, test_size=CONFIG["split"]["validation_size"], random_state=SEED, stratify=train_val[target])
    # stratify -> same cancel rate in every part | SEED -> same split every run

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)   # create data/processed if missing
    for name, part in zip(SPLIT_NAMES, (train, validation, test)):
        part.to_csv(paths[name], index=False)          # save each part as CSV

    print(
        f"Raw rows: {len(raw):,} -> after cleaning/deduplication: {len(clean_df):,}")
    for name, part in zip(SPLIT_NAMES, (train, validation, test)):
        print(
            f"  {name:<10} {len(part):>6,} rows   cancel rate {part[target].mean():.3f}")  # check: cancel rates ~equal
    return paths


if __name__ == "__main__":
    make_split()