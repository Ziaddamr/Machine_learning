
from sklearn.model_selection import train_test_split

from src.config import CONFIG, PROCESSED_DIR, SEED
from src.data.load import load_raw
from src.preprocessing.cleaning import drop_invalid_rows

SPLIT_NAMES = ("train", "validation", "test")


def make_split(overwrite: bool = False) -> dict:
    paths = {name: PROCESSED_DIR / f"{name}.csv" for name in SPLIT_NAMES}
    if not overwrite and all(p.exists() for p in paths.values()):
        print("Split already exists in", PROCESSED_DIR,
              "(use --overwrite to rebuild).")
        return paths

    raw = load_raw()
    clean_df = drop_invalid_rows(raw)
    target = CONFIG["split"]["stratify_on"]

    train_val, test = train_test_split(
        clean_df, test_size=CONFIG["split"]["test_size"], random_state=SEED, stratify=clean_df[target])
    train, validation = train_test_split(
        train_val, test_size=CONFIG["split"]["validation_size"], random_state=SEED, stratify=train_val[target])

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in zip(SPLIT_NAMES, (train, validation, test)):
        part.to_csv(paths[name], index=False)

    print(
        f"Raw rows: {len(raw):,} -> after cleaning/deduplication: {len(clean_df):,}")
    for name, part in zip(SPLIT_NAMES, (train, validation, test)):
        print(
            f"  {name:<10} {len(part):>6,} rows   cancel rate {part[target].mean():.3f}")
    return paths


if __name__ == "__main__":
    make_split()
