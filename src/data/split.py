import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from src.data.load import load_raw, PROJECT_ROOT
from src.preprocessing.cleaning import drop_invalid_rows


OUT_DIR = OUT_DIR = PROJECT_ROOT / "data" / "processed"


def make_split():
    train_path = OUT_DIR / "train.csv"
    validation_path = OUT_DIR / "validation.csv"

    test_path = OUT_DIR / "test.csv"

    if train_path.exists() or validation_path.exists() or test_path.exists():
        print("Split already exists.")
        return

    clean_df = drop_invalid_rows(load_raw())

    train_val_set, test_set = train_test_split(
        clean_df, test_size=0.2, random_state=42, stratify=clean_df["IsCanceled"])

    train_set, validation_set = train_test_split(
        train_val_set, test_size=0.2, random_state=42, stratify=train_val_set["IsCanceled"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_set.to_csv(train_path, index=False)
    validation_set.to_csv(validation_path, index=False)
    test_set.to_csv(test_path, index=False)

    print(len(train_set), len(validation_set), len(test_set))

    print(train_set["IsCanceled"].mean())
    print(validation_set["IsCanceled"].mean())
    print(test_set["IsCanceled"].mean())


if __name__ == "__main__":
    make_split()
