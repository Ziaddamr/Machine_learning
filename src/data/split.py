import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from src.data.load import load_raw

OUT_DIR = Path("data/processed")


def make_split():
    train_path = OUT_DIR / "train.csv"
    test_path = OUT_DIR / "test.csv"

    if train_path.exists() or test_path.exists():
        print("Split already exists.")
        return

    df = load_raw()
    df = df.drop_duplicates()

    train_set, test_set = train_test_split(  df, test_size=0.2, random_state=42, stratify=df["IsCanceled"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_set.to_csv(train_path, index=False)
    test_set.to_csv(test_path, index=False)

    print(len(train_set), len(test_set))
    print(train_set["IsCanceled"].mean(), test_set["IsCanceled"].mean())


if __name__ == "__main__":
    make_split()