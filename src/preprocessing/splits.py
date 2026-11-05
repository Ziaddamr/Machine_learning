import pandas as pd

from src.config import PROCESSED_DIR


def read_split(name: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found - run `python main.py split` first.")
    return pd.read_csv(path)
