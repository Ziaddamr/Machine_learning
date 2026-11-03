import pandas as pd

from src.data.load import PROJECT_ROOT


PROCESSED = PROJECT_ROOT / "data" / "processed"


def read_split(name: str) -> pd.DataFrame:
    """name: 'train', 'validation' or 'test'."""
    return pd.read_csv(PROCESSED / f"{name}.csv")
