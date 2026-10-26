import pandas as pd

def load_raw(path="data/H2.csv"):
    df = pd.read_csv(path)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()
    return df