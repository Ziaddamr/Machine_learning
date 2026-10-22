import pandas as pd
df = pd.read_csv('data/H2.csv')
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].str.strip()
