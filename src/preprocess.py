import pandas as pd

def preprocess_load_history(path="data/raw/Load_history.csv"):
    df = pd.read_csv(path)
    # Remove commas and convert to float
    hour_cols = [f"h{i}" for i in range(1, 25)]
    for col in hour_cols:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce")
    return df

def preprocess_temperature_history(path="data/raw/temperature_history.csv"):
    df = pd.read_csv(path)
    # Already mostly numeric, but ensure correct dtype
    hour_cols = [f"h{i}" for i in range(1, 25)]
    for col in hour_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

if __name__ == "__main__":
    load_df = preprocess_load_history()
    temp_df = preprocess_temperature_history()
    print(load_df.head())
    print(load_df.dtypes)
    print(temp_df.head())
    print(temp_df.dtypes)

    load_df.to_csv("data/processed/Load_history_clean.csv", index=False)
temp_df.to_csv("data/processed/temperature_history_clean.csv", index=False)