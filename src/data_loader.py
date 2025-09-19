import pandas as pd

def load_load_history(path="data/raw/Load_history.csv"):
    df = pd.read_csv(path)
    print("Load_history.csv loaded.")
    print(df.head())
    print(df.info())
    return df

def load_temperature_history(path="data/raw/temperature_history.csv"):
    df = pd.read_csv(path)
    print("temperature_history.csv loaded.")
    print(df.head())
    print(df.info())
    return df

if __name__ == "__main__":
    load_df = load_load_history()
    temp_df = load_temperature_history()