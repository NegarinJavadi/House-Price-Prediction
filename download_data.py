from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_california_housing

DATA_PATH = Path("data/housing.csv")

def download_dataset() -> pd.DataFrame:

    dataset = fetch_california_housing(as_frame=True)

    dataframe = dataset.frame.copy()

    dataframe.rename( columns={"MedHouseVal": "target_price"}, inplace=True)

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(DATA_PATH, index=False)

    print(f"Dataset saved in: {DATA_PATH}")
    print(f"Dataset shape: {dataframe.shape}")

    return dataframe

if __name__ == "__main__":
    download_dataset()