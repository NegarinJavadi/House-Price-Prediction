from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/housing.csv")
TARGET_COLUMN = "target_price"

def load_data() -> pd.DataFrame:

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} was not found. ")

    return pd.read_csv(DATA_PATH)

def remove_duplicates(dataframe: pd.DataFrame) -> pd.DataFrame:

    return dataframe.drop_duplicates().copy()

def handle_missing_values(dataframe: pd.DataFrame) -> pd.DataFrame:

    processed_dataframe = dataframe.copy()

    numerical_columns = processed_dataframe.select_dtypes(include=np.number).columns

    for column in numerical_columns:
        median_value = processed_dataframe[column].median()

        processed_dataframe[column] = (processed_dataframe[column].fillna(median_value))

    return processed_dataframe

def create_features(dataframe: pd.DataFrame) -> pd.DataFrame:

    processed_dataframe = dataframe.copy()

    # Average number of rooms per household.
    processed_dataframe["rooms_per_household"] = (processed_dataframe["AveRooms"])

    # Average number of bedrooms compared with rooms.
    processed_dataframe["bedroom_ratio"] = (processed_dataframe["AveBedrms"] / processed_dataframe["AveRooms"].replace(0, np.nan))

    # Population relative to the number of occupants.
    processed_dataframe["population_per_occupant"] = (processed_dataframe["Population"] / processed_dataframe["AveOccup"].replace(0, np.nan))

    processed_dataframe.replace([np.inf, -np.inf], np.nan, inplace=True)

    return handle_missing_values(processed_dataframe)

def prepare_data(test_size: float = 0.2, random_state: int = 42):

    dataframe = load_data()
    dataframe = remove_duplicates(dataframe)
    dataframe = handle_missing_values(dataframe)
    dataframe = create_features(dataframe)

    features = dataframe.drop(columns=[TARGET_COLUMN])
    target = dataframe[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=test_size, random_state=random_state)

    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = prepare_data()

    print(f"Training features shape: {X_train.shape}")
    print(f"Test features shape: {X_test.shape}")
    print(f"Training target shape: {y_train.shape}")
    print(f"Test target shape: {y_test.shape}")