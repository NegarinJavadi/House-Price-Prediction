from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DATA_PATH = Path("data/housing.csv")
FIGURES_PATH = Path("reports/figures")

def load_data() -> pd.DataFrame:

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} was not found. ")

    return pd.read_csv(DATA_PATH)

def show_basic_information(dataframe: pd.DataFrame) -> None:

    print("\nFirst five rows:")
    print(dataframe.head())

    print("\nDataset shape:")
    print(dataframe.shape)

    print("\nColumn information:")
    dataframe.info()

    print("\nStatistical summary:")
    print(dataframe.describe())

    print("\nMissing values:")
    print(dataframe.isnull().sum())

    print("\nDuplicate rows:")
    print(dataframe.duplicated().sum())

def plot_target_distribution(dataframe: pd.DataFrame) -> None:

    FIGURES_PATH.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))

    sns.histplot(data=dataframe, x="target_price", bins=40, kde=True)

    plt.title("House Price Distribution")
    plt.xlabel("Median House Price")
    plt.ylabel("Count")
    plt.tight_layout()

    output_path = FIGURES_PATH / "target_distribution.png"
    plt.savefig(output_path)
    plt.close()

    print(f"Target distribution saved in: {output_path}")

def plot_correlation_matrix(dataframe: pd.DataFrame) -> None:

    FIGURES_PATH.mkdir(parents=True, exist_ok=True)

    correlation_matrix = dataframe.corr(numeric_only=True)

    plt.figure(figsize=(12, 9))

    sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm")

    plt.title("Feature Correlation Matrix")
    plt.tight_layout()

    output_path = FIGURES_PATH / "correlation_matrix.png"
    plt.savefig(output_path)
    plt.close()

    print(f"Correlation matrix saved in: {output_path}")

def run_analysis() -> None:
    dataframe = load_data()

    show_basic_information(dataframe)
    plot_target_distribution(dataframe)
    plot_correlation_matrix(dataframe)

if __name__ == "__main__":
    run_analysis()