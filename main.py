from src.data_analysis import run_analysis
from src.download_data import download_dataset
from src.evaluate import evaluate_models
from src.train import train_models

def main() -> None:

    print("=" * 60)
    print("Step 1: Downloading dataset")
    print("=" * 60)
    download_dataset()

    print("\n" + "=" * 60)
    print("Step 2: Exploratory data analysis")
    print("=" * 60)
    run_analysis()

    print("\n" + "=" * 60)
    print("Step 3: Training models")
    print("=" * 60)
    train_models()

    print("\n" + "=" * 60)
    print("Step 4: Evaluating models")
    print("=" * 60)
    evaluate_models()

    print("\nProject completed successfully.")

if __name__ == "__main__":
    main()