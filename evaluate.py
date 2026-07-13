from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score)
from src.preprocess import prepare_data

MODELS_PATH = Path("models")
FIGURES_PATH = Path("reports/figures")

def calculate_metrics(y_true, y_pred) -> dict:

    #regression evaluation metrics.

    mae = mean_absolute_error(y_true, y_pred)

    rmse = mean_squared_error(y_true, y_pred) ** 0.5

    r2 = r2_score(y_true, y_pred)

    return {"MAE": mae, "RMSE": rmse, "R2": r2}

def plot_actual_vs_predicted(y_true, y_pred, model_name: str) -> None:

    FIGURES_PATH.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))

    sns.scatterplot(x=y_true, y=y_pred, alpha=0.5)

    minimum_value = min(y_true.min(), y_pred.min())
    maximum_value = max(y_true.max(), y_pred.max())

    plt.plot([minimum_value, maximum_value], [minimum_value, maximum_value], linestyle="--")

    plt.title(f"Actual vs Predicted - {model_name}")
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.tight_layout()

    output_path = (FIGURES_PATH / f"{model_name}_actual_vs_predicted.png")

    plt.savefig(output_path)
    plt.close()

    print(f"Prediction chart saved in: {output_path}")

def evaluate_models() -> pd.DataFrame:

    _, X_test, _, y_test = prepare_data()

    model_names = ["linear_regression", "random_forest"]

    results = []

    for model_name in model_names:
        model_path = MODELS_PATH / f"{model_name}.pkl"

        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path} was not found. ")

        model = joblib.load(model_path)
        predictions = model.predict(X_test)

        metrics = calculate_metrics(y_true=y_test, y_pred=predictions)

        metrics["model"] = model_name
        results.append(metrics)

        plot_actual_vs_predicted(y_true=y_test, y_pred=predictions, model_name=model_name)

    results_dataframe = pd.DataFrame(results)

    results_dataframe = results_dataframe[["model", "MAE", "RMSE", "R2"]]

    print("\nModel comparison:")
    print(results_dataframe)

    results_path = Path("reports/model_results.csv")
    results_dataframe.to_csv(results_path, index=False)

    print(f"\nResults saved in: {results_path}")

    return results_dataframe

if __name__ == "__main__":
    evaluate_models()