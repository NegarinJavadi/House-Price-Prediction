from pathlib import Path
import joblib
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocess import prepare_data

MODELS_PATH = Path("models")

def create_linear_regression_pipeline() -> Pipeline:

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ])

def create_random_forest_pipeline() -> Pipeline:

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                                            n_estimators=200,
                                            max_depth=None,
                                            min_samples_split=2,
                                            random_state=42,
                                            n_jobs=-1))
            ])

def train_models():

    X_train, X_test, y_train, y_test = prepare_data()

    models = {
        "linear_regression": create_linear_regression_pipeline(),
        "random_forest": create_random_forest_pipeline()}

    MODELS_PATH.mkdir(parents=True, exist_ok=True)

    trained_models = {}

    for model_name, model in models.items():
        print(f"Training {model_name}...")

        model.fit(X_train, y_train)

        model_path = MODELS_PATH / f"{model_name}.pkl"
        joblib.dump(model, model_path)

        trained_models[model_name] = model

        print(f"Model saved in: {model_path}")

    return trained_models, X_test, y_test

if __name__ == "__main__":
    train_models()