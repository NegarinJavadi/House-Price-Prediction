from pathlib import Path
import joblib
import pandas as pd

MODEL_PATH = Path("models/random_forest.pkl")

FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
    "rooms_per_household",
    "bedroom_ratio",
    "population_per_occupant"]

def load_model():
    #trained Random Forest model.

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file was not found: {MODEL_PATH}\n")

    return joblib.load(MODEL_PATH)

def create_input_dataframe(median_income: float, house_age: float, average_rooms: float, 
                           average_bedrooms: float, population: float, average_occupancy: float, 
                           latitude: float, longitude: float) -> pd.DataFrame:

    if average_rooms <= 0:
        raise ValueError("Average rooms must be greater than zero.")

    if average_occupancy <= 0:
        raise ValueError("Average occupancy must be greater than zero.")

    bedroom_ratio = average_bedrooms / average_rooms
    population_per_occupant = population / average_occupancy

    input_data = {
        "MedInc": median_income,
        "HouseAge": house_age,
        "AveRooms": average_rooms,
        "AveBedrms": average_bedrooms,
        "Population": population,
        "AveOccup": average_occupancy,
        "Latitude": latitude,
        "Longitude": longitude,
        "rooms_per_household": average_rooms,
        "bedroom_ratio": bedroom_ratio,
        "population_per_occupant": population_per_occupant}

    return pd.DataFrame([input_data], columns=FEATURE_COLUMNS)

def predict_price(input_dataframe: pd.DataFrame) -> float:

    model = load_model()

    prediction = model.predict(input_dataframe)[0]

    price_in_dollars = prediction * 100_000

    return price_in_dollars

def read_float(prompt: str) -> float:

    while True:
        user_input = input(prompt).strip()

        try:
            return float(user_input)
        except ValueError:
            print("Please enter a valid number.")

def main() -> None:

    print("=" * 60)
    print("California House Price Prediction")
    print("=" * 60)

    median_income = read_float("Median income, for example 8.3: ")

    house_age = read_float("House age, for example 41: ")

    average_rooms = read_float("Average rooms per household, for example 6.9: ")

    average_bedrooms = read_float("Average bedrooms per household, for example 1.0: ")

    population = read_float("Block population, for example 322: ")

    average_occupancy = read_float("Average household occupancy, for example 2.5: ")

    latitude = read_float("Latitude, for example 37.88: ")

    longitude = read_float("Longitude, for example -122.23: ")

    input_dataframe = create_input_dataframe(
        median_income=median_income,
        house_age=house_age,
        average_rooms=average_rooms,
        average_bedrooms=average_bedrooms,
        population=population,
        average_occupancy=average_occupancy,
        latitude=latitude,
        longitude=longitude)

    predicted_price = predict_price(input_dataframe)

    print("\n" + "=" * 60)
    print(f"Predicted house price: ${predicted_price:,.2f}")
    print("=" * 60)

if __name__ == "__main__":
    main()