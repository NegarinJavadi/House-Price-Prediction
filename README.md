House Price Prediction:

A simple Machine Learning project that predicts house prices using the California Housing dataset.

Run the Project:

python main.py

This will:

1. Download the dataset
2. Analyze the data
3. Preprocess the data
4. Train the models
5. Evaluate the models
6. Save the trained models

Train Only:

python -m src.train

Evaluate Models:

python -m src.evaluate

Predict a New House Price:

python -m src.predict

Models:
This project trains two regression models;

* Linear Regression
* Random Forest Regressor

Evaluation Metrics:
The models are evaluated using;

* MAE (Mean Absolute Error)
* RMSE (Root Mean Squared Error)
* R² Score



