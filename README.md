# Weather Temperature Prediction using Supervised Machine Learning

This project predicts the **maximum daily temperature** using weather features such as humidity, pressure, wind speed, rainfall, minimum temperature, month, and day.

## Project Type

Supervised Machine Learning - Regression

## Models Used

- Linear Regression
- Ridge Regression
- Random Forest Regressor

## Target Variable

`max_temp`

## Features Used

- humidity
- pressure
- wind_speed
- rainfall
- min_temp
- month
- day

## Folder Structure

```text
weather_temperature_prediction/
│
├── data/
│   └── weather.csv
│
├── notebooks/
│   └── weather_prediction.ipynb
│
├── src/
│   ├── generate_sample_data.py
│   └── train_model.py
│
├── app.py
├── requirements.txt
└── README.md
```

## How to Run

### 1. Install libraries

```bash
pip install -r requirements.txt
```

### 2. Generate sample dataset

```bash
python src/generate_sample_data.py
```

### 3. Train the model

```bash
python src/train_model.py
```

### 4. Run Streamlit app

```bash
streamlit run app.py
```

## Output

The app predicts daily maximum temperature in °C.

Example:

```text
Humidity = 65
Pressure = 1010
Wind speed = 12
Rainfall = 2
Minimum temperature = 25
Month = 5
Day = 17

Predicted Maximum Temperature = 34.2 °C
```

## Evaluation Metrics

The project uses:

- MAE
- RMSE
- R² Score

## Resume Line

Built a supervised machine learning model to predict daily maximum temperature using weather features, comparing Linear Regression, Ridge Regression, and Random Forest Regressor, and deployed the final model using Streamlit.
