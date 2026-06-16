import os
import json
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "weather_model.pkl"
METRICS_PATH = "metrics.json"

st.set_page_config(page_title="Weather Temperature Prediction", page_icon="🌤️")

st.title("🌤️ Weather Temperature Prediction")
st.write("Predict the maximum daily temperature using supervised machine learning.")

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found. First run: python src/train_model.py")
    st.stop()

model = joblib.load(MODEL_PATH)

st.sidebar.header("Enter Weather Details")

humidity = st.sidebar.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=65.0)
pressure = st.sidebar.number_input("Pressure (hPa)", min_value=900.0, max_value=1100.0, value=1010.0)
wind_speed = st.sidebar.number_input("Wind Speed (km/h)", min_value=0.0, max_value=150.0, value=12.0)
rainfall = st.sidebar.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=2.0)
min_temp = st.sidebar.number_input("Minimum Temperature (°C)", min_value=-20.0, max_value=60.0, value=25.0)
month = st.sidebar.number_input("Month", min_value=1, max_value=12, value=5)
day = st.sidebar.number_input("Day", min_value=1, max_value=31, value=17)

input_data = pd.DataFrame({
    "humidity": [humidity],
    "pressure": [pressure],
    "wind_speed": [wind_speed],
    "rainfall": [rainfall],
    "min_temp": [min_temp],
    "month": [month],
    "day": [day]
})

st.subheader("Input Data")
st.dataframe(input_data)

if st.button("Predict Maximum Temperature"):
    prediction = model.predict(input_data)[0]
    st.success(f"Predicted Maximum Temperature: {prediction:.2f} °C")

st.subheader("Model Information")

if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)

    st.write("Model comparison metrics:")
    st.json(metrics)

st.subheader("Project Explanation")
st.write("""
This project uses supervised machine learning because the model learns from historical weather data where the correct maximum temperature is already known.

The input features are humidity, pressure, wind speed, rainfall, minimum temperature, month, and day.

The target variable is maximum temperature.
""")
