import os
import numpy as np
import pandas as pd

def generate_weather_data(rows=1000, output_path="data/weather.csv"):
    np.random.seed(42)

    dates = pd.date_range(start="2021-01-01", periods=rows, freq="D")

    month = dates.month
    day = dates.day

    # Seasonal temperature pattern
    seasonal_effect = 6 * np.sin(2 * np.pi * (month - 3) / 12)

    humidity = np.random.normal(65, 15, rows).clip(20, 100)
    pressure = np.random.normal(1010, 8, rows).clip(980, 1040)
    wind_speed = np.random.normal(12, 5, rows).clip(0, 40)
    rainfall = np.random.exponential(3, rows).clip(0, 80)

    min_temp = 22 + seasonal_effect + np.random.normal(0, 2, rows)

    # max_temp depends on min_temp and weather features
    max_temp = (
        min_temp
        + 7
        - 0.04 * humidity
        + 0.03 * (pressure - 1010)
        - 0.08 * wind_speed
        - 0.05 * rainfall
        + np.random.normal(0, 1.5, rows)
    )

    df = pd.DataFrame({
        "date": dates,
        "humidity": humidity.round(2),
        "pressure": pressure.round(2),
        "wind_speed": wind_speed.round(2),
        "rainfall": rainfall.round(2),
        "min_temp": min_temp.round(2),
        "max_temp": max_temp.round(2)
    })

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Sample dataset saved to {output_path}")

if __name__ == "__main__":
    generate_weather_data()
