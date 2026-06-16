import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = "data/weather.csv"
MODEL_PATH = "weather_model.pkl"
METRICS_PATH = "metrics.json"

def load_and_preprocess_data(path):
    df = pd.read_csv(path)

    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day

    df = df.dropna()

    features = ["humidity", "pressure", "wind_speed", "rainfall", "min_temp", "month", "day"]
    target = "max_temp"

    X = df[features]
    y = df[target]

    return df, X, y

def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "R2 Score": r2_score(y_test, y_pred)
    }

    print(f"\n{name}")
    print("-" * 30)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

    return metrics, y_pred

def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("Dataset not found. Run: python src/generate_sample_data.py")

    df, X, y = load_and_preprocess_data(DATA_PATH)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)
    }

    all_metrics = {}
    best_model = None
    best_score = -999

    for name, model in models.items():
        metrics, y_pred = evaluate_model(name, model, X_train, X_test, y_train, y_test)
        all_metrics[name] = metrics

        if metrics["R2 Score"] > best_score:
            best_score = metrics["R2 Score"]
            best_model = model
            best_predictions = y_pred
            best_name = name

    joblib.dump(best_model, MODEL_PATH)

    with open(METRICS_PATH, "w") as f:
        json.dump(all_metrics, f, indent=4)

    print(f"\nBest Model: {best_name}")
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")

    # Actual vs predicted graph
    os.makedirs("plots", exist_ok=True)
    plt.figure(figsize=(6, 5))
    plt.scatter(y_test, best_predictions)
    plt.xlabel("Actual Maximum Temperature")
    plt.ylabel("Predicted Maximum Temperature")
    plt.title("Actual vs Predicted Temperature")
    plt.savefig("plots/actual_vs_predicted.png", bbox_inches="tight")
    plt.close()

    print("Saved plot to plots/actual_vs_predicted.png")

if __name__ == "__main__":
    main()
