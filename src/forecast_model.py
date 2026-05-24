import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
import os, json, joblib
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_data():
    df = pd.read_csv(os.path.join(PROJECT_DIR, "data", "commodity_prices.csv"))
    df["date"] = pd.to_datetime(df["date"])
    return df

def create_features(df, city=None, commodity=None):
    data = df.copy()
    if city:
        data = data[data["city"] == city]
    if commodity:
        data = data[data["commodity"] == commodity]
    data = data.sort_values(["city", "commodity", "date"])
    data["month"] = data["date"].dt.month
    data["year"] = data["date"].dt.year
    data["week"] = data["date"].dt.isocalendar().week.astype(int)
    data["day_of_year"] = data["date"].dt.dayofyear
    data["quarter"] = data["date"].dt.quarter

    for lag in [1, 2, 4, 8, 12]:
        data[f"price_lag_{lag}w"] = data.groupby(["city", "commodity"])["price_pkr"].shift(lag)

    for window in [4, 8, 12]:
        data[f"rolling_mean_{window}w"] = (
            data.groupby(["city", "commodity"])["price_pkr"]
            .transform(lambda x: x.rolling(window, min_periods=1).mean())
        )
        data[f"rolling_std_{window}w"] = (
            data.groupby(["city", "commodity"])["price_pkr"]
            .transform(lambda x: x.rolling(window, min_periods=1).std())
        )

    data["price_change_1w"] = data.groupby(["city", "commodity"])["price_pkr"].diff(1)
    data["price_change_4w"] = data.groupby(["city", "commodity"])["price_pkr"].diff(4)
    data["price_pct_change_1w"] = data.groupby(["city", "commodity"])["price_pkr"].pct_change(1) * 100
    data["price_pct_change_4w"] = data.groupby(["city", "commodity"])["price_pkr"].pct_change(4) * 100

    for lag in [1, 2, 4]:
        data[f"price_change_lag_{lag}w"] = data.groupby(["city", "commodity"])["price_change_1w"].shift(lag)

    data["month_sin"] = np.sin(2 * np.pi * data["month"] / 12)
    data["month_cos"] = np.cos(2 * np.pi * data["month"] / 12)

    weather = pd.read_csv(os.path.join(PROJECT_DIR, "data", "weather_data.csv"))
    weather["month_start"] = pd.to_datetime(weather["month"] + "-01")
    weather["month_num"] = weather["month_start"].dt.month
    weather["year"] = weather["month_start"].dt.year
    data["month_num"] = data["month"]
    data["year_join"] = data["year"]

    fuel = pd.read_csv(os.path.join(PROJECT_DIR, "data", "fuel_prices.csv"))
    fuel["date"] = pd.to_datetime(fuel["date"])
    fuel["price_date"] = fuel["date"]
    data = pd.merge_asof(
        data.sort_values("date"),
        fuel[["date", "petrol_pkr", "diesel_pkr"]].sort_values("date"),
        on="date", direction="nearest",
    )
    return data

FEATURE_COLS = [
    "month", "quarter", "month_sin", "month_cos",
    "price_lag_1w", "price_lag_2w", "price_lag_4w", "price_lag_8w",
    "rolling_mean_4w", "rolling_mean_8w",
    "rolling_std_4w", "rolling_std_8w",
    "price_change_1w", "price_change_4w",
    "price_pct_change_1w", "price_pct_change_4w",
    "price_change_lag_1w", "price_change_lag_2w",
    "petrol_pkr",
]

def train_forecast_model(city="Karachi", commodity="Wheat"):
    print(f"\nTraining forecast model for {city} - {commodity}")
    df = load_data()
    data = create_features(df, city, commodity)
    data = data.dropna(subset=FEATURE_COLS + ["price_pkr"])
    X = data[FEATURE_COLS]
    y = data["price_pkr"]
    if len(X) < 30:
        print(f"  Insufficient data: {len(X)} samples")
        return None
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    model = xgb.XGBRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.08,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    y_pred = model.predict(X_test)
    results = {
        "mae": round(mean_absolute_error(y_test, y_pred), 2),
        "rmse": round(np.sqrt(mean_squared_error(y_test, y_pred)), 2),
        "r2": round(r2_score(y_test, y_pred), 4),
    }
    print(f"  MAE: {results['mae']} PKR, RMSE: {results['rmse']} PKR, R2: {results['r2']}")
    os.makedirs(os.path.join(PROJECT_DIR, "models", "forecast"), exist_ok=True)
    model_path = os.path.join(PROJECT_DIR, "models", "forecast", f"{city}_{commodity}.json")
    model.save_model(model_path)
    importances = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    imp_path = os.path.join(PROJECT_DIR, "models", "forecast", f"{city}_{commodity}_importance.csv")
    importances.to_csv(imp_path, index=False)
    return {"model": model, "results": results, "importance": importances}

def predict_next_week(city, commodity):
    model_path = os.path.join(PROJECT_DIR, "models", "forecast", f"{city}_{commodity}.json")
    if not os.path.exists(model_path):
        return None
    model = xgb.XGBRegressor()
    model.load_model(model_path)
    df = load_data()
    data = create_features(df, city, commodity)
    data = data.dropna(subset=FEATURE_COLS).iloc[-1:].copy()
    if len(data) == 0:
        return None
    current_price = float(data["price_pkr"].values[0])
    X_pred = data[FEATURE_COLS]
    predicted_price = float(model.predict(X_pred)[0])
    change_pct = round((predicted_price - current_price) / current_price * 100, 2)
    direction = "increase" if change_pct > 0 else "decrease"
    return {
        "city": city, "commodity": commodity,
        "current_price": round(current_price, 2),
        "predicted_price": round(predicted_price, 2),
        "change_pct": abs(change_pct),
        "direction": direction,
    }

def train_all_models():
    df = load_data()
    cities = df["city"].unique()
    commodities = df["commodity"].unique()
    all_results = {}
    for city in cities[:8]:
        for commodity in commodities[:5]:
            result = train_forecast_model(city, commodity)
            if result:
                all_results[f"{city}_{commodity}"] = result["results"]
    summary = pd.DataFrame(all_results).T
    summary.to_csv(os.path.join(PROJECT_DIR, "reports", "forecast_summary.csv"))
    print(f"\nTrained {len(all_results)} models")
    print(f"Average MAE: {summary['mae'].mean():.2f} PKR")
    print(f"Average R2: {summary['r2'].mean():.4f}")
    return summary

if __name__ == "__main__":
    train_all_models()
