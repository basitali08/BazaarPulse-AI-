import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
import os, json
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def detect_price_anomalies(city=None, commodity=None):
    df = pd.read_csv(os.path.join(PROJECT_DIR, "data", "commodity_prices.csv"))
    df["date"] = pd.to_datetime(df["date"])
    if city:
        df = df[df["city"] == city]
    if commodity:
        df = df[df["commodity"] == commodity]
    df = df.sort_values(["city", "commodity", "date"])
    df["pct_change_1w"] = df.groupby(["city", "commodity"])["price_pkr"].pct_change(1) * 100
    df["pct_change_4w"] = df.groupby(["city", "commodity"])["price_pkr"].pct_change(4) * 100
    df["zscore"] = df.groupby(["city", "commodity"])["price_pkr"].transform(
        lambda x: (x - x.mean()) / x.std()
    )
    df["is_statistical_spike"] = (df["pct_change_1w"].abs() > 15) | (df["zscore"].abs() > 2.5)
    grouped = df.groupby(["city", "commodity"])
    anomaly_dfs = []
    for name, group in grouped:
        if len(group) < 20:
            continue
        features = group[["price_pkr", "pct_change_1w", "pct_change_4w"]].fillna(0)
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        iso = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
        group = group.copy()
        group["isolation_anomaly"] = iso.fit_predict(features_scaled) == -1
        group["anomaly_score"] = iso.score_samples(features_scaled)
        anomaly_dfs.append(group)
    if not anomaly_dfs:
        return pd.DataFrame()
    result = pd.concat(anomaly_dfs, ignore_index=True)
    result["is_anomaly"] = result["is_statistical_spike"] | result["isolation_anomaly"]
    event_types = []
    for _, row in result.iterrows():
        events = []
        if row["is_statistical_spike"]:
            events.append("statistical_anomaly")
        if row["isolation_anomaly"]:
            events.append("isolation_forest")
        event_types.append("|".join(events) if events else "normal")
    result["anomaly_type"] = event_types
    return result

def get_anomaly_summary(anomaly_df):
    if anomaly_df.empty:
        return pd.DataFrame()
    anomalies = anomaly_df[anomaly_df["is_anomaly"]]
    summary = anomalies.groupby("city").agg(
        anomaly_count=("is_anomaly", "sum"),
        avg_anomaly_severity=("anomaly_score", "mean"),
        commodities_affected=("commodity", "nunique"),
    ).reset_index().sort_values("anomaly_count", ascending=False)
    anomalies["abs_change"] = anomalies["pct_change_1w"].abs()
    top_events = anomalies.nlargest(10, "abs_change")[
        ["date", "city", "commodity", "price_pkr", "pct_change_1w", "anomaly_type"]
    ]
    return {"summary": summary, "top_events": top_events}

def calculate_volatility_index(city=None):
    df = pd.read_csv(os.path.join(PROJECT_DIR, "data", "commodity_prices.csv"))
    df["date"] = pd.to_datetime(df["date"])
    if city:
        df = df[df["city"] == city]
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["ym"] = df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2)
    vol = df.groupby(["ym", "city", "commodity"])["price_pkr"].std().reset_index()
    vol.rename(columns={"price_pkr": "price_volatility"}, inplace=True)
    city_vol = vol.groupby(["ym", "city"])["price_volatility"].mean().reset_index()
    city_vol["volatility_zscore"] = city_vol.groupby("city")["price_volatility"].transform(
        lambda x: (x - x.mean()) / x.std()
    )
    return city_vol.sort_values("volatility_zscore", ascending=False)

if __name__ == "__main__":
    anomalies = detect_price_anomalies()
    summary = get_anomaly_summary(anomalies)
    if not summary["summary"].empty:
        print("Anomaly detection complete!")
        print("\nTop cities by anomaly count:")
        print(summary["summary"].head(10).to_string(index=False))
        print("\nTop 5 anomaly events:")
        print(summary["top_events"].head(5).to_string(index=False))
