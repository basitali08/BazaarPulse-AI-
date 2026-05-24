"""
BazaarPulse AI - Main Pipeline
Orchestrates: data generation, forecasting, NLP, anomaly detection, risk scoring
"""
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
import os, sys, json, time
from datetime import datetime, timedelta

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from data_generator import generate_price_data, generate_weather_data, generate_news_data, generate_fuel_data
from forecast_model import train_forecast_model, predict_next_week, FEATURE_COLS
from nlp_sentiment import analyze_sentiment, city_risk_scores, extract_events
from anomaly_detector import detect_price_anomalies, get_anomaly_summary, calculate_volatility_index

class BazaarPulsePipeline:
    def __init__(self):
        self.results = {}
        self.start_time = time.time()

    def run(self, generate_data=True):
        print("=" * 60)
        print("  BazaarPulse AI - Pakistan Price Shock Predictor")
        print("=" * 60)
        if generate_data:
            self._step("Generating Pakistan market data...", self._generate_data)
        self._step("Training forecast models...", self._train_models)
        self._step("Analyzing news sentiment...", self._analyze_news)
        self._step("Detecting anomalies...", self._detect_anomalies)
        self._step("Computing risk scores...", self._compute_risk)
        self._step("Generating predictions...", self._generate_predictions)
        self._save_results()
        elapsed = time.time() - self.start_time
        print(f"\nPipeline complete in {elapsed:.1f}s")
        return self.results

    def _step(self, description, func):
        print(f"\n[{description}]")
        try:
            func()
        except Exception as e:
            print(f"  ERROR: {e}")

    def _generate_data(self):
        generate_price_data()
        generate_weather_data()
        generate_news_data()
        generate_fuel_data()

    def _train_models(self):
        df = pd.read_csv(os.path.join(PROJECT_DIR, "data", "commodity_prices.csv"))
        cities = df["city"].unique()[:6]
        commodities = df["commodity"].unique()[:4]
        results = []
        for city in cities:
            for commodity in commodities:
                r = train_forecast_model(city, commodity)
                if r:
                    results.append({
                        "city": city, "commodity": commodity,
                        "mae": r["results"]["mae"], "rmse": r["results"]["rmse"],
                        "r2": r["results"]["r2"],
                    })
        self.results["forecast_models"] = len(results)
        pd.DataFrame(results).to_csv(os.path.join(PROJECT_DIR, "reports", "model_performance.csv"), index=False)
        print(f"  Trained {len(results)} models")

    def _analyze_news(self):
        news_path = os.path.join(PROJECT_DIR, "data", "news_headlines.csv")
        if os.path.exists(news_path):
            df = pd.read_csv(news_path)
            analyzed = analyze_sentiment(df)
            if analyzed is not None:
                risks = city_risk_scores(analyzed)
                risks.to_csv(os.path.join(PROJECT_DIR, "reports", "news_risk_scores.csv"), index=False)
                self.results["news_analyzed"] = len(analyzed)

    def _detect_anomalies(self):
        anomalies = detect_price_anomalies()
        if not anomalies.empty:
            summary = get_anomaly_summary(anomalies)
            if not summary["summary"].empty:
                summary["summary"].to_csv(
                    os.path.join(PROJECT_DIR, "reports", "anomaly_summary.csv"), index=False
                )
                summary["top_events"].to_csv(
                    os.path.join(PROJECT_DIR, "reports", "top_anomalies.csv"), index=False
                )
                self.results["anomalies_detected"] = int(summary["summary"]["anomaly_count"].sum())
        vol = calculate_volatility_index()
        vol.to_csv(os.path.join(PROJECT_DIR, "reports", "volatility_index.csv"), index=False)
        print(f"  Anomalies detected: {self.results.get('anomalies_detected', 0)}")

    def _compute_risk(self):
        price_df = pd.read_csv(os.path.join(PROJECT_DIR, "data", "commodity_prices.csv"))
        weather_df = pd.read_csv(os.path.join(PROJECT_DIR, "data", "weather_data.csv"))
        recent = price_df[pd.to_datetime(price_df["date"]) >= datetime.now() - timedelta(days=90)]
        risk_scores = recent.groupby("city").agg(
            avg_price=("price_pkr", "mean"),
            price_volatility=("price_pkr", "std"),
            max_price=("price_pkr", "max"),
        ).reset_index()
        risk_scores["volatility_risk"] = (
            (risk_scores["price_volatility"] - risk_scores["price_volatility"].min()) /
            (risk_scores["price_volatility"].max() - risk_scores["price_volatility"].min() + 1)
        )
        weather_risk = weather_df.groupby("city")[["flood_alert", "heatwave_alert"]].sum().reset_index()
        weather_risk.columns = ["city", "flood_days", "heatwave_days"]
        weather_risk["weather_risk"] = (
            (weather_risk["flood_days"] + weather_risk["heatwave_days"]) /
            (weather_risk["flood_days"].max() + weather_risk["heatwave_days"].max() + 1)
        )
        risk = risk_scores.merge(weather_risk, on="city", how="left")
        risk["weather_risk"] = risk["weather_risk"].fillna(0)
        risk["overall_risk"] = (risk["volatility_risk"] * 0.6 + risk["weather_risk"] * 0.4).clip(0, 1)
        risk = risk.sort_values("overall_risk", ascending=False)
        risk.to_csv(os.path.join(PROJECT_DIR, "reports", "composite_risk_scores.csv"), index=False)
        self.results["risk_cities"] = len(risk)
        print(f"  Risk scores computed for {len(risk)} cities")

    def _generate_predictions(self):
        df = pd.read_csv(os.path.join(PROJECT_DIR, "data", "commodity_prices.csv"))
        cities = df["city"].unique()[:6]
        commodities = df["commodity"].unique()[:4]
        predictions = []
        for city in cities:
            for commodity in commodities:
                pred = predict_next_week(city, commodity)
                if pred:
                    predictions.append(pred)
        if predictions:
            pd.DataFrame(predictions).to_csv(
                os.path.join(PROJECT_DIR, "reports", "weekly_predictions.csv"), index=False
            )
            self.results["predictions"] = len(predictions)

    def _save_results(self):
        path = os.path.join(PROJECT_DIR, "reports", "pipeline_results.json")
        with open(path, "w") as f:
            json.dump(self.results, f, indent=2, default=str)
        print(f"  Results saved to reports/")

if __name__ == "__main__":
    pipeline = BazaarPulsePipeline()
    results = pipeline.run(generate_data=True)
