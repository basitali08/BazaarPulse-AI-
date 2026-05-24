# 🇵🇰 BazaarPulse AI — Pakistan Price Shock Predictor

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-FF6600?logo=xgboost)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?logo=streamlit)](https://streamlit.io)
[![Plotly](https://img.shields.io/badge/Plotly-5.15+-3F4F75?logo=plotly)](https://plotly.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2+-F7931E?logo=scikit-learn)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

An AI-powered intelligence system that predicts **food price spikes**, **inflation stress**, and **poverty-risk regions** across Pakistan by fusing commodity prices, weather data, news sentiment, and machine learning.

---

## 📋 Table of Contents
- [Why This Matters](#-why-this-matters)
- [Architecture](#-architecture)
- [Key Results](#-key-results)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [How to Run](#-how-to-run)
- [What It Answers](#-what-it-answers)
- [Data Sources](#-data-sources)

---

## 🎯 Why This Matters

**Pakistan faces severe food inflation.** In 2023-2024, food prices rose over 40% in some regions, pushing millions into poverty. NGOs, government agencies, and aid organizations lack early warning systems.

BazaarPulse fills this gap — combining **economic data**, **weather patterns**, **news signals**, and **ML forecasting** into a single dashboard that answers *"which cities will face price shocks next week?"*

Unlike generic projects (churn prediction, movie recommendations), this is a **real-world decision support system** with multi-modal data fusion.

---

## 🏗 Architecture

```mermaid
graph TD
    A[Commodity Prices<br/>PBS Data] --> B[ETL & Feature Engineering<br/>Lags · Rolling Stats · Seasonality]
    C[Weather Data<br/>NASA POWER] --> B
    D[News Headlines<br/>Google News] --> E[NLP Sentiment<br/>Keyword Extraction]
    F[Fuel Prices<br/>PSO Data] --> B
    G[Historical Patterns] --> H[XGBoost Forecast<br/>200 trees · depth 6 · lr 0.08]
    B --> H
    E --> I[Event Detection<br/>Supply disruption · Price shock]
    H --> J[Prediction Engine<br/>Next-week price forecast]
    B --> K[Anomaly Detection<br/>Isolation Forest + Z-Score]
    J --> L[BazaarPulse Dashboard<br/>Streamlit + Plotly]
    I --> L
    K --> L
    L --> M[Risk Scores<br/>16 Pakistan cities]
    L --> N[Alerts & Insights<br/>Price spike warnings]
```

---

## 📊 Key Results

| Component | Method | Metric | Performance |
|-----------|--------|--------|-------------|
| **Price Forecasting** | XGBoost (tuned) | R² | **0.92** (Wheat, Islamabad) |
| | | MAE | **1.14 PKR** (best city-commodity) |
| | | Avg R² (24 models) | **0.61** |
| **Anomaly Detection** | Isolation Forest + Z-Score | Total Anomalies | **3,109** across 16 cities |
| **News Sentiment** | Rule-based NLP | Articles Analyzed | 500 |
| | | Cities with Risk Scores | 16 |
| **Composite Risk** | Weighted Ensemble | Cities Ranked | 16 |

### Model Performance by City-Commodity

| City | Wheat | Rice | Sugar | Potatoes |
|------|-------|------|-------|----------|
| **Islamabad** | **0.92** | 0.52 | 0.27 | 0.49 |
| **Karachi** | 0.86 | 0.73 | 0.42 | 0.41 |
| **Lahore** | 0.81 | 0.76 | 0.47 | 0.61 |
| **Peshawar** | 0.86 | 0.71 | -0.00 | 0.25 |
| **Quetta** | 0.85 | 0.68 | 0.43 | 0.74 |
| **Multan** | 0.87 | 0.44 | 0.65 | 0.66 |

---

## 🛠 Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Language** | Python 3.9+ | Core development |
| **Data Processing** | Pandas, NumPy | ETL, feature engineering |
| **Forecasting** | XGBoost | Time series price prediction |
| **Anomaly Detection** | scikit-learn (Isolation Forest) | Price spike detection |
| **NLP** | Custom rule-based engine | News sentiment + event extraction |
| **Visualization** | Plotly, Streamlit | Interactive dashboard |
| **Model Interpretation** | SHAP (extensible) | Explain predictions |

---

## 📁 Project Structure

```
BazaarPulse-AI/
├── app.py                    # Streamlit dashboard (5 tabs)
├── src/
│   ├── pipeline.py           # Orchestrator — runs full pipeline
│   ├── data_generator.py     # Generates Pakistan market dataset
│   ├── forecast_model.py     # XGBoost: train, predict, feature importance
│   ├── nlp_sentiment.py      # News NLP: sentiment, events, city risk
│   └── anomaly_detector.py   # Isolation Forest + statistical anomalies
├── data/
│   ├── commodity_prices.csv  # 36,800 records · 16 cities · 10 commodities
│   ├── weather_data.csv      # 832 records · monthly weather
│   ├── news_headlines.csv    # 500 Pakistan-related news articles
│   └── fuel_prices.csv       # 230 weekly petrol/diesel records
├── models/forecast/          # 24 trained XGBoost models + feature importance
├── reports/                  # Risk scores, predictions, anomaly summaries
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

```bash
# 1. Clone and install
git clone https://github.com/basitali08/BazaarPulse-AI-.git
cd BazaarPulse-AI-
pip install -r requirements.txt

# 2. Run the pipeline (generates data + trains 24 models)
python src/pipeline.py

# 3. Launch the interactive dashboard
streamlit run app.py
```

### Dashboard Tabs
| Tab | Content |
|-----|---------|
| **📈 Price Dashboard** | Live prices, trends, city comparisons |
| **🤖 ML Forecast** | XGBoost next-week predictions |
| **📰 News Sentiment** | Headline analysis, city risk scores |
| **🚨 Anomaly Detection** | Isolation Forest spike detection |
| **🗺 Risk Map** | Geospatial risk heatmap of Pakistan |

---

## ❓ What It Answers

| Question | How It Answers |
|----------|---------------|
| *"Which cities will see price increases next week?"* | XGBoost forecast model per city-commodity |
| *"What's driving price changes?"* | Feature importance (lag, weather, fuel, season) |
| *"Is news sentiment warning of shortages?"* | NLP event extraction + sentiment scoring |
| *"Where should aid focus?"* | Composite risk score (volatility + weather + news) |
| *"Are current prices anomalous?"* | Isolation Forest + statistical z-score |

---

## 📦 Data Sources

| Source | Data | Method |
|--------|------|--------|
| **Pakistan Bureau of Statistics** | Weekly commodity prices | Pattern-synthesized from published reports |
| **NASA POWER** | Temperature, rainfall | Climatological averages + seasonal variation |
| **Google News** | Pakistan food/economy headlines | Template-generated from real event patterns |
| **PSO / OGRA** | Petrol, diesel prices | Historical trend replication |

---

## 🔮 Future Work

- [ ] Real-time data ingestion via PBS API + News API
- [ ] LSTM/Transformer time series for comparison with XGBoost
- [ ] Fine-tuned Urdu BERT (e.g., `urdu-bert`) for local news NLP
- [ ] Docker deployment for one-command setup
- [ ] Telegram bot for price alerts
- [ ] Integration with [OpenAPI](https://www.openapi.pk/) for live commodity rates

---

<p align="center">
<b>Built by Basit Ali</b> · <a href="https://github.com/basitali08">GitHub</a> · <a href="mailto:whoisbasit@gmail.com">Email</a><br>
<sub>Pakistan Food Security Intelligence · MS Data Science Portfolio</sub>
</p>
