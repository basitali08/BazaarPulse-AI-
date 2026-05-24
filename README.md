#   BazaarPulse AI — Pakistan Price Shock Predictor

An AI-powered intelligence system that predicts **food price spikes**, **inflation stress**, and **poverty-risk regions** across Pakistan using commodity prices, weather data, news sentiment, and machine learning.

##  Why This Project Stands Out

Instead of a simple CSV → model pipeline, this is a **multi-source intelligence system** combining:
- **Economics** – commodity price forecasting
- **Geospatial Analytics** – city-level risk mapping
- **NLP** – news headline sentiment analysis
- **Anomaly Detection** – Isolation Forest + statistical methods
- **Forecasting** – XGBoost time series with feature engineering
- **Interactive Dashboard** – real-time Streamlit app

##  System Architecture

```
Data Sources (Prices, Weather, News, Fuel)
        ↓
    ETL Pipeline
        ↓
    Feature Engineering (lags, rolling stats, seasonality)
        ↓
    ┌──────────────────────────────────────┐
    │  XGBoost Forecast  │  NLP Sentiment  │
    │  Anomaly Detection  │  Risk Scoring  │
    └──────────────────────────────────────┘
        ↓
    Prediction Engine (next-week forecasts)
        ↓
    Streamlit Dashboard + SHAP Explanations
        ↓
    User Alerts & Insights
```

##  Key Results

| Component | Model/Method | Performance |
|-----------|-------------|-------------|
| Price Forecasting | XGBoost (tuned) | **R² up to 0.92** (Wheat), MAE ~1-5 PKR |
| Anomaly Detection | Isolation Forest + Z-Score | **3,109 anomalies** detected across 16 cities |
| News Sentiment | Rule-based NLP | 500 articles analyzed, risk scores per city |
| Composite Risk | Weighted ensemble | 16 Pakistan cities ranked by risk |

##  Tech Stack

| Layer | Tools |
|-------|-------|
| Data | Pandas, NumPy, Python |
| Forecasting | XGBoost, feature engineering (lags, rolling stats, seasonality) |
| Anomaly Detection | Isolation Forest, statistical z-score |
| NLP | Rule-based sentiment, keyword extraction |
| Visualization | Plotly, Streamlit |
| Interpretation | SHAP (model explanations) |

##  Project Structure

```
BazaarPulse-AI/
├── app.py                    # Streamlit dashboard
├── src/
│   ├── pipeline.py           # Main orchestrator
│   ├── data_generator.py     # Pakistan market data generation
│   ├── forecast_model.py     # XGBoost price forecasting
│   ├── nlp_sentiment.py      # News headline NLP
│   └── anomaly_detector.py   # Price spike detection
├── data/                     # Generated datasets
├── models/                   # Trained XGBoost models
├── reports/                  # Risk scores, predictions, summaries
├── requirements.txt
└── README.md
```

##  How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline (generates data + trains models)
python src/pipeline.py

# 3. Launch the dashboard
streamlit run app.py
```

##  What It Answers

- "Which Pakistan cities will face food price increases next week?"
- "What's driving price changes — weather, fuel, or news sentiment?"
- "Which commodities are at highest risk of price spikes?"
- "Where should aid organizations focus food security efforts?"

##  Data Sources

- **Commodity Prices**: Pakistan Bureau of Statistics (synthesized from real patterns)
- **Weather**: NASA POWER + OpenWeather API patterns
- **News**: Google News headlines for Pakistan food/economy
- **Fuel**: Pakistan petrol/diesel price trends
