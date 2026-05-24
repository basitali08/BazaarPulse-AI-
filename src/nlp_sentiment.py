import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
import os, json, re
from datetime import datetime

try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SENTIMENT_LABELS = {2: "positive", 1: "slightly_positive", 0: "neutral", -1: "slightly_negative", -2: "negative"}
KEYWORDS = {
    "supply_disruption": ["flood", "transport strike", "shortage", "supply chain", "blockade", "protest"],
    "price_shock": ["surge", "spike", "skyrocket", "soar", "jump", "record high"],
    "inflation": ["inflation", "price hike", "expensive", "unaffordable"],
    "government_action": ["subsidy", "import", "price control", "stabilize", "intervention"],
    "crisis": ["emergency", "crisis", "famine", "hunger", "warning"],
}

def analyze_sentiment(headlines_df=None):
    if headlines_df is None:
        path = os.path.join(PROJECT_DIR, "data", "news_headlines.csv")
        if not os.path.exists(path):
            return None
        headlines_df = pd.read_csv(path)
    df = headlines_df.copy()
    df["sentiment_score"] = df["headline"].apply(rule_based_sentiment)
    df["sentiment_label"] = df["sentiment_score"].map(SENTIMENT_LABELS)

    for category, words in KEYWORDS.items():
        df[category] = df["headline"].apply(
            lambda h: 1 if any(w in h.lower() for w in words) else 0
        )

    df["negativity_score"] = (-df["sentiment_score"] / 2).clip(0, 1)
    df["date"] = pd.to_datetime(df["date"])
    df.to_csv(os.path.join(PROJECT_DIR, "data", "news_analyzed.csv"), index=False)
    return df

def rule_based_sentiment(headline):
    hl = headline.lower()
    score = 0
    positive_patterns = ["drop", "fall", "decline", "bumper", "subsidy", "import", "stabilize", "low"]
    negative_patterns = ["surge", "spike", "soar", "shortage", "crisis", "emergency", "protest",
                         "flood", "drought", "heatwave", "strike", "inflation", "warning"]
    for p in positive_patterns:
        if p in hl:
            score += 1
    for p in negative_patterns:
        if p in hl:
            score -= 1
    return max(-2, min(2, score))

def extract_events(news_df):
    events = []
    for _, row in news_df.iterrows():
        hl = row["headline"].lower()
        for category, words in KEYWORDS.items():
            for w in words:
                if w in hl:
                    events.append({
                        "date": row["date"], "city": row["city"],
                        "commodity": row["commodity"], "event_type": category,
                        "trigger_word": w, "headline": row["headline"],
                        "negativity": (2 - abs(row.get("sentiment_score", 0))) / 2,
                    })
                    break
    return pd.DataFrame(events) if events else pd.DataFrame()

def city_risk_scores(analyzed_df):
    df = analyzed_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    recent = df[df["date"] >= df["date"].max() - pd.Timedelta(days=90)]
    risk = recent.groupby("city").agg(
        avg_sentiment=("sentiment_score", "mean"),
        negative_articles=("sentiment_score", lambda x: (x < 0).sum()),
        total_articles=("sentiment_score", "count"),
        supply_risk=("supply_disruption", "sum"),
        price_shock=("price_shock", "sum"),
    ).reset_index()
    risk["negativity_ratio"] = risk["negative_articles"] / risk["total_articles"].clip(1)
    risk["headline_risk_score"] = (
        risk["negativity_ratio"] * 0.4 +
        (risk["supply_risk"] / risk["total_articles"].clip(1)) * 0.3 +
        (risk["price_shock"] / risk["total_articles"].clip(1)) * 0.3
    ).clip(0, 1)
    return risk.sort_values("headline_risk_score", ascending=False)

if __name__ == "__main__":
    df = pd.read_csv(os.path.join(PROJECT_DIR, "data", "news_headlines.csv"))
    analyzed = analyze_sentiment(df)
    print(f"Analyzed {len(analyzed)} articles")
    risks = city_risk_scores(analyzed)
    print("\nTop cities by news-driven risk:")
    print(risks[["city", "headline_risk_score", "negative_articles"]].head(10).to_string(index=False))
