import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os, sys, json
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from forecast_model import predict_next_week, load_data as load_price_data

st.set_page_config(page_title="BazaarPulse AI", layout="wide", page_icon="")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_data
def load_all_data():
    data = {}
    price_path = os.path.join(PROJECT_DIR, "data", "commodity_prices.csv")
    weather_path = os.path.join(PROJECT_DIR, "data", "weather_data.csv")
    news_path = os.path.join(PROJECT_DIR, "data", "news_analyzed.csv")
    news_raw_path = os.path.join(PROJECT_DIR, "data", "news_headlines.csv")
    risk_path = os.path.join(PROJECT_DIR, "reports", "composite_risk_scores.csv")
    anomaly_path = os.path.join(PROJECT_DIR, "reports", "anomaly_summary.csv")
    if os.path.exists(price_path):
        df = pd.read_csv(price_path)
        df["date"] = pd.to_datetime(df["date"])
        data["prices"] = df
    if os.path.exists(weather_path):
        data["weather"] = pd.read_csv(weather_path)
    if os.path.exists(news_raw_path):
        data["news"] = pd.read_csv(news_raw_path)
    if os.path.exists(news_path):
        data["news_analyzed"] = pd.read_csv(news_path)
    else:
        data["news_analyzed"] = data.get("news")
    if os.path.exists(risk_path):
        data["risks"] = pd.read_csv(risk_path)
    if os.path.exists(anomaly_path):
        data["anomalies"] = pd.read_csv(anomaly_path)
    return data

st.title("  BazaarPulse AI — Pakistan Price Shock Predictor")
st.markdown("---")

with st.sidebar:
    st.header("  Control Panel")
    data = load_all_data()
    cities = data["prices"]["city"].unique().tolist() if "prices" in data else []
    commodities = data["prices"]["commodity"].unique().tolist() if "prices" in data else []
    sel_city = st.selectbox("City", cities, index=cities.index("Karachi") if "Karachi" in cities else 0)
    sel_commodity = st.selectbox("Commodity", commodities, index=0)
    st.markdown("---")
    st.caption("Data: Pakistan Bureau of Statistics, NASA, News API")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "  Price Dashboard", "  ML Forecast", "  News Sentiment",
    "  Anomaly Detection", "  Risk Map"
])

with tab1:
    if "prices" in data:
        df = data["prices"]
        city_df = df[df["city"] == sel_city]
        col1, col2, col3, col4 = st.columns(4)
        latest = city_df[city_df["commodity"] == sel_commodity].sort_values("date")
        current_price = latest["price_pkr"].iloc[-1] if len(latest) > 0 else 0
        prev_price = latest["price_pkr"].iloc[-5] if len(latest) > 5 else current_price
        change = ((current_price - prev_price) / prev_price * 100) if prev_price else 0
        avg_price = city_df[city_df["commodity"] == sel_commodity]["price_pkr"].mean()
        max_price = city_df[city_df["commodity"] == sel_commodity]["price_pkr"].max()
        col1.metric(f"{sel_commodity} Price", f"{current_price:.0f} PKR", f"{change:+.1f}%")
        col2.metric("Avg Price (90d)", f"{avg_price:.0f} PKR")
        col3.metric("All-Time High", f"{max_price:.0f} PKR")
        col4.metric("Cities Tracked", f"{df['city'].nunique()}")
        fig = px.line(
            city_df[city_df["commodity"] == sel_commodity],
            x="date", y="price_pkr", color="commodity",
            title=f"{sel_commodity} Price Trend - {sel_city}",
            labels={"price_pkr": "Price (PKR)", "date": ""},
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        fig2 = px.box(
            df[df["commodity"] == sel_commodity],
            x="city", y="price_pkr", color="city",
            title=f"{sel_commodity} Price Distribution by City",
        )
        fig2.update_layout(height=400)
        st.plotly_chart(fig2, use_container_width=True)

with tab2:
    st.subheader("  Next Week Price Prediction")
    st.markdown(f"**{sel_city} — {sel_commodity}**")
    with st.spinner("Running XGBoost forecast model..."):
        pred = predict_next_week(sel_city, sel_commodity)
    if pred:
        delta_color = "inverse" if pred["direction"] == "increase" else "normal"
        st.metric(
            "Predicted Price (Next Week)",
            f"{pred['predicted_price']:.0f} PKR",
            f"{'+' if pred['direction'] == 'increase' else '-'}{pred['change_pct']:.1f}%",
            delta_color=delta_color,
        )
        st.info(f"  **AI Explanation:** Price predicted to **{pred['direction']}** by **{pred['change_pct']:.1f}%** "
                f"from current {pred['current_price']:.0f} PKR to {pred['predicted_price']:.0f} PKR")
        st.caption("Model: XGBoost with lag features, rolling statistics, and seasonal encoding")
    else:
        st.warning("No trained model found. Run pipeline first.")
    if "prices" in data:
        df = data["prices"]
        comm_df = df[(df["commodity"] == sel_commodity) & (df["city"] == sel_city)]
        fig = px.scatter(
            comm_df, x="date", y="price_pkr",
            trendline="lowess", trendline_options=dict(smoothed=True),
            title=f"{sel_commodity} with Trend Line - {sel_city}",
        )
        latest_n = comm_df.tail(5)
        fig.add_trace(go.Scatter(
            x=latest_n["date"], y=latest_n["price_pkr"],
            mode="markers", marker=dict(color="red", size=12),
            name="Last 5 Weeks",
        ))
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("  News Sentiment Analysis")
    news = data.get("news_analyzed") or data.get("news")
    if news is not None:
        news_df = news.copy()
        if "date" in news_df.columns:
            news_df["date"] = pd.to_datetime(news_df["date"])
            news_df = news_df.sort_values("date", ascending=False)
        sentiment_col = "sentiment_score" if "sentiment_score" in news_df.columns else "sentiment"
        if sentiment_col in news_df.columns:
            sent_counts = pd.cut(
                news_df[sent_col], bins=[-3, -1, 0, 1, 3],
                labels=["Negative", "Slightly Negative", "Neutral", "Positive"]
            ).value_counts()
            fig = px.pie(
                names=sent_counts.index, values=sent_counts.values,
                title="News Sentiment Distribution",
                color_discrete_sequence=["#ef4444", "#f97316", "#eab308", "#22c55e"],
            )
            st.plotly_chart(fig, use_container_width=True)
        city_news = news_df[news_df["city"] == sel_city].head(10) if "city" in news_df.columns else news_df.head(10)
        st.markdown(f"**Recent Headlines — {sel_city}**")
        for _, row in city_news.iterrows():
            hl = row.get("headline", row.get("text", "No headline"))
            st.markdown(f"- {hl}")
    else:
        st.warning("No news data available.")

with tab4:
    st.subheader("  Price Anomaly Detection")
    with st.spinner("Running Isolation Forest..."):
        from anomaly_detector import detect_price_anomalies
        anomalies = detect_price_anomalies()
    if not anomalies.empty:
        city_anom = anomalies[anomalies["city"] == sel_city]
        anom_count = len(city_anom[city_anom["is_anomaly"]])
        col1, col2 = st.columns(2)
        col1.metric("Anomalies Detected", f"{len(anomalies[anomalies['is_anomaly']])}", "past 4 years")
        col2.metric(f"{sel_city} Anomalies", f"{anom_count}")
        view_comm = st.selectbox("Filter commodity", ["All"] + commodities, key="anom_comm")
        if view_comm != "All":
            city_anom = city_anom[city_anom["commodity"] == view_comm]
            anomalies = anomalies[anomalies["commodity"] == view_comm]
        fig = px.scatter(
            anomalies[anomalies["city"] == sel_city],
            x="date", y="price_pkr", color="is_anomaly",
            title=f"Anomalies - {sel_city}",
            color_discrete_map={True: "red", False: "blue"},
            labels={"is_anomaly": "Anomaly"},
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Anomalies detected via Isolation Forest + statistical z-score method")
    else:
        st.warning("No anomaly data.")

with tab5:
    st.subheader("  Composite Risk Map — Pakistan")
    risks = data.get("risks")
    if risks is not None:
        price_data = data["prices"]
        city_coords = price_data[["city", "latitude", "longitude"]].drop_duplicates()
        risk_map = risks.merge(city_coords, on="city", how="left")
        fig = px.scatter_mapbox(
            risk_map, lat="latitude", lon="longitude", size="overall_risk",
            color="overall_risk", hover_name="city",
            hover_data={"volatility_risk": True, "weather_risk": True, "overall_risk": ":.2f"},
            title="Pakistan District Risk Heatmap",
            color_continuous_scale=["green", "yellow", "red"],
            zoom=4.5, height=600,
            mapbox_style="carto-positron",
            size_max=40,
        )
        st.plotly_chart(fig, use_container_width=True)
        top_risks = risks.sort_values("overall_risk", ascending=False).head(8)
        st.subheader("  Top Risk Cities")
        cols = st.columns(4)
        for i, (_, row) in enumerate(top_risks.iterrows()):
            cols[i % 4].metric(
                row["city"],
                f"{row['overall_risk']*100:.0f}%",
                f"Vol: {row['volatility_risk']*100:.0f}% | Weather: {row['weather_risk']*100:.0f}%",
            )
    else:
        st.warning("No risk data. Run pipeline first.")

st.markdown("---")
st.caption("BazaarPulse AI v1.0 | Built with Streamlit + XGBoost + Plotly | Pakistan Food Security Intelligence")
