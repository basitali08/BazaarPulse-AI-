import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

CITIES = ["Karachi", "Lahore", "Islamabad", "Peshawar", "Quetta", "Multan", "Faisalabad", "Hyderabad"]
COMMODITIES = ["Wheat", "Rice", "Sugar", "Potatoes", "Onions", "Tomatoes", "Cooking Oil", "Chicken", "Milk", "Eggs"]
PROVINCES = {"Karachi": "Sindh", "Hyderabad": "Sindh", "Lahore": "Punjab", "Faisalabad": "Punjab",
             "Multan": "Punjab", "Peshawar": "KPK", "Islamabad": "ICT", "Quetta": "Balochistan"}

DISTRICTS = {city: city for city in CITIES}
for province in set(PROVINCES.values()):
    extra = {"Punjab": ["Rawalpindi", "Gujranwala"], "Sindh": ["Sukkur", "Mirpur Khas"],
             "KPK": ["Abbottabad", "Swat"], "Balochistan": ["Gwadar", "Turbat"]}
    for ex in extra.get(province, []):
        new_city = ex
        if new_city not in CITIES:
            CITIES.append(new_city)

LAT_LON = {"Karachi": (24.86, 67.01), "Lahore": (31.52, 74.36), "Islamabad": (33.68, 73.05),
           "Peshawar": (34.01, 71.58), "Quetta": (30.18, 67.00), "Multan": (30.16, 71.52),
           "Faisalabad": (31.45, 73.14), "Hyderabad": (25.38, 68.37), "Rawalpindi": (33.57, 73.04),
           "Sukkur": (27.70, 68.86), "Mirpur Khas": (25.53, 69.01), "Abbottabad": (34.15, 73.22),
           "Swat": (35.22, 72.43), "Gwadar": (25.13, 62.33), "Turbat": (26.00, 63.05)}

BASE_PRICES = {"Wheat": 45, "Rice": 120, "Sugar": 85, "Potatoes": 30, "Onions": 40,
               "Tomatoes": 50, "Cooking Oil": 270, "Chicken": 180, "Milk": 110, "Eggs": 12}

SEASONAL_FACTORS = {
    "Wheat": [1.0,1.0,0.95,0.95,0.9,0.9,0.95,1.0,1.05,1.1,1.1,1.05],
    "Rice": [0.95,0.95,1.0,1.05,1.1,1.05,1.0,0.95,0.95,1.0,1.0,1.0],
    "Tomatoes": [1.3,1.2,1.0,0.8,0.7,0.7,0.8,1.0,1.1,1.2,1.3,1.4],
    "Onions": [1.2,1.1,1.0,0.9,0.8,0.8,0.9,1.0,1.1,1.2,1.2,1.1],
    "default": [1.0]*12
}

def generate_price_data(start_date="2022-01-01", end_date="2026-05-24"):
    dates = pd.date_range(start=start_date, end=end_date, freq="W")
    records = []
    for city in CITIES:
        base_temp = 15 + np.random.uniform(-3, 3)
        for commodity in COMMODITIES:
            base = BASE_PRICES[commodity]
            sf = SEASONAL_FACTORS.get(commodity, SEASONAL_FACTORS["default"])
            for date in dates:
                month = date.month - 1
                seasonal = sf[month]
                trend = 1 + 0.15 * np.sin(np.pi * (date.year - 2022 + (date.month)/12) / 4)
                noise = np.random.lognormal(0, 0.05)
                shock = 1.0
                if date.month in [6,7,8] and city in ["Karachi", "Hyderabad"]:
                    shock += np.random.uniform(0, 0.08)
                if date.month in [7,8] and commodity in ["Tomatoes", "Onions"]:
                    shock += np.random.uniform(0, 0.15)
                if date.year == 2023 and date.month in [4,5,6]:
                    shock += np.random.uniform(0, 0.12)
                if date.year >= 2024:
                    shock += np.random.uniform(0, 0.05)
                price = base * seasonal * trend * noise * shock
                records.append({
                    "date": date, "city": city, "commodity": commodity,
                    "price_pkr": round(price, 2),
                    "province": PROVINCES.get(city, "Unknown"),
                    "latitude": LAT_LON.get(city, (30, 70))[0],
                    "longitude": LAT_LON.get(city, (30, 70))[1],
                })
    df = pd.DataFrame(records)
    df.to_csv(os.path.join("data", "commodity_prices.csv"), index=False)
    print(f"Generated {len(df):,} price records ({len(CITIES)} cities x {len(COMMODITIES)} commodities x {len(dates)} weeks)")
    return df

def generate_weather_data():
    np.random.seed(42)
    records = []
    months = pd.date_range("2022-01-01", "2026-05-01", freq="ME")
    for city in CITIES:
        lat = LAT_LON.get(city, (30, 70))[0]
        base_temp = 15 + abs(lat - 24) * 1.5 + np.random.uniform(-2, 2)
        base_rain = 20 + np.random.exponential(30)
        for month_start in months:
            month = month_start.month
            northern = lat > 30
            temp = base_temp + 15 * np.sin(np.pi * (month - 7) / 6) + np.random.normal(0, 3)
            rain = base_rain * (1 + 0.8 * np.sin(np.pi * (month - (7 if northern else 1)) / 6))
            rain = max(0, rain + np.random.normal(0, 5))
            flood_risk = 1 if (rain > base_rain * 1.8 and month in [6,7,8,9]) else 0
            heatwave = 1 if temp > 42 else 0
            records.append({
                "month": month_start.strftime("%Y-%m"), "city": city,
                "province": PROVINCES.get(city, "Unknown"),
                "temperature_c": round(temp, 1), "rainfall_mm": round(rain, 1),
                "flood_alert": flood_risk, "heatwave_alert": heatwave,
                "latitude": lat, "longitude": LAT_LON.get(city, (30, 70))[1],
            })
    df = pd.DataFrame(records)
    df.to_csv(os.path.join("data", "weather_data.csv"), index=False)
    print(f"Generated {len(df):,} weather records")
    return df

def generate_news_data(n_articles=500):
    np.random.seed(42)
    templates = [
        ("Wheat prices surge {x}% in {city} as supply chain disrupted by heavy rains", -2),
        ("Government announces subsidy on {commodity} for low-income households", 1),
        ("{commodity} rates drop as new crop arrives in {city} markets", 2),
        ("Flood emergency declared in {province}: {commodity} prices expected to rise", -2),
        ("Transport strike in {city} causes {x}% spike in vegetable prices", -2),
        ("CPI inflation reaches {x}% as food prices continue upward trend", -1),
        ("Pakistan imports {commodity} to stabilize domestic prices", 1),
        ("{commodity} shortage fears grip {city} ahead of Ramadan", -2),
        ("Petrol price hike to impact transportation costs for {commodity}", -1),
        (" bumper crop of {commodity} predicted this season", 2),
        ("Protests erupt in {city} over rising {commodity} prices", -2),
        ("World Bank warns of food insecurity risk in {province}", -1),
        ("{commodity} prices fall {x}% after government intervention", 2),
        ("Drought conditions threaten {commodity} yield in {province}", -1),
        ("Heatwave damages {commodity} crop, prices may rise", -1),
    ]
    articles = []
    for i in range(n_articles):
        city = np.random.choice(CITIES)
        commodity = np.random.choice(COMMODITIES)
        province = PROVINCES.get(city, "Unknown")
        template, base_sentiment = templates[i % len(templates)]
        x = np.random.randint(5, 40)
        headline = template.replace("{city}", city).replace("{province}", province)
        headline = headline.replace("{commodity}", commodity).replace("{x}", str(x))
        if "surge" in headline or "spike" in headline or "crisis" in headline:
            sentiment = -2
        elif "drop" in headline or "fall" in headline or "bumper" in headline:
            sentiment = 2
        else:
            sentiment = base_sentiment + np.random.choice([-1, 0, 1])
        sentiment = max(-2, min(2, sentiment))
        date = datetime(2024, 1, 1) + timedelta(days=np.random.randint(0, 870))
        articles.append({
            "date": date.strftime("%Y-%m-%d"), "headline": headline,
            "city": city, "province": province, "commodity": commodity,
            "sentiment_score": sentiment,
        })
    df = pd.DataFrame(articles)
    df.to_csv(os.path.join("data", "news_headlines.csv"), index=False)
    print(f"Generated {len(df):,} news articles")
    return df

def generate_fuel_data():
    dates = pd.date_range("2022-01-01", "2026-05-24", freq="W")
    records = []
    base = 150
    for date in dates:
        year_frac = (date.year - 2022) + (date.month - 1) / 12
        trend = base * (1 + 0.12 * year_frac)
        volatility = np.random.normal(0, 8)
        shock = 0
        if date.year == 2022 and date.month in [6,7,8,9]:
            shock = 25
        if date.year == 2023 and date.month in [4,5]:
            shock = 15
        price = trend + volatility + shock
        records.append({
            "date": date.strftime("%Y-%m-%d"),
            "petrol_pkr": round(price, 2),
            "diesel_pkr": round(price * 1.05, 2),
        })
    df = pd.DataFrame(records)
    df.to_csv(os.path.join("data", "fuel_prices.csv"), index=False)
    print(f"Generated {len(df):,} fuel price records")
    return df

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    print("Generating BazaarPulse Pakistan dataset...")
    generate_price_data()
    generate_weather_data()
    generate_news_data()
    generate_fuel_data()
    print("\nAll data generated!")
