# forecasting.py
# =====================================
# STEP 2: BITCOIN PRICE FORECASTING
# =====================================

import pandas as pd
from prophet import Prophet
import os

# -------------------------------------
# Load cleaned data
# -------------------------------------
data_path = "data/processed/btc_clean.csv"

if not os.path.exists(data_path):
    raise FileNotFoundError("❌ Clean data not found. Please run analysis.py first.")

df = pd.read_csv(data_path)

# -------------------------------------
# FIX: Handle yfinance MultiIndex issue
# -------------------------------------
# Sometimes columns look like: Close_BTC-USD
new_columns = []
for col in df.columns:
    if "_" in col:
        new_columns.append(col.split("_")[0])
    else:
        new_columns.append(col)

df.columns = new_columns

# -------------------------------------
# Prepare data for Prophet
# -------------------------------------
df_prophet = df[['Date', 'Close']].copy()

df_prophet.rename(
    columns={
        'Date': 'ds',
        'Close': 'y'
    },
    inplace=True
)

# Ensure correct data types
df_prophet['ds'] = pd.to_datetime(df_prophet['ds'])
df_prophet['y'] = pd.to_numeric(df_prophet['y'], errors='coerce')

# Drop invalid rows
df_prophet.dropna(inplace=True)

# -------------------------------------
# Train Prophet model
# -------------------------------------
print("Training Prophet model...")
model = Prophet()
model.fit(df_prophet)

# -------------------------------------
# Create future predictions (30 days)
# -------------------------------------
future = model.make_future_dataframe(periods=30)
forecast = model.predict(future)

# -------------------------------------
# Save forecast results
# -------------------------------------
os.makedirs("data/processed", exist_ok=True)

forecast_path = "data/processed/forecast.csv"
forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].to_csv(
    forecast_path, index=False
)

print(f"✅ Forecast saved at {forecast_path}")
print("🎯 Forecasting completed successfully")
