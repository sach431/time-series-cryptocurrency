# arima_model.py
# =====================================
# STEP 4: ARIMA TIME SERIES FORECASTING
# (FINAL FIXED VERSION)
# =====================================

import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
import warnings

warnings.filterwarnings("ignore")

# -------------------------------------
# Load cleaned data
# -------------------------------------
data_path = "data/processed/btc_clean.csv"
df = pd.read_csv(data_path)

# -------------------------------------
# FIX 1: Clean column names (MultiIndex issue)
# -------------------------------------
df.columns = [col.split("_")[0] if "_" in col else col for col in df.columns]

# -------------------------------------
# FIX 2: Convert Date & Close properly
# -------------------------------------
df['Date'] = pd.to_datetime(df['Date'])
df['Close'] = pd.to_numeric(df['Close'], errors='coerce')

# Drop invalid rows
df.dropna(subset=['Close'], inplace=True)

# Set Date as index
df.set_index('Date', inplace=True)

# Final time series
series = df['Close'].astype(float)

# -------------------------------------
# Train ARIMA model
# -------------------------------------
print("Training ARIMA model...")
model = ARIMA(series, order=(5, 1, 0))
model_fit = model.fit()

# -------------------------------------
# Forecast next 30 days
# -------------------------------------
forecast_steps = 30
forecast = model_fit.forecast(steps=forecast_steps)

# -------------------------------------
# Plot results
# -------------------------------------
plt.figure(figsize=(12, 6))
plt.plot(series, label="Historical Bitcoin Price")
plt.plot(forecast, label="ARIMA Forecast (Next 30 Days)", color="red")
plt.title("Bitcoin Price Forecast using ARIMA Model")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.legend()
plt.tight_layout()
plt.show()

print("✅ ARIMA forecasting completed successfully")
