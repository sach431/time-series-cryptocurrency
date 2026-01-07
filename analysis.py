# analysis.py
# ===============================
# STEP 1: DATA COLLECTION + EDA
# ===============================

import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# -------------------------------
# Create folders if not exist
# -------------------------------
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# -------------------------------
# Download Bitcoin data
# -------------------------------
print("Downloading Bitcoin data...")
df = yf.download("BTC-USD", start="2019-01-01")

# Reset index to get Date column
df.reset_index(inplace=True)

# Save raw data
raw_path = "data/raw/btc_raw.csv"
df.to_csv(raw_path, index=False)
print(f"Raw data saved at {raw_path}")

# -------------------------------
# Data Cleaning
# -------------------------------
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values("Date")

# Save clean data
clean_path = "data/processed/btc_clean.csv"
df.to_csv(clean_path, index=False)
print(f"Clean data saved at {clean_path}")

# -------------------------------
# Exploratory Data Analysis (EDA)
# -------------------------------

# Closing price trend
plt.figure(figsize=(10, 5))
plt.plot(df['Date'], df['Close'])
plt.title("Bitcoin Closing Price Over Time")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.tight_layout()
plt.show()

# 30-day rolling mean
df['Rolling_Mean_30'] = df['Close'].rolling(window=30).mean()

plt.figure(figsize=(10, 5))
plt.plot(df['Date'], df['Close'], label="Actual Price")
plt.plot(df['Date'], df['Rolling_Mean_30'], label="30-Day Moving Average")
plt.legend()
plt.title("Bitcoin Price with 30-Day Moving Average")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.tight_layout()
plt.show()

print("EDA completed successfully")
