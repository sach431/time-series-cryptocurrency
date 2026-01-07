# app.py
# =====================================
# STEP 3: STREAMLIT DASHBOARD
# =====================================

import streamlit as st
import pandas as pd
import plotly.express as px
import os

st.set_page_config(page_title="Crypto Price Analysis", layout="wide")

st.title("📈 Cryptocurrency Time Series Analysis")
st.markdown("### Bitcoin Price Analysis & 30-Day Forecast")

# -------------------------------------
# Load data
# -------------------------------------
clean_path = "data/processed/btc_clean.csv"
forecast_path = "data/processed/forecast.csv"

if not os.path.exists(clean_path) or not os.path.exists(forecast_path):
    st.error("Required data files not found. Please run analysis.py and forecasting.py first.")
    st.stop()

df = pd.read_csv(clean_path)
forecast = pd.read_csv(forecast_path)

# Fix columns if needed
df['Date'] = pd.to_datetime(df['Date'])
forecast['ds'] = pd.to_datetime(forecast['ds'])

# -------------------------------------
# Historical Price Chart
# -------------------------------------
st.subheader("📊 Historical Bitcoin Price")

fig_hist = px.line(
    df,
    x="Date",
    y="Close",
    title="Bitcoin Closing Price Over Time",
    labels={"Close": "Price (USD)", "Date": "Date"}
)

st.plotly_chart(fig_hist, use_container_width=True)

# -------------------------------------
# Forecast Chart
# -------------------------------------
st.subheader("🔮 30-Day Price Forecast")

fig_forecast = px.line(
    forecast,
    x="ds",
    y="yhat",
    title="Bitcoin Price Forecast (Next 30 Days)",
    labels={"yhat": "Predicted Price (USD)", "ds": "Date"}
)

st.plotly_chart(fig_forecast, use_container_width=True)

# -------------------------------------
# Show data tables (optional)
# -------------------------------------
with st.expander("📄 View Raw Forecast Data"):
    st.dataframe(forecast.tail(30))

st.success("✅ Dashboard loaded successfully")
