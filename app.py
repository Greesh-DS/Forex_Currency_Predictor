# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from prophet import Prophet
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

# Preprocessing & Load Data

Data_Path = "data/Foreign_Exchange_Rates.xls"

# Currency mapping
currency_map = {
    'AUSTRALIA - AUSTRALIAN DOLLAR/US$': 'AUD',
    'EURO AREA - EURO/US$': 'EUR',
    'NEW ZEALAND - NEW ZELAND DOLLAR/US$': 'NZD',
    'UNITED KINGDOM - UNITED KINGDOM POUND/US$': 'GBP',
    'BRAZIL - REAL/US$': 'BRL',
    'CANADA - CANADIAN DOLLAR/US$': 'CAD',
    'CHINA - YUAN/US$' : 'CYU',
    'HONG KONG - HONG KONG DOLLAR/US$': 'HKD',
    'INDIA - INDIAN RUPEE/US$': 'INR',
    'KOREA - WON/US$': 'KWN',
    'MEXICO - MEXICAN PESO/US$': 'MPS',
    'SOUTH AFRICA - RAND/US$': 'SRD',
    'SINGAPORE - SINGAPORE DOLLAR/US$': 'SD',
    'DENMARK - DANISH KRONE/US$': 'DKR',
    'JAPAN - YEN/US$': 'JPY',
    'MALAYSIA - RINGGIT/US$': 'MRT',
    'NORWAY - NORWEGIAN KRONE/US$': 'NKR',
    'SWEDEN - KRONA/US$': 'SKR',
    'SRI LANKA - SRI LANKAN RUPEE/US$': 'SLR',
    'SWITZERLAND - FRANC/US$': 'SFR',
    'TAIWAN - NEW TAIWAN DOLLAR/US$':'TD',
    'THAILAND - BAHT/US$': 'TB'
}

# Load CSV
df = pd.read_csv(Data_Path)

# Rename columns & convert Date
df = df.rename(columns={"Time Serie": "Date"})
df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y", errors="coerce")

# Drop unwanted columns
df = df.drop(columns=["Unnamed: 0", "Unnamed: 24"], errors="ignore")

# Rename currency columns
df = df.rename(columns=currency_map)

# Convert numeric columns
for col in df.columns:
    if col != "Date":
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Interpolate missing values
df = df.interpolate()

# Drop rows with missing Date
df = df.dropna(subset=["Date"])

# Load best models mapping
best_models = joblib.load("best_models.pkl")

# Streamlit App

st.title("📈 Forex Currency Forecasting")

# Sidebar: Currency selection
currency = st.selectbox("Select Currency", list(currency_map.values()))

# Forecast horizon
forecast_horizon = st.number_input("Forecast Horizon (days)", min_value=1, max_value=90, value=30)

st.write(f"Selected currency: {currency}, Forecast horizon: {forecast_horizon} days")

# Forecast Function

def make_forecast(currency_code, horizon):
    model_type = best_models[currency_code]
    data = df[["Date", currency_code]].copy()
    data = data.dropna()
    
    if model_type == "XGBoost":
        # Prepare lag features
        lags = 7
        X = pd.DataFrame()
        for lag in range(1, 8):
            X[f'{currency_code}_lag_{lag}'] = data[currency_code].shift(lag)
        X = X.dropna()
        y = data[currency_code].iloc[lags:]
        
        model_path = f"models/{currency_code}_XGB.pkl"
        model = joblib.load(model_path)
        y_pred = model.predict(X)
        forecast_dates = data["Date"].iloc[7:]
        forecast_df = pd.DataFrame({"Date": forecast_dates, "Forecast": y_pred})
        
    elif model_type == "LSTM":
        # Scale data
        scaler = MinMaxScaler()
        series_scaled = scaler.fit_transform(data[currency_code].values.reshape(-1,1))
        X_seq, y_seq = [], []
        for i in range(7, len(series_scaled)):
            X_seq.append(series_scaled[i-7:i])
            y_seq.append(series_scaled[i])
        X_seq, y_seq = np.array(X_seq), np.array(y_seq)
        
        model_path = f"models/{currency_code}_LSTM.h5"
        model = load_model(model_path)
        y_pred_scaled = model.predict(X_seq)
        y_pred = scaler.inverse_transform(y_pred_scaled)
        forecast_dates = data["Date"].iloc[7:]
        forecast_df = pd.DataFrame({"Date": forecast_dates, "Forecast": y_pred.flatten()})
        
    elif model_type == "Prophet":
        model_path = f"models/{currency_code}_Prophet.pkl"
        model = joblib.load(model_path)
        future = pd.DataFrame({"ds": pd.date_range(start=data["Date"].iloc[-1]+pd.Timedelta(days=1), periods=horizon)})
        forecast = model.predict(future)
        forecast_df = pd.DataFrame({"Date": forecast["ds"], "Forecast": forecast["yhat"]})
        
    else:
        st.error("Model type not recognized")
        return None, None
    
    return forecast_df, model_type

# Run Forecast

if st.button("Generate Forecast"):
    forecast_df, model_type = make_forecast(currency, forecast_horizon)
    if forecast_df is not None:
        st.write(f"Forecast using {model_type}")
        st.line_chart(forecast_df.set_index("Date")["Forecast"])
