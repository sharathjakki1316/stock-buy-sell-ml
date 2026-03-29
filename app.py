import streamlit as st
import pandas as pd
import yfinance as yf
import pickle

st.title("ML Stock Buy Sell System")

model = pickle.load(open("random_forest_model.pkl","rb"))

symbol = st.text_input("Enter stock symbol","TCS.NS")

if st.button("Predict"):

    data = yf.download(symbol, period="5y")

    if data.empty:
        st.error("Invalid stock symbol")
        st.stop()

    data["SMA_20"] = data["Close"].rolling(20).mean()
    data["SMA_50"] = data["Close"].rolling(50).mean()

    data["EMA_20"] = data["Close"].ewm(span=20).mean()

    delta = data["Close"].diff()

    gain = delta.where(delta>0,0)
    loss = -delta.where(delta<0,0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain/avg_loss

    data["RSI"] = 100-(100/(1+rs))

    ema12 = data["Close"].ewm(span=12).mean()
    ema26 = data["Close"].ewm(span=26).mean()

    data["MACD"] = ema12-ema26
    data["MACD_signal"] = data["MACD"].ewm(span=9).mean()

    data.dropna(inplace=True)

    if len(data)==0:
        st.error("Not enough data")
        st.stop()

    features = [
        "SMA_20",
        "SMA_50",
        "EMA_20",
        "RSI",
        "MACD",
        "MACD_signal"
    ]

    latest = data[features].tail(1)

    prediction = model.predict(latest)[0]

    if prediction==1:
        st.success("BUY 📈")

    elif prediction==-1:
        st.error("SELL 📉")

    else:
        st.warning("HOLD ⏸")

    st.line_chart(data["Close"])
