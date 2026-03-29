import pandas as pd
import pickle

# load model
model = pickle.load(open("random_forest_model.pkl","rb"))

# load dataset
data = pd.read_csv("TCS_ML_ready.csv")

# features
features = [
    "SMA_20",
    "SMA_50",
    "EMA_20",
    "RSI",
    "MACD",
    "MACD_signal"
]

# keep dataframe format (prevents warning)
latest = data[features].tail(1)

# prediction
prediction = model.predict(latest)[0]

print("Prediction Result:")

if prediction == 1:
    print("BUY 📈")

elif prediction == -1:
    print("SELL 📉")

else:
    print("HOLD ⏸")
