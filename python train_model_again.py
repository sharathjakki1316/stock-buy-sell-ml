import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

data = pd.read_csv("TCS_ML_ready.csv")

features = [
    "SMA_20",
    "SMA_50",
    "EMA_20",
    "RSI",
    "MACD",
    "MACD_signal"
]

X = data[features]
y = data["Signal"]

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    random_state=42
)

model.fit(X,y)

pickle.dump(model, open("random_forest_model.pkl","wb"))

print("New model saved without warning")
