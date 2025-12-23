import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import pickle
import os

# Load dataset
df = pd.read_csv("data/traffic.csv")

X = df[['hour', 'day', 'weather', 'temp']]
y = df['traffic']

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# Save model
os.makedirs("model", exist_ok=True)
with open("model/traffic_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Traffic prediction model trained and saved")
