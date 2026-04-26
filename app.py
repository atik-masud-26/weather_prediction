from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

# Load models
gb_model = joblib.load("gradient_boosting_weather_model.pkl")
rf_model = joblib.load("random_forest_weather_model.pkl")

@app.get("/")
def home():
    return {"message": "Weather Prediction API is running"}

# Example input: features = [temp, humidity, wind_speed, etc.]
@app.post("/predict/gb")
def predict_gradient_boosting(features: list):
    data = np.array(features).reshape(1, -1)
    prediction = gb_model.predict(data)
    return {"model": "Gradient Boosting", "prediction": prediction.tolist()}

@app.post("/predict/rf")
def predict_random_forest(features: list):
    data = np.array(features).reshape(1, -1)
    prediction = rf_model.predict(data)
    return {"model": "Random Forest", "prediction": prediction.tolist()}