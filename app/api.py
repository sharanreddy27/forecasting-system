from fastapi import FastAPI
import joblib

app = FastAPI()

model = joblib.load('models/best_model.pkl')

@app.get('/')
def home():

    return {
        "message": "Forecast API Working Successfully"
    }

@app.get('/predict')
def predict():

    return {
        "message": "Prediction endpoint working"
    }