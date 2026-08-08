from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import os

app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting customer churn",
    version="1.0.0"
)

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "model",
    "customer_churn_model.pkl"
)

model = joblib.load(MODEL_PATH)


class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running",
        "status": "success"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "customer_churn_model.pkl"
    }


@app.post("/predict")
def predict(data: CustomerData):

    input_data = pd.DataFrame(
        [data.model_dump()]
    )

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(
        input_data
    )[0][1]

    if prediction == 1:
        result = "Customer likely to churn"
    else:
        result = "Customer likely to stay"

    return {
        "prediction": int(prediction),
        "result": result,
        "churn_probability": round(
            float(probability),
            4
        )
    }