from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from model_pipeline import load_model

app = FastAPI(title="Churn Prediction MLOps API")


class CustomerFeatures(BaseModel):
    CreditScore: int = 600
    Geography: str = "France"
    Gender: str = "Male"
    Age: int = 40
    Tenure: int = 3
    Balance: float = 60000.0
    NumOfProducts: int = 2
    HasCrCard: int = 1
    IsActiveMember: int = 1
    EstimatedSalary: float = 50000.0


@app.get("/")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: CustomerFeatures):
    model = load_model("model.joblib")
    input_df = pd.DataFrame([features.model_dump()])
    prediction = int(model.predict(input_df)[0])
    return {"Exited": prediction}
