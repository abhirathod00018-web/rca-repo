from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

app = FastAPI(title="Diabetes Progression Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load & train on built-in scikit-learn dataset (no internet needed)
diabetes = load_diabetes(as_frame=True)
features = ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"]
model = LinearRegression().fit(diabetes.data[features], diabetes.target)

class DiabetesInput(BaseModel):
    age: float = 0.0
    sex: float = 0.0
    bmi: float = 0.02
    bp: float = 0.01
    s1: float = 0.0
    s2: float = 0.0
    s3: float = 0.0
    s4: float = 0.0
    s5: float = 0.0
    s6: float = 0.0

@app.get("/")
def home():
    return {"status": "online", "model": "Multiple Linear Regression - Diabetes Progression"}

@app.post("/predict")
def predict(data: DiabetesInput):
    row = pd.DataFrame([data.model_dump()])
    pred = float(model.predict(row)[0])
    return {"predicted_progression": round(pred, 2)}
