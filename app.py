from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
import joblib
import pandas as pd
from datetime import datetime
import os

# API Information

app = FastAPI(
    title="Titanic Survival Prediction API",
    description="""
Production-ready REST API for Titanic Survival Prediction.

Features:
- Single Passenger Prediction
- Batch Prediction
- Model Information
- Health Check
- Input Validation
- Versioned Model Responses
- Probability-based Predictions
""",
    version="1.0.0",
    contact={
        "name": "Nitika Kalra"
    }
)

# Paths

MODEL_PATH = "models/calibrated_model.pkl"
THRESHOLD_PATH = "models/optimal_threshold.txt"

MODEL_VERSION = "v1.0.0"

# Load Model

try:

    model = joblib.load(MODEL_PATH)

except Exception as e:

    raise RuntimeError(
        f"Unable to load model : {e}"
    )

# Load Threshold

try:

    with open(THRESHOLD_PATH) as file:

        threshold = float(file.read())

except:

    threshold = 0.50

# Input Schema

class Passenger(BaseModel):

    PassengerId: int

    Pclass: int = Field(..., ge=1, le=3)

    Name: str

    Sex: str

    Age: float = Field(..., ge=0)

    SibSp: int = Field(..., ge=0)

    Parch: int = Field(..., ge=0)

    Ticket: str

    Fare: float = Field(..., ge=0)

    Cabin: str | None = None

    Embarked: str

# Response Schema

class PredictionResponse(BaseModel):

    prediction: int

    probability: float

    predicted_class: str

    threshold: float

    model_version: str

    timestamp: str

# Home Endpoint

@app.get("/")

def home():

    return {

        "message": "Titanic Survival Prediction API is Running",

        "model_version": MODEL_VERSION
    }

# Health Check

@app.get("/health")

def health():

    return {

        "status": "healthy",

        "model_loaded": True,

        "model_version": MODEL_VERSION,

        "timestamp": datetime.now().isoformat()
    }

# Single Prediction Endpoint

@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(passenger: Passenger):

    try:

        input_data = pd.DataFrame([{

            "PassengerId": passenger.PassengerId,
            "Pclass": passenger.Pclass,
            "Name": passenger.Name,
            "Sex": passenger.Sex,
            "Age": passenger.Age,
            "SibSp": passenger.SibSp,
            "Parch": passenger.Parch,
            "Ticket": passenger.Ticket,
            "Fare": passenger.Fare,
            "Cabin": passenger.Cabin,
            "Embarked": passenger.Embarked

        }])

        probability = float(
            model.predict_proba(input_data)[0][1]
        )

        prediction = int(
            probability >= threshold
        )

        predicted_class = (
            "Survived"
            if prediction == 1
            else "Did Not Survive"
        )

        return PredictionResponse(

            prediction=prediction,

            probability=round(
                probability,
                4
            ),

            predicted_class=predicted_class,

            threshold=round(threshold,2),

            model_version=MODEL_VERSION,

            timestamp=datetime.now().isoformat()

        )

    except Exception as e:

        raise HTTPException(

            status_code=500,

            detail=f"Prediction Error : {e}"

        )

# Model Information Endpoint

@app.get("/model_info")
def model_info():

    return {

        "model_name": "Random Forest Classifier",

        "model_version": MODEL_VERSION,

        "task": "Binary Classification",

        "dataset": "Titanic Dataset",

        "output": "Titanic Survival Prediction",

        "threshold": round(threshold, 2),

        "timestamp": datetime.now().isoformat()

    }

# Batch Prediction Endpoint

@app.post("/predict_batch")
def predict_batch(
    passengers: List[Passenger]
):

    try:

        if len(passengers) == 0:

            raise HTTPException(

                status_code=400,

                detail="Empty batch received."

            )

        records = []

        for passenger in passengers:

            records.append({

                "PassengerId": passenger.PassengerId,
                "Pclass": passenger.Pclass,
                "Name": passenger.Name,
                "Sex": passenger.Sex,
                "Age": passenger.Age,
                "SibSp": passenger.SibSp,
                "Parch": passenger.Parch,
                "Ticket": passenger.Ticket,
                "Fare": passenger.Fare,
                "Cabin": passenger.Cabin,
                "Embarked": passenger.Embarked

            })

        dataframe = pd.DataFrame(records)

        probabilities = model.predict_proba(dataframe)[:, 1]

        results = []

        for probability in probabilities:

            prediction = int(
                probability >= threshold
            )

            results.append({

                "prediction": prediction,

                "probability": round(
                    float(probability),
                    4
                ),

                "predicted_class":
                    "Survived"
                    if prediction
                    else "Did Not Survive",

               "threshold": round(threshold,2),

                "model_version": MODEL_VERSION,

                "timestamp":
                    datetime.now().isoformat()

            })

        return {

            "total_records": len(results),

            "predictions": results

        }

    except HTTPException:

        raise

    except Exception as e:

        raise HTTPException(

            status_code=500,

            detail=f"Batch Prediction Error : {e}"

        )