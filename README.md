# PlaceMux Task 13 – Model Deployment & Serving (FastAPI)

## Project Overview

This project demonstrates the deployment of a trained binary classification model as a production-ready REST API using FastAPI. The deployed model predicts Titanic passenger survival based on passenger information and provides probability scores, predicted class, model version, and threshold information.

The API supports both single-record and batch predictions with comprehensive input validation, error handling, and automatic API documentation.

---

## Objectives

- Deploy a trained Machine Learning model.
- Serve predictions through a REST API.
- Validate user input using Pydantic.
- Support both single and batch prediction.
- Return versioned prediction responses.
- Handle invalid requests gracefully.
- Demonstrate live deployment using FastAPI and Swagger UI.

---

## Technologies Used

- Python
- FastAPI
- Uvicorn
- Scikit-learn
- Joblib
- Pandas
- Pydantic

---

## Project Structure

```
placemux task 13
│
├── app.py
├── main.py
├── README.md
├── requirements.txt
│
├── data
│   └── Titanic-Dataset.csv
│
├── models
│   ├── calibrated_model.pkl
│   └── optimal_threshold.txt
│
└── outputs
```

---

## API Endpoints

### GET /

Returns welcome message and model version.

---

### GET /health

Returns API health status and confirms the model is loaded.

---

### GET /model_info

Returns deployed model information including:

- Model Name
- Model Version
- Task
- Dataset
- Threshold

---

### POST /predict

Predicts survival for a single passenger.

Returns:

- Prediction
- Probability
- Predicted Class
- Threshold
- Model Version
- Timestamp

---

### POST /predict_batch

Predicts survival for multiple passengers simultaneously.

Returns predictions for every passenger in the request.

---

## Input Validation

The API validates:

- Missing fields
- Invalid passenger class
- Negative age
- Negative fare
- Incorrect data types
- Empty batch requests

Invalid requests return meaningful HTTP error responses.

---

## Error Handling

The project includes graceful handling for:

- Missing model file
- Missing threshold file
- Invalid JSON input
- Validation failures
- Prediction errors
- Empty batch requests

---

## Model Deployment Workflow

```
Client Request
       │
       ▼
FastAPI
       │
       ▼
Input Validation
       │
       ▼
Load Trained Model
       │
       ▼
Prediction
       │
       ▼
JSON Response
```

---

## Running the Project

Install dependencies

```bash
pip install -r requirements.txt
```

Run the API

```bash
uvicorn app:app --reload
```

Open Swagger UI

```
http://127.0.0.1:8000/docs
```

---

## Features

- Production-ready REST API
- Automatic Swagger Documentation
- Single Prediction
- Batch Prediction
- Versioned Responses
- Probability Scores
- Health Check Endpoint
- Model Information Endpoint
- Input Validation
- Edge Case Handling
- Live Deployment Demonstration

---

## Author

Nitika