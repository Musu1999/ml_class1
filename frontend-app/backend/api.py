from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
import boto3
import json
import pandas as pd
import numpy as np
from io import StringIO
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Heart Disease Prediction API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ENDPOINT_NAME = os.getenv("SAGEMAKER_ENDPOINT", "heart-disease-endpoint")
AWS_REGION = os.getenv("AWS_REGION", "ap-south-1")

# Added a log to verify the name during container startup
logger.info(f"API initialized using endpoint: {ENDPOINT_NAME} in region: {AWS_REGION}")

class PatientData(BaseModel):
    age: float
    sex: int
    cp: int
    trestbps: float
    chol: float
    fbs: int
    restecg: int
    thalach: float
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int

class PredictionRequest(BaseModel):
    patients: List[PatientData]

class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    risk_level: str
    interpretation: str

def engineer_features(data: dict) -> List[float]:
    """Engineer features from raw input"""
    age_bp_interaction = data['age'] * data['trestbps'] / 1000
    chol_age_ratio = data['chol'] / data['age']
    heart_rate_age_ratio = data['thalach'] / data['age']
    high_chol = 1 if data['chol'] > 240 else 0
    high_bp = 1 if data['trestbps'] > 140 else 0
    low_heart_rate = 1 if data['thalach'] < 100 else 0
    
    features = [
        data['age'], data['sex'], data['cp'], data['trestbps'], data['chol'],
        data['fbs'], data['restecg'], data['thalach'], data['exang'],
        data['oldpeak'], data['slope'], data['ca'], data['thal'],
        age_bp_interaction, chol_age_ratio, heart_rate_age_ratio,
        high_chol, high_bp, low_heart_rate
    ]
    
    return features

def get_risk_level(probability: float) -> str:
    """Determine risk level based on probability"""
    if probability < 0.3:
        return "Low"
    elif probability < 0.6:
        return "Moderate"
    elif probability < 0.8:
        return "High"
    else:
        return "Very High"

def get_interpretation(prediction: int, probability: float) -> str:
    """Get interpretation of prediction"""
    if prediction == 0:
        return f"No heart disease detected. Risk score: {probability:.1%}"
    else:
        risk = get_risk_level(probability)
        return f"Heart disease detected. {risk} risk ({probability:.1%}). Consult a cardiologist."

@app.get("/")
async def root():
    return {
        "message": "Heart Disease Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "predict_batch": "/predict/batch",
            "predict_csv": "/predict/csv",
            "health": "/health"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        runtime = boto3.client('sagemaker-runtime', region_name=AWS_REGION)
        return {
            "status": "healthy",
            "endpoint": ENDPOINT_NAME,
            "region": AWS_REGION
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Service unavailable: {str(e)}")

@app.post("/predict", response_model=PredictionResponse)
async def predict_single(patient: PatientData):
    """Predict heart disease for a single patient"""
    try:
        runtime = boto3.client('sagemaker-runtime', region_name=AWS_REGION)
        
        features = engineer_features(patient.dict())
        
        payload = json.dumps({'features': features})
        
        response = runtime.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType='application/json',
            Body=payload
        )
        
        result = json.loads(response['Body'].read().decode())
        
        prediction = result['predictions'][0]
        probabilities = result['probabilities'][0]
        disease_prob = probabilities[1]
        
        return PredictionResponse(
            prediction=prediction,
            probability=disease_prob,
            risk_level=get_risk_level(disease_prob),
            interpretation=get_interpretation(prediction, disease_prob)
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch")
async def predict_batch(request: PredictionRequest):
    """Predict heart disease for multiple patients"""
    try:
        runtime = boto3.client('sagemaker-runtime', region_name=AWS_REGION)
        
        results = []
        for patient in request.patients:
            features = engineer_features(patient.dict())
            
            payload = json.dumps({'features': features})
            
            response = runtime.invoke_endpoint(
                EndpointName=ENDPOINT_NAME,
                ContentType='application/json',
                Body=payload
            )
            
            result = json.loads(response['Body'].read().decode())
            
            prediction = result['predictions'][0]
            probabilities = result['probabilities'][0]
            disease_prob = probabilities[1]
            
            results.append({
                "patient_data": patient.dict(),
                "prediction": prediction,
                "probability": disease_prob,
                "risk_level": get_risk_level(disease_prob),
                "interpretation": get_interpretation(prediction, disease_prob)
            })
        
        return {"predictions": results}
    
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.post("/predict/csv")
async def predict_csv(file: UploadFile = File(...)):
    """Predict heart disease from CSV file"""
    try:
        if not file.filename.endswith('.csv'):
            raise HTTPException(status_code=400, detail="File must be CSV format")
        
        contents = await file.read()
        df = pd.read_csv(StringIO(contents.decode('utf-8')))
        
        required_columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                          'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        
        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required columns: {missing_cols}"
            )
        
        runtime = boto3.client('sagemaker-runtime', region_name=AWS_REGION)
        
        results = []
        for idx, row in df.iterrows():
            patient_data = row[required_columns].to_dict()
            features = engineer_features(patient_data)
            
            payload = json.dumps({'features': features})
            
            response = runtime.invoke_endpoint(
                EndpointName=ENDPOINT_NAME,
                ContentType='application/json',
                Body=payload
            )
            
            result = json.loads(response['Body'].read().decode())
            
            prediction = result['predictions'][0]
            probabilities = result['probabilities'][0]
            disease_prob = probabilities[1]
            
            results.append({
                "row": int(idx),
                "patient_data": patient_data,
                "prediction": prediction,
                "probability": disease_prob,
                "risk_level": get_risk_level(disease_prob),
                "interpretation": get_interpretation(prediction, disease_prob)
            })
        
        return {
            "total_patients": len(results),
            "predictions": results,
            "summary": {
                "disease_detected": sum(1 for r in results if r['prediction'] == 1),
                "no_disease": sum(1 for r in results if r['prediction'] == 0),
                "high_risk": sum(1 for r in results if r['risk_level'] in ['High', 'Very High'])
            }
        }
    
    except pd.errors.ParserError:
        raise HTTPException(status_code=400, detail="Invalid CSV format")
    except Exception as e:
        logger.error(f"CSV prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"CSV prediction failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
