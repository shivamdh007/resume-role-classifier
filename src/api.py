from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import os

app=FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR=os.path.dirname(__file__)
MODEL_PATH=os.path.join(
    BASE_DIR,
    "../models/role_classifier.pkl"
)

model=joblib.load(MODEL_PATH)

class ResumeRequest(BaseModel):
    skills:str
    education:str
    experience:int

@app.get("/")
def health():
    return {
      "status":"healthy"
    }

@app.post("/predict")
def predict(data:ResumeRequest):

    profile=(
      f"{data.skills} "
      f"{data.education} "
      f"{data.experience} years experience"
    )

    prediction=model.predict(
        [profile]
    )[0]

    confidence=float(
      max(
        model.predict_proba(
          [profile]
        )[0]
      )
    )

    return {
      "predicted_role":prediction,
      "confidence":confidence
    }