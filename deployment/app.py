from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from pathlib import Path

# Load the trained model
model_path = Path(__file__).parent / "got-house-model" / "model_output" / "model.joblib"
model = joblib.load(model_path)

app = FastAPI(
    title="Game of Thrones House Predictor",
    description="Predict which House a character belongs to based on their attributes",
    version="1.0.0"
)

class CharacterInput(BaseModel):
    character_id: int
    character_name: str
    region: str
    primary_role: str
    alignment: str
    status: str
    species: str
    honour_1to5: int
    ruthlessness_1to5: int
    intelligence_1to5: int
    combat_skill_1to5: int
    diplomacy_1to5: int
    leadership_1to5: int
    trait_strategic: bool
    trait_impulsive: bool
    trait_charismatic: bool
    trait_vengeful: bool
    trait_loyal: bool
    trait_scheming: bool
    feature_set_version: str

    class Config:
        json_schema_extra = {
            "example": {
                "character_id": 1,
                "character_name": "Jon Snow",
                "region": "The North",
                "primary_role": "Commander",
                "alignment": "Lawful Good",
                "status": "Alive",
                "species": "Human",
                "honour_1to5": 4,
                "ruthlessness_1to5": 2,
                "intelligence_1to5": 3,
                "combat_skill_1to5": 4,
                "diplomacy_1to5": 3,
                "leadership_1to5": 4,
                "trait_strategic": False,
                "trait_impulsive": False,
                "trait_charismatic": False,
                "trait_vengeful": False,
                "trait_loyal": True,
                "trait_scheming": False,
                "feature_set_version": "v1.0"
            }
        }

class PredictionOutput(BaseModel):
    house: str
    confidence: float

@app.get("/")
def read_root():
    return {
        "message": "Game of Thrones House Predictor API",
        "endpoints": {
            "predict": "/predict",
            "docs": "/docs",
            "health": "/health"
        }
    }

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionOutput)
def predict(character: CharacterInput):
    # Convert input to DataFrame
    input_data = pd.DataFrame([character.model_dump()])
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    
    # Get prediction probability (confidence)
    probabilities = model.predict_proba(input_data)[0]
    confidence = float(max(probabilities))
    
    return PredictionOutput(
        house=prediction,
        confidence=round(confidence, 4)
    )
