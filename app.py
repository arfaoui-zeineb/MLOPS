"""
app.py
------
Expose la fonction predict() de model_pipeline.py comme service REST (FastAPI).
Lancement : uvicorn app:app --reload --host 0.0.0.0 --port 8000
"""

import joblib
from fastapi import FastAPI, HTTPException

from model_pipeline import PREPROCESSOR_PATH, load_model, predict

MODEL_PATH = "model.joblib"

app = FastAPI(
    title="API Réadmission Patients Diabétiques",
    description="Prédiction de la réadmission d'un patient diabétique (XGBoost).",
)

# Chargement du modèle et du préprocesseur au démarrage
try:
    model = load_model(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    print("Modèle et préprocesseur chargés.")
except Exception as e:
    model, preprocessor = None, None
    print(f"Erreur de chargement : {e}")


@app.get("/")
def home():
    return {"message": "API de prédiction de réadmission - voir /docs"}


@app.post("/predict")
def predict_endpoint(features: dict):
    """
    Effectue une prédiction en fonction des caractéristiques fournies.
    Args: features (dict): Un dictionnaire contenant les caractéristiques.
    Returns: dict: Un dictionnaire avec la prédiction du modèle.
    Raises: HTTPException: Si une erreur survient pendant la prédiction.
    """
    if model is None or preprocessor is None:
        raise HTTPException(
            status_code=500,
            detail="Modèle non chargé : vérifier MODEL_PATH et PREPROCESSOR_PATH",
        )
    try:
        return predict(model, preprocessor, features)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {e}")
