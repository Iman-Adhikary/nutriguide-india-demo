from __future__ import annotations
from pathlib import Path
import json
import joblib
import pandas as pd

MODEL_FEATURES = [
    "age_years", "sex", "bmi", "energy_kcal", "protein_g", "iron_mg",
    "vitamin_b12_ug", "folate_ug", "vitamin_c_mg", "calcium_mg",
    "fibre_g", "fat_g", "carbohydrate_g",
]


def load_model(path: str | Path):
    path = Path(path)
    if not path.exists():
        return None, None
    bundle = joblib.load(path)
    return bundle["model"], bundle.get("metadata", {})


def predict_anemia_risk(model, features: dict) -> float:
    row = pd.DataFrame([{col: features.get(col) for col in MODEL_FEATURES}])
    return float(model.predict_proba(row)[0, 1])


def save_model_bundle(model, path: str | Path, metadata: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "metadata": metadata}, path)
