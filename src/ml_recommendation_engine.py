"""Safe inference for the experimental synthetic-teacher food ranker."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from src.recommender import filter_compatible_foods

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
REGISTRY_PATH = MODEL_DIR / "food_ranker_registry.json"
FOOD_COLUMNS = {
    "food_energy_kcal_100g": "energy_kcal",
    "food_protein_g_100g": "protein_g",
    "food_carbohydrate_g_100g": "carbohydrate_g",
    "food_fat_g_100g": "fat_g",
    "food_fibre_g_100g": "fibre_g",
    "food_calcium_mg_100g": "calcium_mg",
    "food_iron_mg_100g": "iron_mg",
    "food_folate_ug_100g": "folate_ug",
    "food_vitamin_c_mg_100g": "vitamin_c_mg",
    "food_sodium_mg_100g": "sodium_mg",
    "food_potassium_mg_100g": "potassium_mg",
    "food_phosphorus_mg_100g": "phosphorus_mg",
    "food_vitamin_d2_ug_100g": "vitamin_d2_ug",
}
FOOD_COMPOSITION_FEATURES = list(FOOD_COLUMNS)
FOOD_SOURCE_COLUMNS = list(FOOD_COLUMNS.values())
INTERACTIONS = {
    "protein_ear_contribution_pct": ("protein_g", "protein_ear_g"),
    "fibre_ai_contribution_pct": ("fibre_g", "fibre_ai_g"),
    "calcium_ear_contribution_pct": ("calcium_mg", "calcium_ear_mg"),
    "iron_ear_contribution_pct": ("iron_mg", "iron_ear_mg"),
    "vitamin_c_ear_contribution_pct": ("vitamin_c_mg", "vitamin_c_ear_mg"),
}
NUTRIENT_UNITS = {"protein_g": "g", "fibre_g": "g", "calcium_mg": "mg", "iron_mg": "mg", "folate_ug": "µg", "vitamin_c_mg": "mg"}
NUTRIENT_LABELS = {"protein_g": "protein", "fibre_g": "fibre", "calcium_mg": "calcium", "iron_mg": "iron", "folate_ug": "folate", "vitamin_c_mg": "vitamin C"}


def _food_values(food_rows: pd.DataFrame, source_column: str) -> pd.Series:
    if source_column in food_rows.columns:
        return pd.to_numeric(food_rows[source_column], errors="coerce")
    # The supplied IFCT extract calls this field vitamin_d_ug but documents it as D2 only.
    if source_column == "vitamin_d2_ug" and "vitamin_d_ug" in food_rows.columns and "source" in food_rows.columns:
        documented_d2 = food_rows["source"].astype("string").str.contains(
            "vitamin_d_ug represents D2 only", regex=False, case=False, na=False
        )
        return pd.to_numeric(food_rows["vitamin_d_ug"].where(documented_d2), errors="coerce")
    return pd.Series(np.nan, index=food_rows.index, dtype=float)


def load_active_food_ranker(registry_path: str | Path = REGISTRY_PATH):
    """Return the active serialized model and metadata, or (None, None) if unavailable."""
    registry_path = Path(registry_path)
    if not registry_path.is_file():
        return None, None
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    model_dir = registry_path.parent.resolve()
    artifact = (model_dir / registry["artifact"]).resolve()
    if artifact.parent != model_dir or not artifact.is_file():
        return None, None
    bundle = joblib.load(artifact)
    metadata = bundle.get("metadata", {})
    schema = bundle.get("feature_schema", {})
    if not metadata.get("model_version") or metadata.get("model_version") != registry.get("active_version"):
        raise ValueError("Active model registry and artifact version do not match")
    if schema.get("features") != metadata.get("feature_list"):
        raise ValueError("Model feature schema does not match its metadata")
    return bundle["model"], metadata


def build_live_feature_frame(food_rows: pd.DataFrame, profile: dict, reference: dict, features: list[str]) -> pd.DataFrame:
    """Build inference inputs; unavailable requirement types remain missing."""
    frame = pd.DataFrame(index=food_rows.index)
    scalar_values = {
        "age_years": profile.get("age"),
        "bmi": profile.get("bmi"),
        "energy_requirement_kcal": None,  # No compatible 18–59 estimate in the current app requirement engine.
        "protein_ear_g": profile.get("protein_ear_g"),
        "fibre_ai_g": reference.get("fibre_g"),
        "calcium_ear_mg": profile.get("calcium_ear_mg"),
        "iron_ear_mg": profile.get("iron_ear_mg"),
        "vitamin_c_ear_mg": profile.get("vitamin_c_ear_mg"),
        "sex": profile.get("sex") if profile.get("sex") in {"Male", "Female"} else None,
        "activity_level": profile.get("activity"),
        "diet_preference": profile.get("diet_preference"),
        "weight_goal": profile.get("weight_goal"),
    }
    for name, value in scalar_values.items():
        if name in features:
            frame[name] = value
    for feature, source_column in FOOD_COLUMNS.items():
        if feature not in features:
            continue
        frame[feature] = _food_values(food_rows, source_column)
    for feature, (food_key, target_key) in INTERACTIONS.items():
        if feature not in features:
            continue
        source_col = FOOD_COLUMNS.get(f"food_{food_key}_100g", food_key)
        food_values = _food_values(food_rows, source_col)
        target = scalar_values.get(target_key)
        if target is None or not np.isfinite(float(target)) or float(target) <= 0:
            frame[feature] = np.nan
        else:
            frame[feature] = (food_values / float(target) * 100.0).clip(lower=0, upper=100)
    if "food_nutrient_completeness" in features:
        available = []
        for source_column in FOOD_SOURCE_COLUMNS:
            source = _food_values(food_rows, source_column)
            available.append(source.notna() & source.ge(0))
        frame["food_nutrient_completeness"] = pd.concat(available, axis=1).sum(axis=1) / len(available)
    # Match training schema exactly and leave unavailable fields missing for the fitted imputer.
    for feature in features:
        if feature not in frame.columns:
            frame[feature] = np.nan
    return frame.loc[:, features]


def rank_food_candidates(model, metadata: dict, food_db: pd.DataFrame, profile: dict,
                         reference: dict, gaps: dict, diet_pattern: str = "Any",
                         allergy_terms: list[str] | None = None,
                         excluded_terms: list[str] | None = None,
                         top_n: int = 8) -> pd.DataFrame:
    """Filter first, then rank remaining foods with the experimental model."""
    compatible = filter_compatible_foods(food_db, diet_pattern, allergy_terms, excluded_terms)
    if compatible.empty:
        return pd.DataFrame()
    features = metadata.get("feature_list")
    if not isinstance(features, list) or not features:
        raise ValueError("Model has no valid feature schema")
    feature_frame = build_live_feature_frame(compatible, profile, reference, features)
    scores = np.clip(np.asarray(model.predict(feature_frame), dtype=float), 0, 100)
    if len(scores) != len(compatible) or not np.isfinite(scores).all():
        raise ValueError("Model returned invalid candidate scores")
    results = compatible.copy()
    results["predicted_suitability_score"] = scores
    results["model_version"] = metadata["model_version"]
    results["model_status"] = "Experimental ML-assisted recommendation; trained on synthetic nutrition scenarios"
    results["data_completeness_pct"] = (feature_frame[FOOD_COMPOSITION_FEATURES].notna().sum(axis=1) / len(FOOD_COMPOSITION_FEATURES) * 100).round(1)
    results["allergen_information"] = (
        results["allergens"].where(results["allergens"].notna() & results["allergens"].astype("string").str.strip().ne(""), "Not available")
        if "allergens" in results else "Not available"
    )
    results["diet_classification"] = results["diet_type"].astype("string").fillna("Unknown; review") if "diet_type" in results else "Unknown; review"
    results["nutrition_context"] = results.apply(lambda row: _nutrition_context(row, gaps), axis=1)
    results = results.sort_values(["predicted_suitability_score", "food_name"], ascending=[False, True], kind="stable")
    results.insert(0, "predicted_rank", range(1, len(results) + 1))
    return results.head(top_n).reset_index(drop=True)


def _nutrition_context(food: pd.Series, gaps: dict) -> str:
    reasons = []
    for key, unit in NUTRIENT_UNITS.items():
        if key not in food.index or key not in gaps or pd.isna(food[key]) or float(gaps[key]) <= 0:
            continue
        amount = float(food[key])
        if amount > 0:
            reasons.append(f"{amount:g} {unit}/100 g {NUTRIENT_LABELS.get(key, key)}")
    if reasons:
        return "Nutrition context per 100 g: " + "; ".join(reasons)
    return "Ranked by an experimental synthetic nutrition teacher; not a predicted health benefit."
