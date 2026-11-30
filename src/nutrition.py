from __future__ import annotations
import math
from pathlib import Path
import pandas as pd

FOOD_NUTRIENTS = [
    "energy_kcal", "protein_g", "carbohydrate_g", "fat_g", "fibre_g",
    "calcium_mg", "iron_mg", "vitamin_b12_ug", "folate_ug", "vitamin_c_mg", "sodium_mg",
    "potassium_mg", "phosphorus_mg", "vitamin_a_ug_rae", "vitamin_d2_ug",
]


def calculate_bmi(weight_kg: float, height_cm: float) -> float:
    weight, height = float(weight_kg), float(height_cm)
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("Weight must be a positive number")
    if not math.isfinite(height) or height <= 0:
        raise ValueError("Height must be a positive number")
    return weight / (height / 100.0) ** 2


def quantity_to_grams(quantity: float, unit: str = "g") -> float:
    """Convert mass units to grams; volume conversion needs food-specific density."""
    value = float(quantity)
    if not math.isfinite(value) or value < 0:
        raise ValueError("Quantity must be a finite, non-negative number")
    unit_key = str(unit).strip().lower()
    factors = {"g": 1.0, "gram": 1.0, "grams": 1.0, "kg": 1000.0, "kilogram": 1000.0, "kilograms": 1000.0}
    if unit_key not in factors:
        raise ValueError("Quantity unit must be grams (g) or kilograms (kg); volume conversion needs food-specific density")
    return value * factors[unit_key]


def build_adult_reference(sex: str, activity: str = "Sedentary", age: int = 35) -> dict:
    """ICMR-NIN 2020 screening references for adults; not therapeutic targets.

    For age 60+, returns the separately published Indian elderly table values.
    Energy there is an EAR/EER, not an RDA; other listed values are RDA.
    """
    s = sex.strip().lower()
    a = activity.strip().lower()
    if s not in {"male", "female"}:
        raise ValueError("Reference sex must be Male or Female")
    if a not in {"sedentary", "moderate", "heavy"}:
        raise ValueError("Activity must be Sedentary, Moderate or Heavy")
    if not 18 <= int(age) <= 120:
        raise ValueError("This reference engine covers adults aged 18 and above")
    if int(age) >= 60:
        elderly_path = Path(__file__).resolve().parents[1] / "data" / "icmr_nin_elderly_rda_2020.csv"
        elderly_frame = pd.read_csv(elderly_path)
        elderly_frame = elderly_frame.loc[elderly_frame["sex"].str.lower() == s]
        result = dict(zip(elderly_frame["nutrient_key"], pd.to_numeric(elderly_frame["value"], errors="raise")))
        result["energy_reference_type"] = "EAR/EER; not an RDA"
        result["reference_group"] = f"ICMR-NIN 2020 summary, {s} aged 60+"
        result["activity_note"] = "Elderly reference values are not activity-stratified"
        return result
    if s == "male":
        values = {
            "protein_g": 54.0, "fibre_g": {"sedentary": 30.0, "moderate": 40.0, "heavy": 50.0}[a],
            "calcium_mg": 1000.0, "iron_mg": 19.0, "magnesium_mg": 440.0,
            "zinc_mg": 17.0, "iodine_ug": 140.0, "thiamine_mg": {"sedentary": 1.4, "moderate": 1.8, "heavy": 2.3}[a],
            "riboflavin_mg": {"sedentary": 2.0, "moderate": 2.5, "heavy": 3.2}[a],
            "niacin_mg": {"sedentary": 14.0, "moderate": 18.0, "heavy": 23.0}[a],
            "vitamin_b6_mg": {"sedentary": 1.9, "moderate": 2.4, "heavy": 3.1}[a],
            "folate_ug": 300.0, "vitamin_b12_ug": 2.2, "vitamin_c_mg": 80.0,
            "vitamin_a_ug_rae": 1000.0, "vitamin_d_iu": 600.0,
            "vitamin_e_mg": 7.5, "vitamin_k_ug": 55.0,
        }
    else:
        values = {
            "protein_g": 46.0, "fibre_g": {"sedentary": 25.0, "moderate": 30.0, "heavy": 40.0}[a],
            "calcium_mg": 1000.0, "iron_mg": 29.0, "magnesium_mg": 370.0,
            "zinc_mg": 13.2, "iodine_ug": 140.0, "thiamine_mg": {"sedentary": 1.4, "moderate": 1.7, "heavy": 2.2}[a],
            "riboflavin_mg": {"sedentary": 1.9, "moderate": 2.4, "heavy": 3.1}[a],
            "niacin_mg": {"sedentary": 11.0, "moderate": 14.0, "heavy": 18.0}[a],
            "vitamin_b6_mg": {"sedentary": 1.9, "moderate": 1.9, "heavy": 2.4}[a],
            "folate_ug": 220.0, "vitamin_b12_ug": 2.2, "vitamin_c_mg": 65.0,
            "vitamin_a_ug_rae": 840.0, "vitamin_d_iu": 600.0,
            "vitamin_e_mg": 7.5, "vitamin_k_ug": 55.0,
        }
    values["reference_group"] = f"ICMR-NIN 2020 adult {s}; {a} activity"
    values["energy_reference_type"] = "Not available in bundled reference table"
    return values


def calculate_daily_totals(intake: pd.DataFrame, food_db: pd.DataFrame) -> dict:
    if intake is None or intake.empty:
        return {
            **{n: None for n in FOOD_NUTRIENTS},
            "_nutrient_coverage": {
                n: {"entries": 0, "valid_entries": 0, "missing_entries": 0,
                    "missing_foods": [], "missing_reasons": {}, "complete": False}
                for n in FOOD_NUTRIENTS
            },
        }
    required = {"food_name", "quantity_g"}
    if not required.issubset(intake.columns):
        raise ValueError("Intake table must contain food_name and quantity_g")
    if "food_name" not in food_db.columns:
        raise ValueError("Food table must contain a food_name column")
    rows = intake.copy()
    rows["food_name"] = rows["food_name"].astype("string").str.strip()
    rows["quantity_g"] = pd.to_numeric(rows["quantity_g"], errors="coerce")
    blank = rows["food_name"].isna() | rows["food_name"].eq("")
    if (rows["quantity_g"].notna() & ~blank).any() and rows.loc[rows["quantity_g"].notna() & ~blank, "quantity_g"].lt(0).any():
        raise ValueError("Food quantities cannot be negative")
    rows = rows.loc[~blank].copy()
    if rows["quantity_g"].isna().any():
        raise ValueError("Enter a quantity in grams for every selected food")
    if not rows["quantity_g"].map(lambda x: pd.notna(x) and abs(float(x)) != float("inf")).all():
        raise ValueError("Food quantities must be finite numbers")
    food = food_db.copy()
    food["food_name"] = food["food_name"].astype("string").str.strip()
    join_cols = ["food_name"]
    if "food_state" in rows.columns and "food_state" in food.columns:
        join_cols.append("food_state")
    elif "food_state" in food.columns and food["food_name"].duplicated().any():
        raise ValueError("Food names are duplicated across states; include food_state in the intake table")
    if food.duplicated(join_cols).any():
        raise ValueError("Food table contains duplicate food/state records")
    merged = rows.merge(food, on=join_cols, how="left", validate="many_to_one", indicator=True)
    missing_foods = merged.loc[merged["_merge"] == "left_only", "food_name"].astype(str).unique().tolist()
    if missing_foods:
        raise ValueError("Food not found in composition table: " + ", ".join(missing_foods))
    merged = merged.drop(columns="_merge")
    result = {}
    coverage = {}
    quantities = merged["quantity_g"].astype(float)
    for nutrient in FOOD_NUTRIENTS:
        source_column = nutrient
        if nutrient == "vitamin_d2_ug" and "vitamin_d_ug" in merged.columns and "source" in merged.columns:
            is_d2 = merged["source"].astype("string").str.contains(
                "vitamin_d_ug represents D2 only", case=False, regex=False, na=False
            )
            raw_values = merged["vitamin_d_ug"].where(is_d2, pd.NA)
            source_column = "vitamin_d_ug"
        else:
            raw_values = merged[nutrient] if nutrient in merged.columns else pd.Series(pd.NA, index=merged.index)
        values = pd.to_numeric(raw_values, errors="coerce")
        finite = values.map(lambda x: pd.notna(x) and math.isfinite(float(x)))
        negative = finite & values.lt(0)
        if negative.any():
            raise ValueError(f"Negative composition values are invalid for {nutrient}")
        valid = finite & ~negative
        missing_mask = ~valid
        missing_foods = merged.loc[missing_mask, "food_name"].astype(str).unique().tolist()
        source_column_has_values = (
            source_column in food_db.columns and food_db[source_column].notna().any()
        )
        reasons: dict[str, list[str]] = {}
        for idx in merged.index[missing_mask]:
            raw = raw_values.loc[idx]
            label = str(raw).strip().lower() if pd.notna(raw) else ""
            if label and (label.startswith("<") or "below detection" in label or "below detectable" in label or "less than detection" in label):
                reason = "below_detection_limit"
            elif source_column not in food_db.columns or pd.isna(raw):
                reason = "not_reported" if not source_column_has_values else "missing_value"
            else:
                reason = "invalid_value"
            reasons.setdefault(reason, []).append(str(merged.loc[idx, "food_name"]))
        is_complete = bool(valid.all())
        coverage[nutrient] = {
            "entries": int(len(merged)),
            "valid_entries": int(valid.sum()),
            "missing_entries": int(missing_mask.sum()),
            "missing_foods": missing_foods,
            "missing_reasons": {reason: list(dict.fromkeys(names)) for reason, names in reasons.items()},
            "complete": is_complete,
        }
        # Partial sums are withheld: a displayed daily total must cover every diary entry.
        result[nutrient] = float((quantities * values / 100.0).sum()) if is_complete else None
    result["_nutrient_coverage"] = coverage
    return result


def assess_intake(totals: dict, reference: dict) -> list[dict]:
    mapping = {
        "protein_g": ("Protein", "g"), "fibre_g": ("Dietary fibre", "g"),
        "calcium_mg": ("Calcium", "mg"), "iron_mg": ("Iron", "mg"),
        "folate_ug": ("Folate", "µg"), "vitamin_b12_ug": ("Vitamin B12", "µg"),
        "vitamin_c_mg": ("Vitamin C", "mg"), "vitamin_a_ug_rae": ("Vitamin A (RAE)", "µg RAE"),
    }
    rows = []
    for key, (label, unit) in mapping.items():
        if key not in reference:
            continue
        ref_value = float(reference[key])
        coverage = totals.get("_nutrient_coverage", {}).get(key, {})
        raw_intake = totals.get(key)
        if raw_intake is None or (coverage and not coverage.get("complete", False)):
            rows.append({
                "nutrient": label, "intake": "Not assessed — composition data unavailable",
                "reference_value": ref_value, "unit": unit, "reference_coverage_%": None,
                "nutrient_key": key, "intake_value": None,
                "interpretation": "Not assessed — composition data unavailable",
            })
            continue
        intake_value = float(raw_intake)
        rows.append({
            "nutrient": label,
            "intake": round(intake_value, 2),
            "reference_value": ref_value,
            "unit": unit,
            "reference_coverage_%": round(100.0 * intake_value / ref_value, 1) if ref_value else None,
            "nutrient_key": key,
            "intake_value": intake_value,
            "interpretation": "Below reference on this day; not a diagnosis" if intake_value < ref_value else "At/above reference on this day",
        })
    return rows
