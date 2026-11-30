from __future__ import annotations
import pandas as pd

GAP_TO_FOOD_COLUMN = {
    "protein_g": "protein_g", "fibre_g": "fibre_g", "calcium_mg": "calcium_mg",
    "iron_mg": "iron_mg", "folate_ug": "folate_ug", "vitamin_b12_ug": "vitamin_b12_ug",
    "vitamin_c_mg": "vitamin_c_mg",
}


def filter_compatible_foods(food_db: pd.DataFrame, diet_pattern: str = "Any",
                            allergy_terms: list[str] | None = None,
                            excluded_terms: list[str] | None = None) -> pd.DataFrame:
    """Apply hard compatibility filters before rule-based or ML ranking."""
    if food_db is None or food_db.empty:
        return pd.DataFrame()
    allergy_terms = [x.lower() for x in (allergy_terms or [])]
    excluded_terms = [x.lower() for x in (excluded_terms or [])]
    df = food_db.copy()
    if "diet_type" in df.columns and diet_pattern.lower() != "any":
        diet = diet_pattern.lower()
        if diet == "vegan":
            allowed = {"vegan"}
        elif diet == "vegetarian":
            allowed = {"vegetarian", "vegan"}
        elif diet == "eggetarian":
            allowed = {"eggetarian", "vegetarian", "vegan"}
        elif diet == "jain":
            allowed = {"jain"}
        elif diet == "non-vegetarian":
            allowed = {"non-vegetarian", "vegetarian", "vegan", "eggetarian", "jain"}
        else:  # Customized or unsupported labels need user review; don't guess compatibility.
            allowed = set()
        labels = df["diet_type"].astype("string").str.strip().str.lower().str.replace("_", "-", regex=False)
        df = df[labels.isin(allowed)]
    if allergy_terms:
        allergy_col = df.get("allergens", pd.Series(pd.NA, index=df.index)).astype("string").str.lower()
        unknown_labels = {"", "unknown", "not available", "not reported", "not specified", "unspecified", "n/a"}
        known_allergens = allergy_col.notna() & ~allergy_col.str.strip().isin(unknown_labels)
        name_col = df["food_name"].astype(str).str.lower()
        keep = known_allergens & ~allergy_col.fillna("").apply(lambda s: any(term in s for term in allergy_terms))
        keep &= ~name_col.apply(lambda s: any(term in s for term in allergy_terms))
        df = df[keep]
    if excluded_terms:
        name_col = df["food_name"].astype(str).str.lower()
        df = df[~name_col.apply(lambda s: any(term in s for term in excluded_terms))]
    if df.empty:
        return pd.DataFrame()
    return df


def recommend_foods(food_db: pd.DataFrame, gaps: dict, diet_pattern: str = "Any",
                    allergy_terms: list[str] | None = None,
                    excluded_terms: list[str] | None = None,
                    top_n: int = 8) -> pd.DataFrame:
    """Optimise candidate portions to address calculable reference gaps.

    Missing composition values are not interpreted as zero. Foods with incomplete values
    for a nutrient being optimised are excluded from that optimisation task. This is not a
    disease-specific or therapeutic diet prescription.
    """
    df = filter_compatible_foods(food_db, diet_pattern, allergy_terms, excluded_terms)
    if df.empty:
        return pd.DataFrame()

    targets = {k: max(0.0, float(v)) for k, v in gaps.items() if k in GAP_TO_FOOD_COLUMN and float(v) > 0}
    targets = {k: v for k, v in targets.items() if GAP_TO_FOOD_COLUMN[k] in df.columns}
    if not targets:
        return pd.DataFrame()

    nutrient_cols = [GAP_TO_FOOD_COLUMN[k] for k in targets]
    for col in nutrient_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Do not treat missing nutrient-analysis values as zero contribution.
    df = df.dropna(subset=nutrient_cols)
    df = df[(df[nutrient_cols] >= 0).all(axis=1)]
    if df.empty:
        return pd.DataFrame()

    # A continuous linear program chooses bounded portions and explicitly
    # retains unmet-gap slack. SciPy's HiGHS solver works on Windows/Linux.
    try:
        from scipy.optimize import linprog

        max_portion = pd.to_numeric(df.get("max_recommendation_g", pd.Series(100, index=df.index)), errors="coerce").fillna(100).clip(0, 250)
        cost_col = pd.to_numeric(df.get("cost_inr_per_100g", pd.Series(float("nan"), index=df.index)), errors="coerce")
        have_cost = bool(cost_col.notna().all() and cost_col.gt(0).all())
        food_count = len(df)
        nutrient_count = len(targets)
        objective = [
            (float(cost_col.loc[idx]) / 100.0 if have_cost else 1.0)
            for idx in df.index
        ] + [10000.0 / max(targets[n], 1.0) for n in targets]
        constraints = []
        limits = []
        for slack_index, (nutrient, gap) in enumerate(targets.items()):
            col = GAP_TO_FOOD_COLUMN[nutrient]
            constraints.append(
                [-float(df.loc[idx, col]) / 100.0 for idx in df.index]
                + [-1.0 if i == slack_index else 0.0 for i in range(nutrient_count)]
            )
            limits.append(-gap)
        bounds = [(0.0, float(max_portion.loc[idx])) for idx in df.index] + [(0.0, None)] * nutrient_count
        solution = linprog(objective, A_ub=constraints, b_ub=limits, bounds=bounds, method="highs")
        if not solution.success:
            return pd.DataFrame()
        rows = []
        for i, idx in enumerate(df.index):
            grams = float(solution.x[i])
            if grams >= 1.0:
                rec = {"food_name": df.loc[idx, "food_name"], "suggested_candidate_quantity_g": round(grams, 1)}
                rec["allergen_information"] = (
                    "Not available" if "allergens" not in df.columns or pd.isna(df.loc[idx, "allergens"])
                    or not str(df.loc[idx, "allergens"]).strip() else str(df.loc[idx, "allergens"])
                )
                rec["diet_classification"] = str(df.loc[idx, "diet_type"]) if "diet_type" in df.columns and pd.notna(df.loc[idx, "diet_type"]) else "Unknown; review"
                rec["quantity_bound_note"] = "Operational search cap only; not a clinical serving maximum"
                for nutrient, col in GAP_TO_FOOD_COLUMN.items():
                    if col in df.columns and pd.notna(df.loc[idx, col]):
                        rec[f"{nutrient}_contribution"] = round(grams * float(df.loc[idx, col]) / 100.0, 2)
                rec["source"] = df.loc[idx, "source"] if "source" in df.columns else "Not recorded"
                rec["price_note"] = "Uses complete supplied prices" if have_cost else "No price estimate; incomplete price data"
                rows.append(rec)
        return pd.DataFrame(rows).sort_values("suggested_candidate_quantity_g", ascending=False).head(top_n) if rows else pd.DataFrame()
    except ImportError:
        return pd.DataFrame()
