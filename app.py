from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.nutrition import (  # noqa: E402
    FOOD_NUTRIENTS,
    assess_intake,
    build_adult_reference,
    calculate_bmi,
    calculate_daily_totals,
)
from src.recommender import recommend_foods  # noqa: E402
from src.reporting import render_report_html  # noqa: E402
from src.workbook_import import load_ifct_foods  # noqa: E402
from src.profile_logic import sanitize_reproductive_state  # noqa: E402
from src.ml_recommendation_engine import load_active_food_ranker, rank_food_candidates  # noqa: E402

st.set_page_config(page_title="NutriGuide India", page_icon="🥗", layout="wide")

WORKBOOK_PATH = ROOT / "data" / "original" / "NutriGuide_Integrated_Person_Food_100k.xlsx"


@st.cache_data(show_spinner="Loading IFCT food composition data")
def _cached_ifct_foods(path: str, modified_ns: int) -> pd.DataFrame:
    return load_ifct_foods(path)


@st.cache_resource(show_spinner=False)
def _cached_food_ranker(registry_path: str):
    return load_active_food_ranker(registry_path)


def _clear_female_state() -> None:
    if st.session_state.get("sex_reference") != "Female":
        for key in ("pregnancy_status", "pregnancy_trimester", "lactation_status", "lactation_stage", "menstrual_status", "menopause_status"):
            st.session_state.pop(key, None)


def _clear_trimester_when_not_applicable() -> None:
    if st.session_state.get("pregnancy_status") != "Pregnant":
        st.session_state.pop("pregnancy_trimester", None)


def _clear_lactation_stage_when_not_applicable() -> None:
    if st.session_state.get("lactation_status") != "Lactating":
        st.session_state.pop("lactation_stage", None)

st.title("NutriGuide India")
st.caption("Personal nutrition tracking using Indian reference values and user supplied food data")
st.warning(
    "Educational nutrition prototype, not a medical device. A one-day intake comparison cannot diagnose a deficiency. "
    "Do not use this app to change medicines, start supplements, or treat a health condition."
)

with st.sidebar:
    st.header("Personal profile")
    st.caption("Profile inputs affect only the calculations described below. Health conditions are recorded for overview context; no disease-specific model or diet rules are used.")
    age = st.number_input("Age (years)", min_value=18, max_value=110, value=35, step=1)
    sex = st.selectbox("Physiological reference category", ["Male", "Female", "Reference not specified"], key="sex_reference", on_change=_clear_female_state,
                       help="This selects a category used by population nutrition references; it is not a statement about gender identity. Choose not specified to avoid sex-specific assumptions.")
    height_cm = st.number_input("Height (cm)", min_value=100.0, max_value=230.0, value=165.0, step=0.5)
    weight_kg = st.number_input("Weight (kg)", min_value=25.0, max_value=250.0, value=65.0, step=0.5)
    activity = st.selectbox("Activity category", ["Sedentary", "Moderate", "Heavy"])
    diet_pattern = st.selectbox("Diet preference", ["Any", "Vegetarian", "Vegan", "Eggetarian", "Non-vegetarian", "Jain", "Other / customized"])
    conditions = st.multiselect(
        "Health conditions (overview only)",
        ["Diabetes", "Hypertension", "Chronic kidney disease", "Heart disease", "Coeliac disease", "Difficulty swallowing"],
    )
    allergies_text = st.text_input("Food allergies (comma-separated)")
    excluded_foods_text = st.text_input("Disliked or excluded foods (comma-separated)")
    reproductive = {"pregnancy_status": None, "trimester": None, "lactation_status": None,
                    "lactation_stage": None, "menstrual_status": None, "menopause_status": None}
    if sex == "Female":
        with st.expander("Reproductive and life stage information (optional)"):
            reproductive["pregnancy_status"] = st.selectbox("Pregnancy status", ["Not pregnant", "Pregnant", "Prefer not to say / unknown"], key="pregnancy_status", on_change=_clear_trimester_when_not_applicable)
            if reproductive["pregnancy_status"] == "Pregnant":
                reproductive["trimester"] = st.selectbox("Pregnancy trimester", ["First trimester", "Second trimester", "Third trimester"], key="pregnancy_trimester")
            reproductive["lactation_status"] = st.selectbox("Lactation status", ["Not lactating", "Lactating", "Prefer not to say"], key="lactation_status", on_change=_clear_lactation_stage_when_not_applicable)
            if reproductive["lactation_status"] == "Lactating":
                reproductive["lactation_stage"] = st.selectbox("Lactation stage", ["0–6 months", "7–12 months"], key="lactation_stage")
                st.info("These stages appear in the source population table, but the extracted references do not give maternal age bounds. Personalized targets and food candidates remain paused for lactation.")
            reproductive["menstrual_status"] = st.selectbox("Menstrual status (optional)", ["Prefer not to say", "Regular", "Irregular", "Not currently menstruating"], key="menstrual_status")
            reproductive["menopause_status"] = st.selectbox("Menopause status (optional)", ["Prefer not to say", "Pre-menopause", "Perimenopause", "Post-menopause"], key="menopause_status")
    st.divider()
    uploaded_foods = st.file_uploader("Optionally replace food table with a verified CSV", type=["csv"])
    st.download_button(
        "Download blank food table",
        (ROOT / "data" / "food_composition_template.csv").read_bytes(),
        file_name="food_composition_template.csv",
        mime="text/csv",
    )

reference = build_adult_reference(sex, activity, age=age) if sex in {"Male", "Female"} else {}
reproductive_reference_unavailable = bool(
    sex == "Female" and (
        reproductive["pregnancy_status"] != "Not pregnant"
        or reproductive["lactation_status"] != "Not lactating"
    )
)
if reproductive_reference_unavailable:
    reference = {}
try:
    bmi = calculate_bmi(weight_kg, height_cm)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

if uploaded_foods is not None:
    try:
        food_db = pd.read_csv(uploaded_foods)
        missing = sorted({"food_name"} - set(food_db.columns))
        if missing:
            st.error("Food table is missing required columns: " + ", ".join(missing))
            food_db = None
        else:
            food_db["food_name"] = food_db["food_name"].astype("string").str.strip()
            food_db = food_db.dropna(subset=["food_name"])
            if "food_state" in food_db:
                food_db["food_state"] = food_db["food_state"].fillna("").astype(str).str.strip()
            st.sidebar.success(f"Loaded {len(food_db)} food records")
    except Exception as exc:
        st.sidebar.error(f"Could not read the CSV: {exc}")
        food_db = None
else:
    try:
        if WORKBOOK_PATH.is_file():
            food_db = _cached_ifct_foods(str(WORKBOOK_PATH), WORKBOOK_PATH.stat().st_mtime_ns)
            st.sidebar.success(f"Loaded {len(food_db)} IFCT food records from the local workbook")
        else:
            public_food_path = ROOT / "data" / "ifct_foods_528.csv"
            food_db = pd.read_csv(public_food_path) if public_food_path.is_file() else None
            if food_db is not None:
                st.sidebar.success(f"Loaded {len(food_db)} IFCT food records")
    except Exception as exc:
        food_db = None
        st.sidebar.error(f"Could not load IFCT sheet from the local workbook: {exc}")

profile = {"age": int(age), "sex": sex, "height_cm": float(height_cm), "weight_kg": float(weight_kg), "bmi": bmi,
           "activity": activity, "diet_preference": diet_pattern, "health_conditions_for_context": conditions,
           "reproductive_information": sanitize_reproductive_state(sex, reproductive)}
intake = pd.DataFrame(columns=["food_name", "food_state", "quantity_g"])
totals = None
assessment = []
recommendations = pd.DataFrame()

tab_dashboard, tab_diary, tab_meal_plan, tab_assessment, tab_recommendations, tab_research = st.tabs(
    ["Overview", "Food diary", "Meal plan", "Nutrient assessment", "Food ideas", "Research status"]
)

with tab_diary:
    st.subheader("Today's food and drinks")
    st.caption("To see nutrient requirements, open **Nutrient assessment**. Reference values are based on the selected age/sex/activity group; actual intake appears after foods are logged.")
    st.info("One day means all food rows you enter here for that day. Add a separate row for each food at breakfast, lunch, snacks, and dinner; the daily totals add every row together. The app does not save a calendar history or create meals automatically.")
    st.info("IFCT 2017 does not report every nutrient. Each nutrient is calculated independently; a daily total is shown only when every logged food has a valid value for that nutrient. Missing values are never treated as zero.")
    if food_db is None or food_db.empty:
        st.info("Upload a verified food composition CSV first.")
    else:
        choices = food_db.copy()
        if "food_state" in choices.columns:
            choices = choices.drop_duplicates(["food_name", "food_state"]).copy()
            choices["_food_choice"] = choices["food_name"].astype(str) + " — " + choices["food_state"].astype(str)
        else:
            choices["_food_choice"] = choices["food_name"].astype(str)
        name_options = choices["_food_choice"].tolist()
        # Start with no suggested meal or quantity; the user logs what they actually ate.
        default = pd.DataFrame(columns=["meal", "food_name", "quantity_g"])
        diary = st.data_editor(
            default,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "meal": st.column_config.SelectboxColumn("Meal", options=["Breakfast", "Lunch", "Snack", "Dinner"], required=False),
                "food_name": st.column_config.SelectboxColumn("Food", options=name_options, required=False),
                "quantity_g": st.column_config.NumberColumn("Amount eaten (g)", min_value=0.0, step=5.0, required=False),
            },
            key="daily_food_diary_v2",
        )
        diary = diary.copy()
        diary["meal"] = diary["meal"].astype("string").str.strip()
        diary["food_name"] = diary["food_name"].astype("string").str.strip()
        has_content = diary["meal"].notna() | diary["food_name"].notna() | diary["quantity_g"].notna()
        diary = diary.loc[has_content].copy()
        choice_error = False
        if diary.empty:
            st.info("No foods logged yet. Use **Add row** in the table to record what you ate. A blank diary is not treated as zero intake.")
        else:
            if "food_state" in food_db.columns:
                identity = choices.set_index("_food_choice")[["food_name", "food_state"]]
                selected_food = diary["food_name"].notna() & diary["food_name"].ne("")
                unknown_choices = selected_food & ~diary["food_name"].isin(identity.index)
                if unknown_choices.any():
                    st.error("Select a food with its preparation state for every diary row.")
                    choice_error = True
                else:
                    selected = selected_food
                    diary.loc[selected, "food_state"] = diary.loc[selected, "food_name"].map(identity["food_state"])
                    diary.loc[selected, "food_name"] = diary.loc[selected, "food_name"].map(identity["food_name"])
            incomplete_food = diary["food_name"].isna().any() or diary["food_name"].eq("").any()
            incomplete_meal = diary["meal"].isna().any() or diary["meal"].eq("").any()
            if choice_error:
                totals = None
            elif incomplete_food:
                totals = None
                st.warning("Choose a food for each started row, or remove the row before calculating the day.")
            elif incomplete_meal:
                totals = None
                st.warning("Choose a meal label for each food entry. The label groups foods; all meal groups still add into the same daily total.")
            else:
                try:
                    totals = calculate_daily_totals(diary, food_db)
                    intake = diary.copy()
                    meals_logged = diary["meal"].nunique()
                    st.success(f"Logged {len(diary)} food entries across {meals_logged} meal group(s). Daily totals include every row above.")
                except (ValueError, KeyError) as exc:
                    st.error(f"Could not calculate this diary: {exc}")
                    totals = None
        if totals is not None:
            st.dataframe(diary, use_container_width=True, hide_index=True)
            meal_rows = []
            for meal, meal_intake in intake.groupby("meal", sort=False):
                meal_totals = calculate_daily_totals(meal_intake, food_db)
                meal_rows.append({
                    "Meal": meal,
                    "Food entries": len(meal_intake),
                    "Foods": ", ".join(meal_intake["food_name"].astype(str)),
                    "Energy (kcal)": round(meal_totals["energy_kcal"], 1) if meal_totals["energy_kcal"] is not None else "Unavailable for this meal",
                    "Protein (g)": round(meal_totals["protein_g"], 1) if meal_totals["protein_g"] is not None else "Unavailable for this meal",
                })
            st.markdown("**Meal breakdown (these rows are included in the daily total)**")
            st.dataframe(pd.DataFrame(meal_rows), use_container_width=True, hide_index=True)
            coverage_rows = [{
                "Nutrient": nutrient,
                "Diary entries": detail["entries"],
                "With valid values": detail["valid_entries"],
                "Missing/invalid": detail["missing_entries"],
                "Missing foods": ", ".join(detail["missing_foods"]) or "—",
                "Missing-value status": "; ".join(
                    f"{reason}: {', '.join(names)}" for reason, names in detail["missing_reasons"].items()
                ) or "—",
                "Daily total": f"{totals[nutrient]:.2f}" if totals[nutrient] is not None else "Not available for complete diary calculation",
            } for nutrient, detail in totals["_nutrient_coverage"].items()]
            st.markdown("**Nutrient coverage**")
            st.dataframe(pd.DataFrame(coverage_rows), use_container_width=True, hide_index=True)
            st.caption("Amounts are edible grams. Convert kg to g before entry; mL or household portions need food-specific density and are not assumed to equal grams. These are entries for one day in this session, not a saved meal history.")

with tab_dashboard:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Age", f"{age} years")
    c2.metric("BMI", f"{bmi:.1f}")
    c3.metric("Reference group", "Older adult 60+" if age >= 60 else f"Adult {sex.lower()}")
    c4.metric("Activity", "Not stratified" if age >= 60 else activity)
    if totals is not None:
        energy, protein, iron, b12 = st.columns(4)
        energy.metric("Today · energy", f"{totals['energy_kcal']:.0f} kcal")
        protein.metric("Today · protein", f"{totals['protein_g']:.1f} g")
        iron.metric("Today · iron", f"{totals['iron_mg']:.1f} mg")
        b12.metric("Today · vitamin B12", f"{totals['vitamin_b12_ug']:.1f} µg" if totals["vitamin_b12_ug"] is not None else "Unavailable")
    if age >= 60:
        st.info(
            "Older adult reference mode: the displayed ICMR-NIN 2020 table provides a 60+ reference group. "
            "It is a population reference and does not account for frailty, kidney function, medicines, appetite, "
            "chewing or swallowing. The energy figure is an EAR/EER, not an RDA."
        )
    st.markdown("**Health conditions recorded for context**")
    st.write(", ".join(conditions) if conditions else "None selected")
    if food_db is None:
        st.info("Place the supplied workbook in data/original or upload a verified food composition CSV in the sidebar to calculate a food diary.")
    else:
        st.success(f"Food composition table ready: {len(food_db)} food records. Raw and cooked foods should be separate entries.")
    st.caption("The app reads food composition from the local supplied workbook when present. Missing nutrient values are preserved and never treated as zero.")
    st.subheader("How to use the daily view")
    st.markdown(
        "1. **Log one day:** add every food you ate as its own row and choose its meal. The day total adds breakfast, lunch, snacks, and dinner together. "
        "2. **Review what is calculable:** the app totals only nutrients with values for every logged food; incomplete nutrients are marked unavailable. "
        "3. **Interpret carefully:** reference comparisons are screening context for that logged day, not a diagnosis. Food Ideas are optional candidate additions, not a meal plan. Health conditions are shown for profile context and do not change calculations. "
        "Your diary is held only in this current app session and is not a saved calendar history."
    )

with tab_meal_plan:
    st.subheader("Meals and health status")
    st.warning("**Health status: not assessed.** BMI and one day of food intake cannot determine whether someone is healthy or diagnose a condition.")
    st.info("This is a general meal structure, not a personalized prescription or an automatic food menu. Profiled health conditions are displayed in Overview only and do not alter this outline.")

    st.markdown("**General meal structure · no prescribed portions**")
    meal_columns = st.columns(2)
    meal_outline = [
        ("Breakfast", "A grain or millet with a pulse/bean or another protein food; add a fruit or vegetable."),
        ("Lunch", "A grain or millet, pulses/beans, and vegetables; plain curd can be one option if suitable."),
        ("Snack", "A fruit or vegetable, nuts/seeds, plain curd, or boiled/roasted beans."),
        ("Dinner", "A grain or millet with pulses/beans and vegetables; choose variety across the day."),
    ]
    for row_start in (0, 2):
        for column, (meal_name, description) in zip(meal_columns, meal_outline[row_start:row_start + 2]):
            with column:
                with st.container(border=True):
                    st.markdown(f"**{meal_name}**")
                    st.write(description)

    st.caption("This general outline follows food-group principles in the ICMR-NIN Dietary Guidelines for Indians 2024. The uploaded IFCT file contains individual food compositions, not recipes or cooked-dish portions, so the app does not invent dishes or cooking yields.")
    st.markdown("[ICMR-NIN Dietary Guidelines for Indians 2024](https://www.nin.res.in/dietaryguidelines/pdfjs/locale/DGI_2024.pdf) · [NCDC diabetes guidance](https://ncdc.mohfw.gov.in/wp-content/uploads/2024/11/Diabetes-Mellitus-English.pdf) · [NCDC hypertension guidance](https://ncdc.mohfw.gov.in/wp-content/uploads/2024/11/Hypertension-English-FAQs.pdf)")

    if food_db is not None:
        st.info(f"The uploaded table has {len(food_db)} foods. It supports nutrient lookup, but contains food records rather than validated recipes, cooked portions, or meal schedules.")
    st.info("No disease-specific model is enabled. Health conditions are retained only as profile context; discuss condition-specific meal choices with the treating clinician or dietitian.")

with tab_assessment:
    st.subheader("Nutrient requirements and daily intake")
    if sex == "Reference not specified":
        st.info("Reference value not available for this profile. Sex-specific targets are not guessed; BMI and food composition totals remain available.")
    if reproductive_reference_unavailable:
        st.warning("Reference value not available for this profile. The supplied references do not provide a verified pregnancy or lactation mapping, so personalized targets and candidate recommendations are paused. Please review nutrition needs with a qualified healthcare professional.")
    unit_by_key = {
        "energy_kcal": "kcal", "protein_g": "g", "fibre_g": "g", "calcium_mg": "mg",
        "iron_mg": "mg", "magnesium_mg": "mg", "zinc_mg": "mg", "iodine_ug": "µg",
        "thiamine_mg": "mg", "riboflavin_mg": "mg", "niacin_mg": "mg", "vitamin_b6_mg": "mg",
        "folate_ug": "µg", "vitamin_b12_ug": "µg", "vitamin_c_mg": "mg",
        "vitamin_a_ug_rae": "µg RAE", "vitamin_d_iu": "IU", "vitamin_e_mg": "mg", "vitamin_k_ug": "µg",
    }
    label_by_key = {
        "energy_kcal": "Energy", "protein_g": "Protein", "fibre_g": "Dietary fibre",
        "calcium_mg": "Calcium", "iron_mg": "Iron", "magnesium_mg": "Magnesium",
        "zinc_mg": "Zinc", "iodine_ug": "Iodine", "thiamine_mg": "Thiamine (B1)",
        "riboflavin_mg": "Riboflavin (B2)", "niacin_mg": "Niacin (B3)",
        "vitamin_b6_mg": "Vitamin B6", "folate_ug": "Folate", "vitamin_b12_ug": "Vitamin B12",
        "vitamin_c_mg": "Vitamin C", "vitamin_a_ug_rae": "Vitamin A (RAE)",
        "vitamin_d_iu": "Vitamin D", "vitamin_e_mg": "Vitamin E", "vitamin_k_ug": "Vitamin K",
    }
    reference_rows = []
    for key, value in reference.items():
        if not isinstance(value, (int, float)):
            continue
        if food_db is None:
            table_status = "Upload a table"
        elif key == "vitamin_d_iu" and (
            "vitamin_d2_ug" in food_db.columns
            or (
                "vitamin_d_ug" in food_db.columns and "source" in food_db.columns
                and food_db["source"].astype("string").str.contains(
                    "vitamin_d_ug represents D2 only", case=False, regex=False, na=False
                ).any()
            )
        ):
            table_status = "D2 only; not equivalent"
        elif key not in food_db.columns or not food_db[key].notna().any():
            table_status = "Not reported"
        elif food_db[key].notna().sum() < len(food_db):
            table_status = "Some food values missing"
        else:
            table_status = "Reported"
        target = f"{value:g} {unit_by_key.get(key, '')}".strip()
        if key == "energy_kcal":
            target += f" ({reference.get('energy_reference_type', 'RDA')})"
        reference_rows.append({
            "Nutrient": label_by_key.get(key, key.replace("_", " ").title()),
            "Daily reference": target,
            "Food-table status": table_status,
        })
    if reference_rows:
        st.markdown("**Daily reference values for your selected profile**")
        st.caption(f"Reference source/group: {reference.get('reference_group', 'ICMR-NIN 2020')}. Targets are shown whether or not the uploaded table reports that nutrient; an intake comparison requires complete food values for every diary entry.")
        # Static table rendering replaces the target values on every Streamlit rerun;
        # the editable/virtualized dataframe grid can retain stale rows after profile changes.
        st.table(pd.DataFrame(reference_rows))
    if age < 60:
        st.caption("No adult energy reference is included in the bundled table for ages 18–59, so the app does not invent one. Age changes the reference group at 60; within ages 18–59, this source uses one adult band. Sex changes sex-specific values, activity changes only the values stratified by activity. Height and weight change BMI only.")
    st.caption("Health conditions are shown in Overview only. They do not alter reference values, nutrient totals, assessments, or food ideas because no disease-specific model/rules are enabled.")
    if totals is None:
        st.info("These are the requirements for the selected profile. Add foods in Food diary to calculate actual intake and compare it with the available references.")
    else:
        st.markdown("**Complete daily nutrient totals**")
        complete_totals = [{
            "Nutrient": nutrient, "Total per diary": totals[nutrient],
            "Valid entries": f"{detail['valid_entries']}/{detail['entries']}",
        } for nutrient, detail in totals["_nutrient_coverage"].items() if detail["complete"]]
        st.dataframe(pd.DataFrame(complete_totals), use_container_width=True, hide_index=True)
        assessment = assess_intake(totals, reference)
        rows = [{k: row[k] for k in ["nutrient", "intake", "reference_value", "unit", "reference_coverage_%", "interpretation"]} for row in assessment]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        if "energy_kcal" in reference and totals.get("energy_kcal") is not None:
            st.metric("Energy intake", f"{totals['energy_kcal']:.0f} kcal", help="Compared with a population EAR/EER for older adults; individual needs vary.")
        unavailable = [{
            "Nutrient": nutrient,
            "Status": "Not assessed — composition data unavailable",
            "Missing foods": ", ".join(detail["missing_foods"]) or "—",
            "Entry coverage": f"{detail['valid_entries']}/{detail['entries']}",
        } for nutrient, detail in totals["_nutrient_coverage"].items() if not detail["complete"]]
        if unavailable:
            st.markdown("**Unavailable nutrient totals**")
            st.dataframe(pd.DataFrame(unavailable), use_container_width=True, hide_index=True)
        st.caption("Source limitations: IFCT 2017 does not report vitamin B12 in the extracted tables. Table 3 reports vitamin D2, not total vitamin D; Table 4 reports carotenoids, not measured vitamin A RAE. These are not substituted for one another. Values retain the uploaded column units and source attribution.")
        st.caption("A low value on one recall day is a potential intake gap only. It does not establish nutrient inadequacy or clinical deficiency.")

with tab_recommendations:
    st.subheader("Candidate foods for discussion")
    st.info("Food Ideas are optional candidate foods and portions that may help close calculable reference gaps from your logged day. They are not a breakfast menu or a complete day-by-day meal plan, and they are not added to your diary automatically. To see the effect, add any food you actually plan to eat as a diary row.")
    if conditions:
        st.warning("Food recommendations are paused because a health condition is recorded and this app has no validated condition-specific nutrition rules. Please consult a qualified healthcare professional.")
    elif reproductive_reference_unavailable:
        st.info("Food recommendations are paused because applicable pregnancy or lactation references are unavailable.")
    elif sex == "Reference not specified":
        st.info("Food recommendations are paused because the reference values needed to calculate nutrient gaps are unavailable for this profile.")
    elif totals is None:
        st.info("Add the foods you ate for one day in Food diary first. Candidate ideas are based on that logged intake; they do not create a meal schedule.")
    else:
        gaps = {row["nutrient_key"]: max(0.0, row["reference_value"] - row["intake_value"]) for row in assessment if row["intake_value"] is not None}
        allergies = [term.strip().lower() for term in allergies_text.split(",") if term.strip()]
        excluded_foods = [term.strip().lower() for term in excluded_foods_text.split(",") if term.strip()]
        recommendations = recommend_foods(food_db, gaps, diet_pattern=diet_pattern, allergy_terms=allergies,
                                           excluded_terms=excluded_foods, top_n=8)
        if recommendations.empty:
            if allergies and food_db is not None and ("allergens" not in food_db.columns or food_db["allergens"].isna().all()):
                st.warning("Allergen information is unavailable for these foods, so no allergy compatibility can be confirmed and recommendations are paused.")
            elif diet_pattern in {"Jain", "Eggetarian", "Other / customized"}:
                st.info("The food table does not contain verified classifications for this preference, so compatible candidates cannot be selected safely.")
            else:
                st.info("No foods with complete, compatible composition data matched the calculated gaps.")
        else:
            st.markdown("**Transparent rule-based optimizer candidates**")
            st.dataframe(recommendations, use_container_width=True, hide_index=True)
            adequacy = []
            for row in assessment:
                # An unavailable diary total has no numeric baseline to compare with candidates.
                if row["intake_value"] is None:
                    continue
                nutrient_key = row["nutrient_key"]
                contribution_column = f"{nutrient_key}_contribution"
                added = float(recommendations[contribution_column].fillna(0).sum()) if contribution_column in recommendations else 0.0
                candidate_total = float(totals.get(nutrient_key, 0.0)) + added
                target = float(row["reference_value"])
                adequacy.append({
                    "nutrient": row["nutrient"],
                    "current_intake": row["intake"],
                    "candidate_contribution": round(added, 2),
                    "candidate_total": round(candidate_total, 2),
                    "reference_value": target,
                    "remaining_gap": round(max(0.0, target - candidate_total), 2),
                })
            st.markdown("**Candidate mix adequacy check**")
            st.dataframe(pd.DataFrame(adequacy), use_container_width=True, hide_index=True)
            st.caption("Quantities are optimizer candidates based on the uploaded values. They are not a meal prescription; preparation, bioavailability and portion tolerability need review.")
        model, model_metadata = _cached_food_ranker(str(ROOT / "models" / "food_ranker_registry.json"))
        st.markdown("**Experimental ML-assisted ranking**")
        st.caption("Experimental ML-assisted recommendation — trained on synthetic nutrition scenarios. Scores estimate similarity to a synthetic nutrient-density teacher score; they are not probabilities of health improvement or medical suitability.")
        if model is None or model_metadata is None:
            st.info("No trained food ranker is registered. Open Research status to train it from the supplied workbook.")
        else:
            try:
                ml_ranked = rank_food_candidates(
                    model, model_metadata, food_db, profile, reference, gaps,
                    diet_pattern=diet_pattern, allergy_terms=allergies,
                    excluded_terms=excluded_foods, top_n=8,
                )
                if ml_ranked.empty:
                    st.info("No compatible candidates remain after dietary, exclusion, and allergy filters.")
                else:
                    display_columns = ["predicted_rank", "food_name", "predicted_suitability_score",
                                       "data_completeness_pct", "diet_classification", "allergen_information",
                                       "nutrition_context", "model_version"]
                    display = ml_ranked[[column for column in display_columns if column in ml_ranked.columns]].copy()
                    display = display.rename(columns={
                        "predicted_rank": "Rank", "food_name": "Food", "predicted_suitability_score": "Predicted score (0–100)",
                        "data_completeness_pct": "Composition completeness (%)", "diet_classification": "Workbook diet label (review)",
                        "allergen_information": "Allergen information", "nutrition_context": "Nutrition context (per 100 g)",
                        "model_version": "Model version",
                    })
                    st.dataframe(display, use_container_width=True, hide_index=True)
            except Exception as exc:
                st.warning(f"ML ranking is unavailable for this profile: {exc}. The rule-based workflow remains available.")
    st.caption("Diet labels come from the supplied workbook and have not been independently verified. Allergen data, prices, and maximum serving quantities are absent. Candidate search uses an operational 100 g bound when the workbook has no bound; this is not a recommended serving size.")

with tab_research:
    st.subheader("Research status and experimental food ranker")
    st.info("No clinical prediction is enabled. The food ranker below is a separate experimental model trained to imitate a synthetic nutrition-density teacher score; it is not a user-preference or health-outcome model.")
    try:
        ml_model, ml_metadata = _cached_food_ranker(str(ROOT / "models" / "food_ranker_registry.json"))
    except Exception as exc:
        ml_model, ml_metadata = None, None
        st.error(f"The active food ranker could not be loaded: {exc}")
    if ml_metadata:
        st.markdown(f"**Active model:** `{ml_metadata['model_version']}` · {ml_metadata['algorithm']}")
        metric_cols = st.columns(4)
        metric_cols[0].metric("Training rows", f"{ml_metadata['training_samples']:,}")
        metric_cols[1].metric("Synthetic profiles", f"{ml_metadata['unique_synthetic_profiles']:,}")
        metric_cols[2].metric("Food candidates", f"{ml_metadata['food_candidates']:,}")
        metric_cols[3].metric("Training date", ml_metadata['training_date_utc'][:10])
        test_model = ml_metadata["test_metrics"][ml_metadata["algorithm"]]
        st.write("Held-out test: " + "; ".join(
            f"{key} {test_model[key]:.4f}" for key in ("mae", "rmse", "r2", "ndcg_at_5", "ndcg_at_10", "mrr_of_top_teacher_candidate")
        ))
        with st.expander("Model target, features, and limitations"):
            st.write(ml_metadata["target_definition"])
            st.write(f"Selection: {ml_metadata['selection_criterion']}")
            st.write(f"Features: {', '.join(ml_metadata['feature_list'])}")
            st.dataframe(pd.DataFrame(ml_metadata["feature_importance"][:15]), use_container_width=True, hide_index=True)
            st.warning("The workbook rows are synthetic. This model estimates the workbook's nutrition-density heuristic, not a real user's preferences, adherence, health outcome, diagnosis, or clinical recommendation. Its perfect rule baseline reflects that the target is itself rule-derived.")
        plot_ref = ml_metadata.get("evaluation_plot")
        plot_path = ROOT / plot_ref if plot_ref else None
        if plot_path is not None and plot_path.is_file():
            st.image(str(plot_path), caption="Held-out test metrics: selected ML model and baselines")
    else:
        st.info("No food ranker artifact is available yet. Training uses the supplied synthetic workbook and does not create a clinical model.")
    can_train = WORKBOOK_PATH.is_file()
    if not can_train:
        st.info("Retraining is unavailable because the original workbook is not present in data/original.")
    if st.button("Retrain synthetic food ranker", disabled=not can_train,
                 help="Build a new version from the supplied workbook. Existing model versions remain available if training fails."):
        try:
            with st.spinner("Auditing the synthetic teacher score, splitting by profile, training, and evaluating candidate rankers…"):
                result = subprocess.run(
                    [sys.executable, "-m", "scripts.train_food_ranker"], cwd=ROOT,
                    capture_output=True, text=True, timeout=900,
                )
            if result.returncode == 0:
                _cached_food_ranker.clear()
                st.success("A new model version trained and passed its serialization check.")
                st.code(result.stdout)
                st.rerun()
            else:
                st.error("Retraining failed. The prior active model remains registered.")
                st.code(result.stderr or result.stdout)
        except Exception as exc:
            st.error(f"Retraining failed; the prior active model remains registered: {exc}")
    st.caption("Command-line retraining: `python -m scripts.train_food_ranker` from the project root. Synthetic supervision is kept separate from future consented user feedback.")
with st.expander("Privacy and safety"):
    st.write("This prototype has no account system or database and does not intentionally save your profile or diary. Avoid entering names, addresses, IDs, or identifiable medical details. Hosted Streamlit infrastructure may process session data while the app is open. Do not upload identifiable clinical records.")

report_data = {
    "profile": profile,
    "intake": intake.to_dict(orient="records"),
    "totals": totals or {},
    "nutrient_coverage": (totals or {}).get("_nutrient_coverage", {}),
    "assessment": assessment,
    "recommendations": recommendations.to_dict(orient="records"),
    "reference_group": reference.get("reference_group", "ICMR-NIN 2020"),
}
st.download_button(
    "Download printable assessment (HTML)",
    render_report_html(report_data),
    file_name="nutriguide_assessment.html",
    mime="text/html",
    disabled=totals is None,
)

st.caption("NutriGuide India · Source code and research limitations are documented in README.md and DATA_SOURCES.md")
