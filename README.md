# NutriGuide India — hosted demo

NutriGuide India is an educational nutrition tracking prototype. It is not a medical device and does not diagnose, treat, or prescribe for health conditions.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The hosted app uses the IFCT food-composition extract in `data/ifct_foods_528.csv`, ICMR-NIN reference summaries, and the registered experimental food ranker. The original workbook and participant-level research files are intentionally excluded from this deployment copy.

The experimental ranker was trained on synthetic person-food scenarios to imitate a rule-derived nutrient-density score. It does not model real user preference, adherence, clinical outcomes, or medical suitability. See `MODEL_CARD.md` and `DATA_SOURCES.md`.

This demo has no accounts or database. Profile and food diary inputs are kept only in the active app session; hosted infrastructure may process session data while the app is open. Do not enter identifying or sensitive medical details.
