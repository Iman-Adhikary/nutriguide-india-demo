# NutriGuide India data sources

This deployment includes an IFCT 2017 food-composition extract from the supplied workbook's `IFCT_Foods_528` sheet. It contains 528 food records and per-100 g nutrient values. Source and data notes are retained per food row where provided.

Adult nutrient reference summaries are bundled in `data/icmr_nin_adult_rda_2020.csv` and `data/icmr_nin_elderly_rda_2020.csv`. These are screening references, not disease-specific prescriptions. Reference provenance is recorded in each file and further discussed in `src/nutrition.py`.

The app intentionally does not include the original workbook, its synthetic person-level scenarios, or NHANES participant-level research files.
