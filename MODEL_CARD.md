# Model card — experimental food ranker

## Purpose

This model ranks food candidates by how closely their features match a synthetic nutrition-density teacher score. It supports research exploration only and does not predict health improvement, user preference, adherence, diagnosis, or medical suitability.

## Training data and method

The model was trained on synthetic person-food scenarios from the supplied NutriGuide workbook. The target is the unweighted mean of available capped per-100 g contributions for protein, fibre, calcium, iron, and vitamin C, requiring at least three supported nutrients. A two-stage group split by synthetic `Person_ID` separated 70,000 training rows, 15,000 validation rows, and 15,000 held-out test rows. No profile identifiers or target-derived score columns are model features.

The selected algorithm is HistGradientBoostingRegressor. The artifact and detailed metadata are in `models/`; no synthetic person-level records are included in this repository.

## Held-out test metrics

| Metric | Value |
|---|---:|
| MAE | 0.0878 |
| RMSE | 0.1310 |
| R² | 0.9997 |
| NDCG@5 | 1.0000 |
| NDCG@10 | 1.0000 |
| MRR of top teacher candidate | 0.9520 |

The target is itself rule-derived, so these metrics measure imitation of that synthetic heuristic. They do not establish clinical validity or superiority to the transparent rule.

## Limitations

Food composition coverage is incomplete. Food diet labels and allergens may be uncertain. The model was not trained on real user feedback, observed intake, health outcomes, or Indian clinical cohorts. Hard compatibility filters are applied before ranking, but the app remains an educational prototype. Do not use it for diagnosis or treatment.
