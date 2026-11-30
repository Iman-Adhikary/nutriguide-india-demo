"""Profile field applicability and active-state filtering."""
from __future__ import annotations


def sanitize_reproductive_state(sex_reference: str, values: dict | None) -> dict:
    """Keep only applicable female life-stage fields in the active profile."""
    if sex_reference != "Female" or not values:
        return {}
    result = {}
    pregnancy = values.get("pregnancy_status")
    lactation = values.get("lactation_status")
    if pregnancy in {"Not pregnant", "Pregnant", "Prefer not to say / unknown"}:
        result["pregnancy_status"] = pregnancy
        if pregnancy == "Pregnant" and values.get("trimester") in {"First trimester", "Second trimester", "Third trimester"}:
            result["trimester"] = values["trimester"]
    if lactation in {"Not lactating", "Lactating", "Prefer not to say"}:
        result["lactation_status"] = lactation
        if lactation == "Lactating" and values.get("lactation_stage") in {"0–6 months", "7–12 months"}:
            result["lactation_stage"] = values["lactation_stage"]
    for field, allowed in {
        "menstrual_status": {"Prefer not to say", "Regular", "Irregular", "Not currently menstruating"},
        "menopause_status": {"Prefer not to say", "Pre-menopause", "Perimenopause", "Post-menopause"},
    }.items():
        if values.get(field) in allowed:
            result[field] = values[field]
    return result
