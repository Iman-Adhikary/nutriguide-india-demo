from __future__ import annotations

from html import escape


def render_report_html(report: dict) -> str:
    """Render a self-contained printable report from already calculated data."""
    profile = report.get("profile", {})
    totals = report.get("totals", {})
    assessment = report.get("assessment", [])
    intake = report.get("intake", [])
    recommendations = report.get("recommendations", [])
    nutrient_coverage = report.get("nutrient_coverage", {})

    def table(headers: list[str], rows: list[list[object]]) -> str:
        head = "".join(f"<th>{escape(str(value))}</th>" for value in headers)
        body = "".join(
            "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
            for row in rows
        )
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    profile_rows = [[key.replace("_", " ").title(), value] for key, value in profile.items()]
    intake_rows = [[row.get("meal", ""), row.get("food_name", ""), row.get("food_state", ""), row.get("quantity_g", "")] for row in intake]
    assessment_rows = [[row.get("nutrient", ""), row.get("intake", ""), f"{row.get('reference_value', '')} {row.get('unit', '')}", row.get("reference_coverage_%", ""), row.get("interpretation", "")] for row in assessment]
    recommendation_rows = [[row.get("food_name", ""), row.get("suggested_candidate_quantity_g", ""), row.get("source", "")] for row in recommendations]
    total_rows = [[key, value if value is not None else "Not available for complete diary calculation"] for key, value in totals.items() if not key.startswith("_")]
    coverage_rows = [[
        key, detail.get("entries", 0), detail.get("valid_entries", 0), detail.get("missing_entries", 0),
        ", ".join(detail.get("missing_foods", [])) or "—",
        "; ".join(f"{reason}: {', '.join(names)}" for reason, names in detail.get("missing_reasons", {}).items()) or "—",
    ] for key, detail in nutrient_coverage.items()]

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NutriGuide India assessment</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;color:#17231c;max-width:1000px;margin:2rem auto;padding:0 1rem}}
h1,h2{{color:#176b4b}} table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem}} th,td{{border:1px solid #d7e2dc;padding:.5rem;text-align:left}} th{{background:#edf6f0}} .note{{background:#fff7e5;padding:1rem;border-left:4px solid #d39c2f}} @media print{{body{{margin:0;max-width:none}}}}
</style></head><body>
<h1>NutriGuide India</h1><p>Personal nutrition assessment · {escape(str(report.get('reference_group', 'ICMR-NIN 2020')))}</p>
<p class="note"><strong>For education only.</strong> Intake comparisons from a single day do not diagnose deficiency or disease. Recommendations are candidate foods for discussion, not a prescribed diet.</p>
<h2>Profile</h2>{table(['Field','Value'], profile_rows)}
<h2>Food diary</h2>{table(['Meal','Food','State','Amount (g)'], intake_rows)}
<h2>Daily nutrient totals</h2>{table(['Nutrient','Total'], total_rows)}
<h2>Nutrient composition coverage</h2>{table(['Nutrient','Diary entries','Valid values','Missing values','Foods with missing values','Missing-value status'], coverage_rows)}
<h2>Reference comparison</h2>{table(['Nutrient','Intake','Reference','Coverage (%)','Interpretation'], assessment_rows)}
<h2>Candidate food ideas</h2>{table(['Food','Candidate amount (g)','Source'], recommendation_rows)}
<p>Generated locally in the current app session. No clinical prediction is included.</p>
</body></html>"""
