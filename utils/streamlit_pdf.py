"""
DiagnoWise Health Report PDF Generator.

Constructs a printable clinical decision-support PDF summary using FPDF2
with dynamic vertical layout so variable symptom lists and descriptions
never overlap or clip.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fpdf import FPDF
from fpdf.enums import XPos, YPos


def clean_pdf_text(text: str) -> str:
    """Replace non-latin1 characters with safe ASCII equivalents for FPDF core fonts."""
    if not text:
        return ""
    replacements = {
        "\u2022": "-",
        "\u201c": '"',
        "\u201d": '"',
        "\u2019": "'",
        "\u2018": "'",
        "\u2013": "-",
        "\u2014": "--",
        "\u00ae": "(R)",
        "\u2122": "TM",
        "\u00a9": "(C)",
    }
    for orig, repl in replacements.items():
        text = text.replace(orig, repl)
    return text.encode("latin-1", errors="ignore").decode("latin-1")


class HealthReportPDF(FPDF):
    def __init__(self, patient_info: str = ""):
        super().__init__(orientation="P", unit="mm", format="letter")
        self.patient_info = patient_info
        self.set_margins(15, 14, 15)
        self.set_auto_page_break(auto=True, margin=18)

    def header(self):
        self.set_fill_color(13, 148, 136)
        self.rect(0, 0, 215.9, 4, "F")

    def footer(self):
        self.set_y(-14)
        self.set_font("helvetica", "I", 7.5)
        self.set_text_color(100, 116, 139)
        if self.patient_info:
            self.cell(
                0,
                4,
                f"Patient Record: {self.patient_info} | DiagnoWise ML Clinical Decision-Support",
                border=0,
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
                align="C",
            )
        self.cell(
            0,
            4,
            "EDUCATIONAL ML DECISION-SUPPORT SUMMARY ONLY. NOT A MEDICAL DIAGNOSIS. CONSULT A LICENSED PHYSICIAN.",
            border=0,
            new_x=XPos.RIGHT,
            new_y=YPos.TOP,
            align="C",
        )


def generate_health_report_pdf(result: dict[str, Any]) -> bytes:
    """Build a clean, dynamic-layout PDF report from a DiseasePredictor result dict."""
    p_name = clean_pdf_text(str(result.get("patient_name") or "Anonymous Patient").strip())
    if not p_name:
        p_name = "Anonymous Patient"
    p_age = str(result.get("patient_age", 28))
    p_sex = clean_pdf_text(str(result.get("patient_gender") or "Not specified").strip())
    rec_doctor = clean_pdf_text(result.get("recommended_doctor", "General Physician"))

    patient_summary = f"{p_name} ({p_age}y, {p_sex})"
    pdf = HealthReportPDF(patient_info=patient_summary)
    pdf.add_page()

    # Header brand + metadata
    pdf.set_y(10)
    pdf.set_font("helvetica", "B", 20)
    pdf.set_text_color(15, 23, 42)
    pdf.write(10, "Diagno")
    pdf.set_text_color(13, 148, 136)
    pdf.write(10, "Wise")
    pdf.set_text_color(100, 116, 139)
    pdf.set_font("helvetica", "B", 11)
    pdf.write(10, "  Clinical Risk Assessment")

    pdf.set_font("helvetica", "", 8.5)
    pdf.set_text_color(71, 85, 105)
    date_str = datetime.now().strftime("%B %d, %Y %I:%M %p")
    model_name = clean_pdf_text(
        str(result.get("model_display_name") or result.get("model_used", "soft_voting_ensemble"))
    )
    pdf.set_xy(110, 7)
    pdf.multi_cell(
        90.9,
        4,
        f"Generated: {date_str}\nPatient: {p_name} ({p_age}y, {p_sex})\nModel: {model_name}",
        border=0,
        align="R",
    )

    pdf.set_draw_color(13, 148, 136)
    pdf.set_line_width(0.5)
    pdf.line(15, 24, 200.9, 24)

    # 1. Patient Profile Box
    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(203, 213, 225)
    pdf.rect(15, 27, 185.9, 20, "DF")
    pdf.set_fill_color(13, 148, 136)
    pdf.rect(15, 27, 3.5, 20, "F")

    pdf.set_xy(22, 29)
    pdf.set_font("helvetica", "B", 7.5)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(62, 3.5, "PATIENT NAME", new_x=XPos.RIGHT, new_y=YPos.TOP)
    pdf.cell(30, 3.5, "AGE", new_x=XPos.RIGHT, new_y=YPos.TOP)
    pdf.cell(42, 3.5, "BIOLOGICAL SEX", new_x=XPos.RIGHT, new_y=YPos.TOP)
    pdf.cell(44, 3.5, "CONFIDENCE TIER", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_xy(22, 34)
    pdf.set_font("helvetica", "B", 10.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(62, 5, p_name[:32], new_x=XPos.RIGHT, new_y=YPos.TOP)
    pdf.cell(30, 5, f"{p_age} Years", new_x=XPos.RIGHT, new_y=YPos.TOP)
    pdf.cell(42, 5, p_sex[:20], new_x=XPos.RIGHT, new_y=YPos.TOP)
    pdf.set_text_color(13, 148, 136)
    conf_tier = clean_pdf_text(str(result.get("confidence_tier", "Moderate")))
    pdf.cell(
        44,
        5,
        f"{conf_tier} ({result.get('confidence_percentage', 0.0)}%)",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    # 2. Primary Prediction Card (dynamic height)
    y_start = 51
    pdf.set_xy(20, y_start + 3)
    pdf.set_font("helvetica", "B", 8)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(0, 4, "PRIMARY PREDICTED CONDITION", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_x(20)
    pdf.set_font("helvetica", "B", 17)
    pdf.set_text_color(15, 23, 42)
    primary_pred = clean_pdf_text(str(result.get("primary_prediction", "")).strip())
    pdf.cell(0, 8, primary_pred, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    conf_pct = result.get("confidence_percentage", 0.0)
    severity = clean_pdf_text(str(result.get("severity", "Moderate")))
    sev_lower = severity.lower()
    if "high" in sev_lower or "critical" in sev_lower:
        badge_bg, badge_text = (254, 226, 226), (153, 27, 27)
    elif "low" in sev_lower:
        badge_bg, badge_text = (209, 250, 229), (6, 95, 70)
    else:
        badge_bg, badge_text = (254, 243, 199), (146, 64, 14)

    pdf.set_x(20)
    pdf.set_fill_color(13, 148, 136)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("helvetica", "B", 8.5)
    pdf.cell(
        48,
        5.5,
        f"  {conf_pct}% Probability Score  ",
        align="C",
        fill=True,
        new_x=XPos.RIGHT,
        new_y=YPos.TOP,
    )

    pdf.set_x(71)
    pdf.set_fill_color(*badge_bg)
    pdf.set_text_color(*badge_text)
    pdf.cell(
        44,
        5.5,
        f"  Severity: {severity}  ",
        align="C",
        fill=True,
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    pdf.set_xy(20, pdf.get_y() + 3)
    pdf.set_font("helvetica", "", 9)
    pdf.set_text_color(71, 85, 105)
    desc_cleaned = clean_pdf_text(str(result.get("description", "")))
    pdf.multi_cell(175, 4.3, desc_cleaned, align="L")

    y_after_desc = pdf.get_y() + 3
    pdf.set_draw_color(226, 232, 240)
    pdf.rect(15, y_start, 185.9, y_after_desc - y_start, "D")

    # 3. Evaluated Symptoms Card (dynamic height)
    y_sym = y_after_desc + 4
    pdf.set_xy(20, y_sym + 3)
    pdf.set_font("helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(
        0,
        4.5,
        f"Evaluated Symptoms ({result.get('matched_symptoms_count', 0)})",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    pdf.set_x(20)
    pdf.set_font("helvetica", "", 8.5)
    pdf.set_text_color(71, 85, 105)
    labels = result.get("matched_symptoms_labels") or [
        s.replace("_", " ").title() for s in result.get("matched_symptoms", [])
    ]
    symptoms_text = clean_pdf_text(", ".join(labels)) if labels else "No symptoms evaluated."
    pdf.multi_cell(175, 4.2, symptoms_text, align="L")

    y_after_sym = pdf.get_y() + 3
    pdf.set_draw_color(226, 232, 240)
    pdf.rect(15, y_sym, 185.9, y_after_sym - y_sym, "D")

    # 4. Top 3 Differential Diagnoses + Specialist Recommendation
    y_grid = y_after_sym + 5
    if y_grid > 215:
        pdf.add_page()
        y_grid = 18

    grid_height = 46
    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(226, 232, 240)
    pdf.rect(15, y_grid, 90, grid_height, "DF")
    pdf.rect(110.9, y_grid, 90, grid_height, "DF")

    pdf.set_xy(20, y_grid + 3)
    pdf.set_font("helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(80, 4.5, "Top 3 Differential Predictions", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    for idx, item in enumerate(result.get("top_3_predictions", [])[:3]):
        pdf.set_x(20)
        pdf.set_font("helvetica", "B", 8.5)
        pdf.set_text_color(15, 23, 42)
        d_name = clean_pdf_text(str(item["disease"]))[:28]
        pdf.cell(58, 4, f"#{idx + 1} {d_name}", new_x=XPos.RIGHT, new_y=YPos.TOP)
        pdf.set_text_color(13, 148, 136)
        pdf.cell(22, 4, f"{item['probability']}%", align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        pdf.set_x(20)
        pdf.set_font("helvetica", "", 7.5)
        pdf.set_text_color(100, 116, 139)
        doc_clean = clean_pdf_text(str(item["doctor"]))
        pdf.cell(80, 3.5, f"Specialist: {doc_clean}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(1)

    pdf.set_xy(115.9, y_grid + 3)
    pdf.set_font("helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(80, 4.5, "Recommended Specialist", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_xy(115.9, y_grid + 10)
    pdf.set_font("helvetica", "B", 11.5)
    pdf.set_text_color(13, 148, 136)
    pdf.multi_cell(80, 5, rec_doctor, align="L")

    pdf.set_xy(115.9, y_grid + 21)
    pdf.set_font("helvetica", "", 8.5)
    pdf.set_text_color(71, 85, 105)
    specialist_note = (
        f"Consult a qualified {rec_doctor} for clinical examination, laboratory testing, "
        "and confirmed diagnosis."
    )
    pdf.multi_cell(80, 4, clean_pdf_text(specialist_note), align="L")

    # 5. Actionable Precautions
    y_prec = y_grid + grid_height + 6
    if y_prec > 230:
        pdf.add_page()
        y_prec = 18

    pdf.set_y(y_prec)
    pdf.set_font("helvetica", "B", 10.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, "General Precautions & Next Steps", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_draw_color(13, 148, 136)
    pdf.set_line_width(0.3)
    pdf.line(15, y_prec + 6, 200.9, y_prec + 6)
    pdf.set_y(y_prec + 8)

    for idx, step in enumerate(result.get("precautions", [])):
        curr_y = pdf.get_y()
        pdf.set_fill_color(13, 148, 136)
        pdf.rect(15, curr_y + 0.6, 2.2, 5.5, "F")
        pdf.set_x(20)
        pdf.set_font("helvetica", "B", 9)
        pdf.set_text_color(13, 148, 136)
        pdf.cell(14, 4.5, f"Step {idx + 1}:", new_x=XPos.RIGHT, new_y=YPos.TOP)
        pdf.set_font("helvetica", "", 9)
        pdf.set_text_color(71, 85, 105)
        pdf.multi_cell(165, 4.5, clean_pdf_text(str(step)), align="L")
        pdf.ln(1)

    # 6. Disclaimer box
    pdf.ln(3)
    pdf.set_font("helvetica", "I", 8)
    pdf.set_text_color(100, 116, 139)
    disclaimer = clean_pdf_text(
        str(
            result.get(
                "disclaimer",
                "Educational ML decision-support summary only. Not a medical diagnosis.",
            )
        )
    )
    pdf.multi_cell(0, 3.8, f"Disclaimer: {disclaimer}", align="L")

    return bytes(pdf.output())
