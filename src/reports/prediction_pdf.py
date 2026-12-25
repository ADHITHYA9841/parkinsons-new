from __future__ import annotations

from io import BytesIO
from typing import Any
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.graphics.shapes import Drawing, String
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.platypus import Image as PDFImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def prediction_report_pdf(
    uploads: list[tuple[str, bytes]],
    quality: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    test_metrics: dict[str, dict[str, Any]],
    best_model: str | None,
    study_details: dict[str, Any] | None = None,
    ensemble_result: dict[str, Any] | None = None,
    prediction_errors: dict[str, str] | None = None,
) -> bytes:
    """Build a downloadable research-only PDF summary for one upload session."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=17*mm, leftMargin=17*mm, topMargin=15*mm, bottomMargin=15*mm)
    styles = getSampleStyleSheet()
    story: list[Any] = [Paragraph("Parkinson's MRI Research Prediction Report", styles["Title"]), Spacer(1, 4*mm)]
    story.append(Paragraph("Research prototype only. This output is not a clinically validated diagnosis and must not be used for medical decisions.", styles["BodyText"]))
    story.append(Spacer(1, 4*mm))
    details = study_details or {}
    story.append(Paragraph("Study and scan details", styles["Heading2"]))
    details_rows = [["Study ID", str(details.get("study_id") or "Not provided")],
                    ["Scan date", str(details.get("scan_date") or "Not provided")],
                    ["MRI sequence", str(details.get("sequence") or "Not specified")],
                    ["Slice orientation", str(details.get("orientation") or "Unknown")]]
    details_table = Table(details_rows, colWidths=[42*mm, 130*mm])
    details_table.setStyle(TableStyle([("BACKGROUND", (0,0), (0,-1), colors.HexColor("#EAF0F5")), ("GRID", (0,0), (-1,-1), .4, colors.HexColor("#CBD5E1")), ("PADDING", (0,0), (-1,-1), 6)]))
    story.extend([details_table, Spacer(1, 3*mm)])
    story.append(Paragraph("Study explanation and work completed", styles["Heading2"]))
    story.append(Paragraph(
        "This research workflow evaluates 2D MRI image classification for Normal and Parkinson's labels. Uploaded images are checked for readability and basic quality, standardized for inference, passed through the available trained classifiers, and optionally displayed with Grad-CAM or transformer attention maps. The maps describe model sensitivity for this input; they do not establish disease biomarkers or causal evidence.",
        styles["BodyText"]))
    story.append(Paragraph(
        "Documented project work includes dataset distribution and image validation, near-duplicate grouping for development cross-validation, training and comparison of the Custom CNN, CNN–Transformer, ResNet18, and EfficientNet-B0 where checkpoints are available, and per-upload prediction and explainability. The source image collection has no verified participant identifiers, so image-grouped results do not establish participant-level generalization. Accuracy targets are not treated as achieved unless supported by recorded evaluation results.",
        styles["BodyText"]))
    story.append(Spacer(1, 3*mm))
    story.append(Paragraph("Image validation and quality", styles["Heading2"]))
    for (name, image_bytes), assessment in zip(uploads, quality):
        story.append(Paragraph(f"{escape(name)}: readable; {escape(str(assessment.get('status')))} quality (score {assessment.get('score')}/100), dimensions {assessment.get('width', 'N/A')} × {assessment.get('height', 'N/A')}", styles["BodyText"]))
        if assessment.get("warnings"):
            story.append(Paragraph("Notes: " + escape("; ".join(assessment["warnings"])), styles["BodyText"]))
    story.append(Spacer(1, 3*mm))
    story.append(Paragraph("Prediction results", styles["Heading2"]))
    story.append(Paragraph("Each model received the uploaded slices using its saved preprocessing configuration. The ensemble combines the available model scores using weights derived from validation cross-entropy.", styles["BodyText"]))
    display_names = {"custom_cnn": "Custom CNN", "hybrid_cnn_transformer": "CNN–Transformer",
                     "resnet18": "ResNet18", "efficientnet_b0": "EfficientNet-B0"}
    errors = prediction_errors or {}
    rows = [["Model", "Status", "Prediction", "Confidence", "Normal", "Parkinson", "Slices"]]
    for model in dict.fromkeys([*predictions, *errors]):
        result = predictions.get(model)
        if result:
            probabilities = result.get("class_probabilities", {}) if result else {}
            normal = result.get("normal_probability", probabilities.get("Normal")) if result else None
            parkinson = result.get("parkinson_probability", probabilities.get("Parkinson", probabilities.get("Parkinson's"))) if result else None
            slices = f"{result.get('slice_count', 'N/A')}/5"
            rows.append([display_names.get(model, model), "Available", str(result.get("prediction", "Unavailable")),
                         f"{_percent(result.get('confidence'))} · {result.get('confidence_level', 'N/A')}",
                         _percent(normal), _percent(parkinson), slices])
        else:
            rows.append([display_names.get(model, model), "Unavailable", "N/A", "N/A", "N/A", "N/A", "N/A"])
            if errors.get(model):
                story.append(Paragraph(f"{escape(display_names.get(model, model))} status: {escape(str(errors[model]))}", styles["BodyText"]))
    table = Table(rows, repeatRows=1, colWidths=[31*mm, 20*mm, 26*mm, 29*mm, 20*mm, 22*mm, 15*mm])
    table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#17324D")), ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("GRID", (0,0), (-1,-1), .4, colors.HexColor("#CBD5E1")), ("FONTSIZE", (0,0), (-1,-1), 7), ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F3F6F9")]), ("PADDING", (0,0), (-1,-1), 5)]))
    story.extend([table, Spacer(1, 3*mm)])
    if ensemble_result:
        story.append(Paragraph("Ensemble decision and disagreement", styles["Heading2"]))
        vote_counts = ensemble_result.get("vote_counts", {})
        vote_text = " · ".join(f"{display_names.get(label, label)}: {int(count)}" for label, count in vote_counts.items()) or "Not available"
        ensemble_rows = [
            ["Final research output", str(ensemble_result.get("decision", "Inconclusive"))],
            ["Vote counts", vote_text],
            ["Agreement", _percent(ensemble_result.get("model_agreement"))],
            ["Normal score", _percent(ensemble_result.get("normal_probability"))],
            ["Parkinson score", _percent(ensemble_result.get("parkinson_probability"))],
        ]
        for model, weight in ensemble_result.get("weights", {}).items():
            ensemble_rows.append([f"Weight · {display_names.get(model, model)}", _percent(weight)])
        ensemble_table = Table(ensemble_rows, colWidths=[55*mm, 118*mm])
        ensemble_table.setStyle(TableStyle([("BACKGROUND", (0,0), (0,-1), colors.HexColor("#EAF0F5")), ("GRID", (0,0), (-1,-1), .4, colors.HexColor("#CBD5E1")), ("PADDING", (0,0), (-1,-1), 5), ("FONTSIZE", (0,0), (-1,-1), 8)]))
        story.extend([ensemble_table, Paragraph(escape(str(ensemble_result.get("reason", ""))), styles["BodyText"]),
                      Paragraph(escape(str(ensemble_result.get("probability_notice", ""))), styles["BodyText"]), Spacer(1, 2*mm)])
    story.append(_prediction_chart(predictions))
    story.append(Paragraph("Model scores are raw softmax outputs and are not independently calibrated clinical risk estimates.", styles["BodyText"]))
    story.append(Spacer(1, 4*mm))
    story.append(Paragraph("Uploaded MRI slices", styles["Heading2"]))
    for (name, image_bytes), assessment in zip(uploads, quality):
        story.append(Paragraph(escape(name), styles["BodyText"]))
        img = PDFImage(BytesIO(image_bytes), width=65*mm, height=55*mm, kind="proportional")
        story.append(img)
        if assessment.get("preprocessed_preview"):
            story.append(Paragraph("Preprocessed preview", styles["BodyText"]))
            story.append(PDFImage(BytesIO(assessment["preprocessed_preview"]), width=65*mm, height=55*mm, kind="proportional"))
        story.append(Spacer(1, 3*mm))
    story.append(Paragraph("Explainability maps", styles["Heading2"]))
    for model, result in predictions.items():
        for key, label in (("gradcam", "Grad-CAM"), ("attention", "Transformer attention")):
            xai = result.get(key)
            image = xai.get("overlay_image") if xai else None
            if image is not None:
                story.append(Paragraph(f"{escape(model)} ({label})", styles["BodyText"]))
                bio = BytesIO(); image.save(bio, format="PNG"); bio.seek(0)
                story.append(PDFImage(bio, width=70*mm, height=60*mm, kind="proportional"))
                if xai.get("notice"):
                    story.append(Paragraph(escape(str(xai["notice"])), styles["BodyText"]))
    doc.build(story)
    return buffer.getvalue()


def _percent(value: Any) -> str:
    try:
        return f"{float(value):.1%}"
    except (TypeError, ValueError):
        return "N/A"


def _prediction_chart(predictions: dict[str, dict[str, Any]]) -> Drawing:
    drawing = Drawing(470, 190)
    drawing.add(String(0, 176, "Per-model class probabilities for this upload", fontSize=10, fillColor=colors.HexColor("#17324D")))
    chart = VerticalBarChart()
    chart.x, chart.y, chart.width, chart.height = 42, 28, 400, 130
    chart.groupSpacing = 8
    chart.barSpacing = 2
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = 100
    chart.valueAxis.valueStep = 20
    chart.valueAxis.labelTextFormat = "%.0f%%"
    chart.categoryAxis.labels.fontSize = 7
    chart.categoryAxis.labels.angle = 25
    chart.categoryAxis.categoryNames = list(predictions)
    normal_values, parkinson_values = [], []
    for result in predictions.values():
        probabilities = result.get("class_probabilities", {}) or {}
        normal_values.append(float(result.get("normal_probability", probabilities.get("Normal", 0)) or 0) * 100)
        parkinson_values.append(float(result.get("parkinson_probability", probabilities.get("Parkinson", probabilities.get("Parkinson's", 0))) or 0) * 100)
    chart.data = [normal_values, parkinson_values]
    chart.bars[0].fillColor = colors.HexColor("#577A9E")
    chart.bars[1].fillColor = colors.HexColor("#C65B66")
    chart.categoryAxis.labels.boxAnchor = "ne"
    chart.categoryAxis.labels.dy = -2
    chart.categoryAxis.labels.dx = -2
    drawing.add(chart)
    drawing.add(String(125, 4, "Normal", fontSize=8, fillColor=colors.HexColor("#577A9E")))
    drawing.add(String(250, 4, "Parkinson's", fontSize=8, fillColor=colors.HexColor("#C65B66")))
    return drawing
