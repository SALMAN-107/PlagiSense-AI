"""HTML report generation for completed PlagiSense analyses."""

from __future__ import annotations

import html
from datetime import datetime, timezone
from io import BytesIO
from typing import Any, Mapping

from src.preprocessing import split_sentences

_SUSPICIOUS_CATEGORIES = {
    "exact match",
    "near-duplicate match",
    "potential paraphrase",
    "model-flagged similarity",
}

def _highlighted_essay_markup(
    essay_text: str,
    suspicious_sentences: set[str],
) -> list[str]:
    """Return ReportLab-safe sentence markup with highlights that survive line wrapping."""
    normalized_matches = {sentence.strip() for sentence in suspicious_sentences}
    markup: list[str] = []
    for sentence in split_sentences(essay_text):
        escaped = html.escape(sentence, quote=True)
        if sentence.strip() in normalized_matches:
            escaped = f'<font backColor="#fff2a8">{escaped}</font>'
        markup.append(escaped)
    return markup




def generate_html_report(
    essay_name: str,
    analysis: Mapping[str, Any],
    *,
    analysis_date: datetime | None = None,
    essay_text: str | None = None,
) -> str:
    """Create a self-contained HTML report with escaped uploaded and reference text."""
    summary = analysis["summary"]
    created = analysis_date or datetime.now(timezone.utc)
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    suspicious = [
        item
        for item in analysis["sentences"]
        if item.get("category") in _SUSPICIOUS_CATEGORIES
    ]

    def esc(value: Any) -> str:
        return html.escape(str(value), quote=True)

    sections = []
    for item in suspicious:
        measurements = item.get("similarity_measurements", {})
        measurement_rows = "".join(
            f"<tr><th>{esc(name.replace('_', ' ').title())}</th>"
            f"<td>{esc(f'{float(value):.3f}')}</td></tr>"
            for name, value in measurements.items()
        )
        sections.append(
            "<article class='finding'>"
            f"<h3>{esc(item['category'])}</h3>"
            f"<p><strong>Submitted sentence:</strong> {esc(item['submitted_sentence'])}</p>"
            f"<p><strong>Reference:</strong> {esc(item.get('reference_name') or 'Unknown')}</p>"
            f"<p><strong>Matching passage:</strong> {esc(item.get('matched_passage') or '')}</p>"
            f"<table>{measurement_rows}</table></article>"
        )
    findings_html = "".join(sections) or "<p>No suspicious matches were identified.</p>"
    highlighted_essay = ""
    if essay_text:
        suspicious_sentences = {
            str(item.get("submitted_sentence", "")).strip()
            for item in suspicious
            if item.get("submitted_sentence")
        }
        remaining = html.escape(essay_text, quote=True)
        if suspicious_sentences:
            for sentence in sorted(suspicious_sentences, key=len, reverse=True):
                escaped_sentence = html.escape(sentence, quote=True)
                remaining = remaining.replace(
                    escaped_sentence,
                    f"<mark>{escaped_sentence}</mark>",
                )
        highlighted_essay = f"<h2>Essay text with suspicious sentences highlighted</h2><div class='essay'>{remaining}</div>"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PlagiSense AI report - {esc(essay_name)}</title>
<style>
body{{font:16px/1.55 Arial,sans-serif;color:#17233c;max-width:980px;margin:40px auto;padding:0 24px}}
h1{{color:#125b64}} .notice{{background:#eef6f6;padding:14px;border-left:4px solid #168a89}}
.stats{{display:flex;gap:14px;flex-wrap:wrap}} .stat{{background:#f3f6fa;padding:14px;border-radius:8px}}
.finding{{border:1px solid #dfe5ec;border-radius:10px;padding:18px;margin:16px 0}}
.essay{{white-space:pre-wrap;line-height:1.8}}
table{{border-collapse:collapse}}td,th{{border:1px solid #dfe5ec;padding:7px 10px;text-align:left}}
</style>
</head>
<body>
<h1>PlagiSense AI</h1>
<p>Intelligent Essay Plagiarism Detection System</p>
<p><strong>Essay:</strong> {esc(essay_name)}<br>
<strong>Analysis date:</strong> {esc(created.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'))}</p>
<div class="notice">Similarity indicators are screening results, not definitive proof of plagiarism.
Review each match in context.</div>
<h2>Overall results</h2>
<div class="stats">
<div class="stat">Suspicious-text coverage indicator: {esc(summary['overall_similarity_indicator'])}%</div>
<div class="stat">Suspicious sentences: {esc(summary['suspicious_count'])}</div>
<div class="stat">Exact matches: {esc(summary['exact_match_count'])}</div>
<div class="stat">Near duplicates: {esc(summary['near_duplicate_count'])}</div>
<div class="stat">Potential paraphrases: {esc(summary['potential_paraphrase_count'])}</div>
<div class="stat">Model-flagged: {esc(summary['model_flagged_count'])}</div>
</div>
<p>{esc(summary['scoring_method'])}</p>
{highlighted_essay}
<h2>Suspicious sentences and source comparisons</h2>
{findings_html}
</body>
</html>"""


def generate_pdf_report(
    essay_name: str,
    analysis: Mapping[str, Any],
    *,
    analysis_date: datetime | None = None,
    essay_text: str | None = None,
) -> bytes:
    """Create a downloadable PDF report from the completed analysis."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_LEFT
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.platypus import (
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError as exc:
        raise RuntimeError(
            "PDF report generation requires the 'reportlab' package."
        ) from exc

    summary = analysis["summary"]
    created = analysis_date or datetime.now(timezone.utc)
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    suspicious = [
        item
        for item in analysis["sentences"]
        if item.get("category") in _SUSPICIOUS_CATEGORIES
    ]

    def safe(value: Any) -> str:
        return html.escape(str(value), quote=True)

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
        title=f"PlagiSense AI report - {essay_name}",
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportBody",
            parent=styles["BodyText"],
            alignment=TA_LEFT,
            spaceAfter=7,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportSubtitle",
            parent=styles["Normal"],
            fontSize=11,
            textColor=colors.HexColor("#4f6368"),
            spaceAfter=12,
        )
    )
    story = [
        Paragraph("PlagiSense AI", styles["Title"]),
        Paragraph("Intelligent Essay Plagiarism Detection System", styles["ReportSubtitle"]),
        Spacer(1, 12),
        Paragraph(
            "<b>Similarity indicators are screening results, not definitive proof "
            "of plagiarism. Review each match in context.</b>",
            styles["ReportBody"],
        ),
        Paragraph(
            f"<b>Essay:</b> {safe(essay_name)}<br/><b>Analysis date:</b> "
            f"{safe(created.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'))}",
            styles["ReportBody"],
        ),
        Paragraph("Overall results", styles["Heading2"]),
    ]
    metric_rows = [
        ["Metric", "Value"],
        ["Suspicious-text coverage indicator", f"{summary['overall_similarity_indicator']:.2f}%"],
        ["Suspicious sentences", str(summary["suspicious_count"])],
        ["Exact matches", str(summary["exact_match_count"])],
        ["Near duplicates", str(summary["near_duplicate_count"])],
        ["Potential paraphrases", str(summary["potential_paraphrase_count"])],
        ["Model-flagged", str(summary["model_flagged_count"])],
    ]
    metrics_table = Table(metric_rows, colWidths=[300, 140])
    metrics_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#125b64")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dfe5ec")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend(
        [
            metrics_table,
            Spacer(1, 10),
            Paragraph(safe(summary["scoring_method"]), styles["ReportBody"]),
        ]
    )

    if essay_text:
        story.append(
            Paragraph("Essay text with suspicious sentences highlighted", styles["Heading2"])
        )
        suspicious_text = {
            str(item.get("submitted_sentence", "")).strip()
            for item in suspicious
            if item.get("submitted_sentence")
        }
        for sentence_markup in _highlighted_essay_markup(essay_text, suspicious_text):
            story.append(Paragraph(sentence_markup, styles["ReportBody"]))

    story.append(Paragraph("Suspicious sentences and source comparisons", styles["Heading2"]))
    if not suspicious:
        story.append(
            Paragraph("No suspicious matches were identified.", styles["ReportBody"])
        )
    for item in suspicious:
        story.append(
            Paragraph(
                f"<b>{safe(item['category'])}</b> - "
                f"{safe(item.get('reference_name') or 'Unknown reference')}",
                styles["Heading3"],
            )
        )
        story.append(
            Paragraph(
                f"<b>Submitted sentence:</b> {safe(item['submitted_sentence'])}",
                styles["ReportBody"],
            )
        )
        story.append(
            Paragraph(
                f"<b>Matching passage:</b> "
                f"{safe(item.get('matched_passage') or 'No passage available.')}",
                styles["ReportBody"],
            )
        )
        measurements = item.get("similarity_measurements", {})
        if measurements:
            measurement_rows = [["Measurement", "Score"]]
            measurement_rows.extend(
                [
                    str(name).replace("_", " ").title(),
                    f"{float(value):.4f}",
                ]
                for name, value in measurements.items()
            )
            measurement_table = Table(measurement_rows, colWidths=[300, 140])
            measurement_table.setStyle(
                TableStyle(
                    [
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dfe5ec")),
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef6f6")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ]
                )
            )
            story.extend([measurement_table, Spacer(1, 8)])

    document.build(story)
    return buffer.getvalue()
