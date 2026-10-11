"""Automatic scene brief composition and optional PDF export."""
from __future__ import annotations
from pathlib import Path
from typing import Any
from datetime import datetime, timezone

MANDATORY_LIMITATIONS = "Limitations: These are model-supported candidate assessments, not proof of vessel identity, intent, or illegal activity. Missing AIS may reflect reception coverage, reporting gaps, timing, geolocation uncertainty, vessel motion, association ambiguity, or SAR false alarms. Interpret posterior probabilities only under the documented priors and calibration conditions."


def build_scene_brief(*, scene: dict[str, Any], summary: dict[str, Any], candidates: list[dict[str, Any]], anomalies: list[dict[str, Any]] | None = None, previous_pass: dict[str, Any] | None = None, processing: dict[str, Any] | None = None, limitations: str = MANDATORY_LIMITATIONS) -> str:
    """Build a reproducible Markdown brief from supplied result records, never invented metrics."""
    required = ["scene_id", "acquired_at"]
    missing = [key for key in required if key not in scene]
    if missing: raise ValueError(f"scene missing required fields {missing}")
    if not limitations.strip() or "Limitations" not in limitations:
        raise ValueError("A mandatory limitations paragraph is required")
    sorted_candidates=sorted(candidates,key=lambda x:float(x.get("dark_posterior",0)),reverse=True)
    lines=["# PHANTOM scene intelligence brief", "", f"**Scene:** {scene['scene_id']}", f"**Acquisition time:** {scene['acquired_at']}", f"**Generated (UTC):** {datetime.now(timezone.utc).isoformat()}", "", "## Summary", ""]
    for key,value in summary.items(): lines.append(f"- **{key.replace('_',' ').title()}:** {value}")
    lines += ["", "## Ranked candidate detections", ""]
    if not sorted_candidates: lines.append("No candidate rows were supplied to this brief generator.")
    for rank, row in enumerate(sorted_candidates,1):
        lines.append(f"{rank}. **{row.get('detection_id','unknown-id')}** | posterior: {row.get('dark_posterior','not available')} | calibrated vessel probability: {row.get('score_calibrated','not available')} | AIS match: {row.get('ais_match','unknown')} | coordinates: ({row.get('lon','?')}, {row.get('lat','?')})")
        if row.get("evidence_note"): lines.append(f"   Evidence: {row['evidence_note']}")
    lines += ["", "## Comparison with previous pass", ""]
    if previous_pass is None: lines.append("No previous-pass comparison was supplied; no temporal conclusion is made.")
    else:
        for key,value in previous_pass.items(): lines.append(f"- **{key.replace('_',' ').title()}:** {value}")
    lines += ["", "## Anomalies and context", ""]
    if anomalies:
        for anomaly in anomalies: lines.append(f"- {anomaly}")
    else: lines.append("No anomaly records were supplied. Absence of a record is not evidence of normality.")
    lines += ["", "## Processing provenance", ""]
    for key,value in (processing or {}).items(): lines.append(f"- **{key.replace('_',' ').title()}:** {value}")
    lines += ["", "## Limitations", "", limitations, ""]
    return "\n".join(lines)


def export_pdf(markdown_text: str, output_path: str | Path, *, title: str = "PHANTOM intelligence brief") -> Path:
    """Export report text to PDF with ReportLab; preserves mandatory limitations text."""
    if "## Limitations" not in markdown_text or "Limitations:" not in markdown_text:
        raise ValueError("Brief must include the mandatory limitations section")
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from xml.sax.saxutils import escape
    except ImportError as exc:  # pragma: no cover
        raise ImportError("PDF export requires phantom-maritime-intelligence[report]") from exc
    output=Path(output_path); output.parent.mkdir(parents=True,exist_ok=True)
    doc=SimpleDocTemplate(str(output),pagesize=A4,title=title,rightMargin=45,leftMargin=45,topMargin=45,bottomMargin=45)
    styles=getSampleStyleSheet(); story=[]
    for line in markdown_text.splitlines():
        if not line.strip(): story.append(Spacer(1,6)); continue
        if line.startswith("# "): style=styles["Title"]; text=line[2:]
        elif line.startswith("## "): style=styles["Heading2"]; text=line[3:]
        else: style=styles["BodyText"]; text=line
        text=escape(text).replace("**","")
        story.append(Paragraph(text,style)); story.append(Spacer(1,4))
    doc.build(story)
    return output
