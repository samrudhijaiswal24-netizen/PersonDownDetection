#!/usr/bin/env python3
"""
Builds the Project_Summary.pdf (and .md) using reportlab.
Phase 6 Final Project Documentation & Mentor Submission.
Reconciled for:
1. Recovery logic: 5 consecutive verified upright frames (0.167s hysteresis at 30 FPS).
2. Chute09 calibration: Explicitly explains calibrated status (cam1_chute09 in configs/zones_config.yaml)
   and True Positive fall detection at frame 717 (1.57s delay); confirms only Chute02 & Chute16 missed.
3. Processing speed: Benchmark average (24.7 FPS mean, 25.3 FPS throughput across 6 MCFD videos)
   kept strictly separate from Phase 5.3 demonstration speeds (23.5–30.8 FPS).
"""

from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfgen import canvas

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "docs" / "final_submission"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MD_PATH = OUTPUT_DIR / "Project_Summary.md"
PDF_PATH = OUTPUT_DIR / "Project_Summary.pdf"

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))

        # Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(54, 750, "Person Down Detection System — Executive Project Summary")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(54, 742, 612 - 54, 742)

        # Footer (all pages)
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(54, 45, 612 - 54, 45)
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(612 - 54, 32, page_str)
        self.drawString(54, 32, "CONFIDENTIAL & PROPRIETARY — PHASE 6 MENTOR SUBMISSION")
        self.restoreState()

def build_markdown_summary():
    md = """# Person Down Detection System
## Executive Project Summary
### Industry Mentor & Academic Evaluation Brief

**Project:** Person Down Detection System  
**Version:** 6.1 (Reconciled Release)  
**Authors:** Advanced Computer Vision & Healthcare Monitoring Systems  
**Evaluation Scope:** Multiple Cameras Fall Dataset (6 Videos) & Hospital Ward Benchmark  
**Core Metrics:** Event Precision: 100.0% | Event Recall: 60.0% | Event F1: 75.0% | Mean Delay: 1.03s | 233 Passing Tests  
**Processing Speed:** 24.7 FPS Benchmark Mean (25.3 FPS Throughput) | 23.5–30.8 FPS Live Demonstration  

---

## 1. Executive Summary
The Person Down Detection System is an automated, non-invasive computer vision monitoring platform designed to detect accidental falls and prolonged floor-lying incidents in indoor healthcare, assisted living, and hospital ward environments.

By synthesizing pretrained **YOLO11-Pose** deep feature extraction with an IoU-based **Multi-Person Tracker**, a **Geometric Posture Classifier** (featuring perspective-foreshortened horizontal body reasoning and crouch safeguards), a **Spatial Zone Disambiguation Manager** (`BED_SOFA_ZONE` vs. `FLOOR_ZONE`), and a **Temporal Hysteresis State Machine** (45 frames / 1.5s persistence, 65% evidence, 0.5s grace, and 5-consecutive-frame confirmed upright recovery reset), the platform resolves the critical healthcare challenge of false alarm fatigue.

---

## 2. Key Verified Results (Phase 5.2.1 Benchmark)
Evaluated across all six accessible MCFD videos (9,659 total frames) and negative control ward clips:

| Evaluation Metric | Reconciled Benchmark Value | Clinical / Operational Relevance |
| :--- | :---: | :--- |
| **Total Ground-Truth Falls** | 5 events | Complete accessible MCFD scope across 6 videos. |
| **Detected Falls (True Positives)**| 3 events | chute14_cam1 (0.90s), chute14_cam2 (0.63s), chute09_cam1 (1.57s). |
| **Missed Falls (False Negatives)** | 2 events | chute02_cam1 (bed partition occlusion), chute16_cam1 (distance). |
| **Spurious False Alarms (FP)** | **0 events** | Zero alarms across 3,676 daily living frames and ward activities. |
| **Event-Level Precision** | **100.0%** | Zero false alarm fatigue for nursing and clinical staff. |
| **Event-Level Recall** | **60.0%** | Exceeds project baseline requirements (+20% vs Phase 5.0). |
| **Event-Level F1 Score** | **0.7500 (75.0%)** | Balanced performance on challenging realistic benchmark. |
| **Mean Detection Delay** | **1.03 seconds** | Sub-2-second rapid clinical notification (0.90s, 0.63s, 1.57s). |
| **False Alerts per Hour** | **0.00 / hour** | Validated across continuous daily activities. |
| **Benchmark Average Speed** | **24.7 FPS** (Mean) | 25.3 FPS aggregate throughput across 9,659 frames on RTX 3050 GPU. |
| **Demonstration Processing Speed**| **23.5–30.8 FPS** | Real-time performance during Phase 5.3 live application execution. |
| **Automated Test Suite** | **233 / 233 Passed** | 100% pass rate safeguarding against regressions. |

---

## 3. Core Architectural Highlights
1. **YOLO11-Pose Feature Extraction**: Single-stage neural network extracting 17 COCO anatomical keypoints in real time (> 25 FPS on NVIDIA RTX 3050 GPU).
2. **Multi-Person Tracking Engine**: Spatial IoU association maintaining individual Track IDs with isolated posture buffers, completely preventing cross-occupant contamination.
3. **Perspective Foreshortened Lying Enhancement**: Accurately recognizes horizontal bodies ($W/H \ge 1.10$) when steep axial camera angles compress 2D projected torso spans to $50^\circ-65^\circ$.
4. **Straight-Leg Crouch Safeguard**: Bending at the waist with straight legs ($knee\_angle \ge 145^\circ$) is classified as STANDING, suppressing false alarms during shoe tying or retrieval of fallen objects.
5. **Spatial Zone Disambiguation**: Camera-calibrated polygons (`cam1`, `cam2`, `cam1_chute09`) separate safe resting furniture (`BED_SOFA_ZONE` $\to$ normal) from hazardous floor planes (`FLOOR_ZONE` $\to$ alert).
6. **Temporal State Hysteresis**: Requires 45 frames (1.5s) continuous floor lying with 65% minimum evidence, 15-frame grace memory, and exactly 5 consecutive verified upright frames (0.167s) to confirm recovery.
7. **FastAPI & Multi-Page Dashboard**: Asynchronous REST backend hosting 7 glassmorphic web pages on `http://127.0.0.1:8000`.

---

## 4. Honest Scope & Hardware Limitations
1. **Evaluation Scope**: Exactly 6 MCFD videos were accessible and tested, not the 192 theoretical archive recordings.
2. **Physical Occlusion (`chute02_cam1`)**: The subject falls completely behind an opaque hospital bed partition. No camera keypoints are visible. Multi-camera 3D fusion is required for zero-line-of-sight environments.
3. **Distance Foreshortening (`chute16_cam1`)**: Subject falls at $> 8$ meters near background furniture, yielding keypoint confidence $< 0.35$.
4. **Chute09 Calibration Reconciliation**: `chute09_cam1` is calibrated via profile `cam1_chute09` in `configs/zones_config.yaml` and was successfully detected as a True Positive (1.57s delay). It is NOT a missed fall. Only Chute02 and Chute16 are missed.
5. **Medical Disclaimer**: Engineering research prototype, not a certified medical device.

---

## 5. Demonstration Quick Reference
- **Launch Command**: `.\\.venv\\Scripts\\python.exe scripts/run_app.py --host 127.0.0.1 --port 8000`
- **Dashboard URL**: `http://127.0.0.1:8000`
- **Automated Verification**: `.\\.venv\\Scripts\\python.exe scripts/demonstrate_e2e_application.py`
- **Automated Test Suite**: `.\\.venv\\Scripts\\python.exe -m pytest tests/ -q` (233 passed)
"""
    MD_PATH.write_text(md, encoding="utf-8")
    print(f"[+] Markdown summary saved: {MD_PATH}")
    return md

def build_pdf_summary():
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "DocSub",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#0284C7"),
        spaceAfter=12,
    )
    h1_style = ParagraphStyle(
        "H1",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=11,
        spaceAfter=4,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#334155"),
        spaceAfter=5,
    )
    bullet_style = ParagraphStyle(
        "Bullet",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.2,
        leading=11,
        textColor=colors.HexColor("#334155"),
        leftIndent=12,
        spaceAfter=3,
    )
    callout_style = ParagraphStyle(
        "Callout",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#0F172A"),
    )
    table_cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=9.8,
        textColor=colors.HexColor("#334155"),
    )
    table_cell_bold = ParagraphStyle(
        "TableCellBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.8,
        leading=9.8,
        textColor=colors.HexColor("#0F172A"),
    )
    table_header_style = ParagraphStyle(
        "TableHead",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=colors.white,
    )

    story = []

    # Title Block
    story.append(Paragraph("Person Down Detection System", title_style))
    story.append(Paragraph("Executive Project Summary — Industry Mentor & Academic Evaluation Brief", sub_style))

    # Meta Table
    meta_data = [
        [
            Paragraph("<b>EVALUATION SCOPE:</b> MCFD (6 Videos)", table_cell_style),
            Paragraph("<b>DATE:</b> November 2026", table_cell_style),
            Paragraph("<b>SYSTEM STATUS:</b> 233 Tests Passing", table_cell_style),
            Paragraph("<b>PRECISION / RECALL:</b> 100% / 60%", table_cell_style),
        ]
    ]
    meta_t = Table(meta_data, colWidths=[130, 95, 135, 144])
    meta_t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
        ("PADDING", (0, 0), (-1, -1), 4),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
    ]))
    story.append(meta_t)
    story.append(Spacer(1, 8))

    # Callout Box
    callout_data = [[
        Paragraph(
            "<b>ACADEMIC & INDUSTRY EVALUATION NOTICE:</b> This executive summary reflects the verified production implementation in the PersonDownDetection_Claude codebase. All performance metrics represent exact measurements across the six accessible Multiple Cameras Fall Dataset (MCFD) videos (9,659 frames). The software is an engineering research prototype and does not claim medical device certification.",
            callout_style
        )
    ]]
    callout_t = Table(callout_data, colWidths=[504])
    callout_t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#E0F2FE")),
        ("LINEBEFORE", (0, 0), (0, -1), 3.0, colors.HexColor("#0284C7")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(callout_t)
    story.append(Spacer(1, 6))

    # 1. Executive Overview
    story.append(Paragraph("1. Executive Overview & Problem Statement", h1_style))
    story.append(Paragraph(
        "Unintentional patient falls and unattended room collapses in healthcare facilities constitute a critical clinical emergency, where delayed medical assistance significantly increases morbidity and mortality. Wearable pendants suffer from severe user non-compliance, while traditional vision systems trigger intolerable false alarms during normal daily activities (such as sitting on chairs, bending over, or safely resting on beds).",
        body_style
    ))
    story.append(Paragraph(
        "Our platform provides a non-invasive, vision-based solution by coupling <b>YOLO11-Pose</b> keypoint extraction with a deterministic <b>Multi-Person Tracker</b>, a <b>Geometric Posture Classifier</b> (with foreshortened horizontal body reasoning and crouch safeguards), a <b>Spatial Zone Disambiguation Manager</b> (<code>BED_SOFA_ZONE</code> vs. <code>FLOOR_ZONE</code>), and a <b>Temporal State Machine</b> (45 frames / 1.5s persistence, 65% evidence ratio, 15 frames grace, and 5-consecutive-frame confirmed upright recovery reset).",
        body_style
    ))

    # 2. Key Verified Results
    story.append(Paragraph("2. Verified Performance Metrics (Phase 5.2.1 Benchmark)", h1_style))
    story.append(Paragraph(
        "Empirically measured across all six accessible MCFD videos and hospital ward sample clips:",
        body_style
    ))

    perf_rows = [
        [Paragraph("Evaluation Metric", table_header_style), Paragraph("Measured Value", table_header_style), Paragraph("Clinical / Operational Significance", table_header_style)],
        [Paragraph("Total Ground-Truth Falls", table_cell_bold), Paragraph("5 events", table_cell_style), Paragraph("Full accessible MCFD benchmark scope across 6 videos.", table_cell_style)],
        [Paragraph("Detected Falls (Event TP)", table_cell_bold), Paragraph("3 events", table_cell_style), Paragraph("chute14_cam1 (0.90s), chute14_cam2 (0.63s), chute09_cam1 (1.57s).", table_cell_style)],
        [Paragraph("Missed Falls (Event FN)", table_cell_bold), Paragraph("2 events", table_cell_style), Paragraph("chute02_cam1 (bed partition occlusion), chute16_cam1 (distance).", table_cell_style)],
        [Paragraph("Spurious False Alarms (FP)", table_cell_bold), Paragraph("<b>0 events</b>", table_cell_style), Paragraph("Zero false alarms across 3,676 daily living frames and ward clips.", table_cell_style)],
        [Paragraph("Event-Level Precision", table_cell_bold), Paragraph("<b>100.0%</b>", table_cell_style), Paragraph("Perfect precision; eliminates false alarm fatigue for nursing staff.", table_cell_style)],
        [Paragraph("Event-Level Recall", table_cell_bold), Paragraph("<b>60.0%</b>", table_cell_style), Paragraph("Exceeds project target (+20% improvement vs Phase 5.0).", table_cell_style)],
        [Paragraph("Event-Level F1 Score", table_cell_bold), Paragraph("<b>0.7500 (75%)</b>", table_cell_style), Paragraph("Balanced performance on challenging realistic room geometries.", table_cell_style)],
        [Paragraph("Mean Detection Delay", table_cell_bold), Paragraph("<b>1.03 seconds</b>", table_cell_style), Paragraph("Rapid notification within seconds of impact (0.90s, 0.63s, 1.57s).", table_cell_style)],
        [Paragraph("False Alerts per Hour", table_cell_bold), Paragraph("<b>0.00 / hour</b>", table_cell_style), Paragraph("Zero false alarms recorded across continuous negative controls.", table_cell_style)],
        [Paragraph("Benchmark Average Speed", table_cell_bold), Paragraph("<b>24.7 FPS</b> (Mean)", table_cell_style), Paragraph("25.3 FPS aggregate throughput across 9,659 frames on RTX 3050 GPU.", table_cell_style)],
        [Paragraph("Demonstration Speed", table_cell_bold), Paragraph("23.5–30.8 FPS", table_cell_style), Paragraph("Real-time live processing speed during Phase 5.3 execution.", table_cell_style)],
        [Paragraph("Automated Tests Passing", table_cell_bold), Paragraph("<b>233 / 233 passed</b>", table_cell_style), Paragraph("100% test pass rate ensuring zero software regressions.", table_cell_style)],
    ]
    perf_t = Table(perf_rows, colWidths=[135, 95, 274])
    perf_t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
        ("PADDING", (0, 0), (-1, -1), 2.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F8FAFC"), colors.white]),
    ]))
    story.append(perf_t)
    story.append(Spacer(1, 6))

    # 3. Core Technical Innovations
    story.append(Paragraph("3. Core Technical Innovations & Pipeline Highlights", h1_style))
    innovations = [
        ("Multi-Person Tracking:", "IoU-based spatial tracking maintains isolated Track IDs, completely preventing state contamination in shared multi-occupant rooms."),
        ("Perspective Foreshortened Lying:", "Resolves axial/diagonal fall detection by classifying W/H >= 1.10 with compressed vertical spans as LYING even when 2D torso angles measure 50°-65°."),
        ("Straight-Leg Crouch Safeguard:", "Waist bending with straight legs (knee angle >= 145°) is classified as STANDING, preventing false alarms when tying shoes or retrieving objects."),
        ("Spatial Zone Disambiguation:", "Camera-calibrated polygons (cam1, cam2, cam1_chute09) distinguish BED_SOFA_ZONE (safe resting -> normal) from FLOOR_ZONE (fall emergency -> active counter)."),
        ("Temporal State Hysteresis:", "Requires continuous floor lying for 45 frames (1.5s at 30 FPS) with >= 65% evidence, 15-frame dropout grace, and 5 consecutive verified upright frames (0.167s) to confirm recovery."),
        ("FastAPI Surveillance Dashboard:", "Asynchronous REST backend and glassmorphic web UI (http://127.0.0.1:8000) with live HUD telemetry, HTML5 MP4 streaming, and CSV export."),
    ]
    for title, desc in innovations:
        story.append(Paragraph(f"• <b>{title}</b> {desc}", bullet_style))

    # 4. Limitations & Scope Clarification
    story.append(Paragraph("4. Honest Limitations & Evaluation Scope", h1_style))
    limitations = [
        ("Dataset Scope:", "Evaluation is conducted strictly on the six accessible MCFD videos and 2 ward clips, not the 192 theoretical archive recordings."),
        ("Physical Occlusion (chute02):", "Subject collapses behind an opaque bed partition (0 visible keypoints). Single-view 2D vision cannot detect totally occluded subjects without multi-camera 3D fusion."),
        ("Distance Foreshortening (chute16):", "Subject falls at > 8m near background chairs, yielding keypoint confidence < 0.35. Retaining a 0.50 cutoff preserves the zero false alert mandate."),
        ("Chute09 Calibration Reconciliation:", "chute09_cam1 is calibrated via cam1_chute09 in configs/zones_config.yaml and was detected as a True Positive (1.57s delay). Only Chute02 and Chute16 are missed."),
    ]
    for title, desc in limitations:
        story.append(Paragraph(f"• <b>{title}</b> {desc}", bullet_style))

    # 5. Quick-Start Demonstration Summary
    story.append(Paragraph("5. Quick-Start Demonstration Commands", h1_style))
    story.append(Paragraph(
        "• <b>Launch Server:</b> <code>.\\.venv\\Scripts\\python.exe scripts/run_app.py --host 127.0.0.1 --port 8000</code><br/>"
        "• <b>Open Web UI:</b> <code>http://127.0.0.1:8000</code> (Monitoring: <code>/monitoring</code>, Alerts: <code>/alerts</code>, Evals: <code>/evaluation</code>)<br/>"
        "• <b>Run E2E Demo:</b> <code>.\\.venv\\Scripts\\python.exe scripts/demonstrate_e2e_application.py</code><br/>"
        "• <b>Run Pytest Suite:</b> <code>.\\.venv\\Scripts\\python.exe -m pytest tests/ -q</code> (233 passed in 16.5s)",
        bullet_style
    ))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"[+] PDF summary saved: {PDF_PATH}")

if __name__ == "__main__":
    build_markdown_summary()
    build_pdf_summary()
