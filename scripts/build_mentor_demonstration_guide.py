#!/usr/bin/env python3
"""
Builds the Mentor Demonstration Guide in both Markdown and DOCX formats.
Phase 6 Final Project Documentation & Mentor Submission.
Reconciled for:
1. Recovery logic: 5 consecutive verified upright frames (0.167s hysteresis at 30 FPS).
2. Chute09 calibration: Explicitly explains calibrated status (cam1_chute09 in configs/zones_config.yaml)
   and True Positive fall detection at frame 717 (1.57s delay); confirms only Chute02 & Chute16 missed.
3. Processing speed: Benchmark average (24.7 FPS mean, 25.3 FPS throughput across 6 MCFD videos)
   kept strictly separate from Phase 5.3 demonstration speeds (23.5–30.8 FPS).
"""

from pathlib import Path
import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "docs" / "final_submission"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MD_PATH = OUTPUT_DIR / "Mentor_Demonstration_Guide.md"
DOCX_PATH = OUTPUT_DIR / "Mentor_Demonstration_Guide.docx"

COLOR_PRIMARY = RGBColor(15, 23, 42)      # Slate Navy #0F172A
COLOR_SECONDARY = RGBColor(2, 132, 199)   # Ocean Cyan #0284C7
COLOR_MUTED = RGBColor(100, 116, 139)     # Slate Gray #64748B
COLOR_TEXT = RGBColor(51, 65, 85)         # Charcoal Slate #334155
HEX_PRIMARY = "0F172A"
HEX_SECONDARY = "0284C7"
HEX_LIGHT_BG = "F8FAFC"
HEX_HIGHLIGHT = "E0F2FE"

def set_cell_background(cell, hex_color):
    tcPr = cell._element.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    tcPr.append(shd)

def set_cell_margins(cell, top=100, bottom=100, left=140, right=140):
    tcPr = cell._element.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tcPr.append(tcMar)

def format_table(table):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(table.rows):
        trPr = row._element.get_or_add_trPr()
        trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        if i == 0:
            trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
        for cell in row.cells:
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell)
            if i == 0:
                set_cell_background(cell, HEX_PRIMARY)
                for paragraph in cell.paragraphs:
                    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for run in paragraph.runs:
                        run.font.bold = True
                        run.font.color.rgb = RGBColor(255, 255, 255)
                        run.font.size = Pt(9.5)
            else:
                bg = HEX_LIGHT_BG if i % 2 == 1 else "FFFFFF"
                set_cell_background(cell, bg)
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.font.size = Pt(9)
                        run.font.color.rgb = COLOR_TEXT

def add_callout(doc, text, title="MENTOR INSTRUCTION"):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.columns[0].width = Inches(6.5)
    cell = table.cell(0, 0)
    set_cell_background(cell, HEX_HIGHLIGHT)
    set_cell_margins(cell, top=140, bottom=140, left=200, right=200)

    tcPr = cell._element.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="none"/>'
        f'<w:left w:val="single" w:sz="36" w:space="0" w:color="{HEX_SECONDARY}"/>'
        f'<w:bottom w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(borders)

    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.15
    run_t = p.add_run(f"[{title}] ")
    run_t.font.bold = True
    run_t.font.size = Pt(9.5)
    run_t.font.color.rgb = COLOR_SECONDARY
    run_b = p.add_run(text)
    run_b.font.size = Pt(9)
    run_b.font.color.rgb = COLOR_TEXT
    doc.add_paragraph().paragraph_format.space_after = Pt(4)

def build_markdown_guide():
    md = """# Person Down Detection System
## Mentor Demonstration & System Evaluation Guide
### Step-by-Step Practical Manual for Industry Mentors & Evaluators

**Project:** Person Down Detection System (Phase 6 Final Release)  
**Target Audience:** Industry Mentors, Academic Project Evaluators, Clinical Engineers  
**System Verification:** 233 Passing Automated Tests | 100% Precision | 60% Recall | 1.03s Mean Delay  
**Runtime Environment:** Python 3.11 + PyTorch 2.5.1 + NVIDIA CUDA (RTX 3050 Laptop GPU)  
**Throughput:** 24.7 FPS Benchmark Mean (25.3 FPS Throughput) | 23.5–30.8 FPS Live Demonstration  

---

## 1. Quick-Start Application Launch

### 1.1 Exact Application Launch Command
To launch the application from the project root directory:

```powershell
# Navigate to the workspace directory
cd c:\\Users\\SAMRUDHI\\Desktop\\PersonDownDetection_Claude

# Launch the FastAPI application server using the virtual environment Python
.\\.venv\\Scripts\\python.exe scripts/run_app.py --host 127.0.0.1 --port 8000
```

*Alternatively, run directly via Uvicorn:*
```powershell
.\\.venv\\Scripts\\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

### 1.2 Verifying Server Startup
When the server starts successfully, the terminal displays:
```text
======================================================================
 PERSON DOWN DETECTION SYSTEM - WEB APPLICATION (PHASE 7)
======================================================================
 Binding URL    : http://127.0.0.1:8000
 Local Web UI   : http://localhost:8000
 OpenAPI Docs   : http://localhost:8000/docs
 Project Root   : C:\\Users\\SAMRUDHI\\Desktop\\PersonDownDetection_Claude
 Press Ctrl+C to terminate the application.
======================================================================
INFO:     Started server process [PID]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

---

## 2. Dashboard Navigation & URL Directory

Open Google Chrome or any modern web browser and navigate to:
**`http://127.0.0.1:8000`**

The platform provides seven dedicated functional pages:

| Page Name | Browser URL Route | Key Operational Capabilities for Evaluators |
| :--- | :--- | :--- |
| **Overview Dashboard** | `http://127.0.0.1:8000/` | System status KPI cards, active GPU device, quick actions, recent events feed. |
| **Real-Time Monitoring** | `http://127.0.0.1:8000/monitoring` | Video upload dropzone, benchmark sample dropdown, live HUD telemetry, HTML5 player. |
| **Dataset Explorer** | `http://127.0.0.1:8000/dataset` | Indexed catalog of all video files, format filters, frame dimensions, quick-queue. |
| **Candidate Events** | `http://127.0.0.1:8000/alerts` | Filterable candidate event timeline, trigger/start/end frames, RFC-4180 CSV export. |
| **Benchmark Evaluations**| `http://127.0.0.1:8000/evaluation` | Protocol A & B confusion matrices, per-video metrics, JSON report downloads. |
| **Spatial Zones** | `http://127.0.0.1:8000/zones` | Polygon coordinate tables, validated camera views, visual overlay previews. |
| **System Diagnostics** | `http://127.0.0.1:8000/diagnostics` | PyTorch CUDA stats, GPU memory, worker threads, directory checks, rolling logs. |
| **OpenAPI Swagger Docs**| `http://127.0.0.1:8000/docs` | Interactive Swagger API interface for testing all REST endpoints directly. |

---

## 3. Step-by-Step Video Demonstration Workflows

### Demonstration Scenario 1: Living Room Floor Fall (`floor_fall.mp4`)
*Objective: Demonstrate immediate detection of a verified floor collapse in a home environment.*

1. In the web browser, click on **Monitoring** in the top navigation bar (`/monitoring`).
2. In the **Select Video Source** card, click on the **Upload Local Video** tab.
3. Drag and drop `data/samples/floor_fall.mp4` into the dotted upload area (or click **Browse Video Files** and select it).
4. Leave Camera View set to **Camera 1 (Default / Living Room)**.
5. Click the primary blue button: **Start Video Processing**.
6. **Observe the Live Telemetry HUD**:
   - The progress bar advances from 0% to 100% at ~23.5 FPS.
   - Initial frames (1–70): Subject is walking and standing $\to$ HUD displays **NORMAL 🛡️** (Green).
   - Frame ~75: Subject begins collapsing toward the floor $\to$ Posture transitions to **LYING** and Zone shows **floor_zone**.
   - As floor lying persists beyond 1.5 seconds ($> 45$ frames), at **Frame 100 (4.00s)**, the HUD badge flashes **FALL CONFIRMED 🚨** (Red).
   - An audio emergency siren chimes in the browser.
7. **Observe Completed Playback & Downloads**:
   - When processing completes (18.55s), the HTML5 video player loads the annotated MP4.
   - Click **Play** to observe 17-keypoint skeletal tracking and real-time bounding boxes.
   - Click **Download Video** to save the annotated MP4 (20.27 MB).
   - Click **Download JSON Report** to export the structured detection report.

---

### Demonstration Scenario 2: Hospital Ward Daily Living Control (`normal_ward.mp4`)
*Objective: Prove zero false alarms on normal upright and sitting daily activities.*

1. On the **Monitoring** page (`/monitoring`), select **Upload Local Video**.
2. Select or upload `data/samples/normal_ward.mp4`.
3. Click **Start Video Processing**.
4. **Observe the Telemetry**:
   - The video processes all 187 frames at 24.6 FPS depicting nurses and patients walking, sitting, and conversing.
   - The posture indicator shows **STANDING** and **SITTING**.
   - The status badge remains **NORMAL 🛡️** throughout the entire video.
   - **Result**: Candidate events count = **0**. No false alarms are generated.

---

### Demonstration Scenario 3: MCFD Benchmark Corner View Fall (`mcfd_chute14_cam1.avi`)
*Objective: Demonstrate detection on the internationally recognized MCFD benchmark dataset.*

1. On the **Monitoring** page, click the **Server Library Sample** tab.
2. Open the **Choose Sample Video** dropdown and select:
   `mcfd_chute14_cam1.avi (MCFD Fall - Mat)`
3. Ensure Camera Configuration is set to **Camera 1 (Default / Living Room)**.
4. Click **Start Video Processing**.
5. **Observe Progress & Telemetry**:
   - The pipeline decodes 1,499 frames at ~30.8 FPS on the NVIDIA RTX 3050 GPU.
   - Between frames 0 and 1088, the subject walks and sits $\to$ HUD shows **NORMAL 🛡️**.
   - Ground-truth fall begins at frame 1089.
   - At **Frame 1116 (37.20s)**, after 45 frames of verified floor persistence, the alert triggers: **FALL CONFIRMED 🚨**.
   - **Detection Delay**: $(1116 - 1089) / 30.0 = \mathbf{0.90\text{ seconds}}$.
   - Posture: `LYING`, Spatial Zone: `floor_zone`, Confidence: `0.88`.

---

### Demonstration Scenario 4: MCFD Benchmark Calibrated View Fall (`mcfd_chute09_cam1.avi`)
*Objective: Demonstrate fall detection with dining table/chair partial occlusion under calibrated profile cam1_chute09.*

1. Select `mcfd_chute09_cam1.avi` from the sample dropdown.
2. Camera configuration is calibrated as **cam1_chute09** (validated in `configs/zones_config.yaml`).
3. Click **Start Video Processing**.
4. The pipeline processes 933 frames at 25.6 FPS benchmark speed.
5. At **Frame 717**, the alert triggers (**FALL CONFIRMED 🚨**):
   - Ground-truth fall onset: Frame 670.
   - **Detection Delay**: $(717 - 670) / 30.0 = \mathbf{1.57\text{ seconds}}$.
   - **Outcome**: Successfully detected as a **True Positive**. The table/chair clutter creates partial occlusion, accounting for the 1.57s latency, but the calibrated zone and posture rules successfully confirm the fall.

---

### Demonstration Scenario 5: Multi-Job State Isolation
*Objective: Verify that concurrent video processing jobs do not cross-contaminate tracking states.*

Mentors can run the automated end-to-end verification script from a separate PowerShell terminal while the server is active:

```powershell
.\\.venv\\Scripts\\python.exe scripts/demonstrate_e2e_application.py
```

The script automatically executes 9 validation stages:
1. Validates all 7 web UI routes and diagnostics.
2. Uploads and processes `floor_fall.mp4` (confirms 1 fall in `floor_zone`).
3. Uploads and processes `normal_ward.mp4` (confirms 0 false alarms).
4. Processes `mcfd_chute14_cam1.avi` (confirms fall at frame 1116, delay 0.90s).
5. Tests HTML5 video streaming and byte-range seeking.
6. Queries the event timeline and exports CSV.
7. Downloads the official complete MCFD evaluation report JSON.
8. Submits two concurrent jobs (`floor_fall` and `normal_ward`) simultaneously, verifying isolated UUIDs and clean state isolation.
9. Tests negative security cases (rejects `.sh` files, 0-byte uploads, path traversal).

---

## 4. How to Inspect Candidate Event Timeline & Export CSV

1. In the top navigation bar, click **Alerts & Events** (`/alerts`).
2. The page displays the **Candidate Events Timeline** table listing all detected falls.
3. Mentors can filter events:
   - By Status: `CANDIDATE_CONFIRMED`, `BENCHMARK_CONFIRMED`.
   - By Posture: `LYING`, `SITTING`, `STANDING`.
   - By Zone: `floor_zone`, `floor_mat`.
4. Click the **Export Events (CSV)** button in the top right corner.
5. The browser immediately downloads `person_down_candidate_events.csv` with standard RFC-4180 columns:
   `Event ID, Job ID, Source Video, Camera ID, Trigger Frame, Start Frame, End Frame, Trigger Time (s), Trigger Time (MM:SS), Duration (s), Status, Classification Type, Peak Posture, Peak Confidence, Spatial Zone`.

---

## 5. How to Download Official Benchmark Reports

1. In the top navigation bar, click **Evaluations** (`/evaluation`).
2. The page renders the official benchmark comparison:
   - Protocol A (Raw) vs. Protocol B (Masked) confusion matrices.
   - Aggregate Event Metrics: Recall 60.0%, Precision 100.0%, F1 0.7500, Mean Delay 1.03s.
   - Per-video detection delays and individual matrix breakdowns.
   - SHA-256 integrity hashes of baseline configuration files.
3. Under the **Available Benchmark Reports** section, locate:
   `complete_mcfd_evaluation_report.json`
4. Click the **Download** button to inspect the complete reconciled JSON report.

---

## 6. How to Verify Automated Test Suite

Mentors can independently verify that all 233 automated unit, integration, and platform tests pass with zero regressions:

```powershell
# Run the complete test suite
.\\.venv\\Scripts\\python.exe -m pytest tests/ -v
```

Expected output:
```text
======================== 233 passed, 1 warning in 16.47s ========================
```

Key test suites included:
- `tests/test_platform_endpoints.py` (16 tests): Tests all REST routes, file streaming, downloads, and security.
- `tests/test_phase7_app.py` (21 tests): Tests video validation, zone disambiguation, and pipeline execution.
- `tests/test_multi_person_pipeline_integration.py` (23 tests): Tests multi-person tracking and concurrent job state isolation.
- `tests/test_temporal_tracker.py` (20 tests): Tests 45-frame persistence, 15-frame grace, and 5-consecutive-frame confirmed upright recovery hysteresis.
- `tests/test_posture_classifier.py` (27 tests): Tests foreshortened lying, torso angles, and crouch safeguards.
- `tests/test_spatial_zones.py` (17 tests): Tests polygon ray casting and bed/sofa disambiguation.

---

## 7. Mentor Evaluation FAQ

**Q1: Did you train the YOLO11-Pose model?**  
*A: No. We used the official pretrained `yolo11n-pose.pt` weights from Ultralytics. Our original engineering contribution lies in the multi-person tracking engine, geometric posture classification rules (foreshortened lying and crouch safeguards), spatial zone polygon calibration, and the temporal hysteresis state machine.*

**Q2: What is the recovery logic implementation?**  
*A: The system enforces a 5-consecutive-frame (0.167 seconds at 30 FPS) confirmed upright recovery requirement (`upright_recovery_confirmation_frames: 5`). When a person in a candidate or possible-down state stands up, sits, or moves into a bed/sofa, the tracker enters `pending_upright_recovery` and requires 5 consecutive verified upright observations before transitioning back to `NORMAL`. A single ambiguous frame resets the recovery counter, preventing tracking noise from erroneously cancelling an emergency alert.*

**Q3: What is the calibration status and detection outcome for Chute09?**  
*A: `chute09_cam1` is calibrated via a dedicated camera configuration profile (`cam1_chute09`) in `configs/zones_config.yaml` specifying validated polygons for `chair_table_zone`, `sofa_zone`, and `floor_zone`. When evaluated in Phase 5.1/5.2, `mcfd_chute09_cam1.avi` was successfully detected as a True Positive at frame 717 with a 1.57-second detection delay. The foreground dining table and chairs cause minor occlusion during descent, explaining the 1.57s delay, but Chute09 is a confirmed detected fall (one of the 3 True Positives).*

**Q4: Which falls were missed and why?**  
*A: Across the 5 ground-truth falls in the accessible 6 MCFD videos, exactly two falls were missed (False Negatives):*
1. *`chute02_cam1`: The subject falls completely behind an opaque hospital bed partition. Zero keypoints are visible to camera 1. Single-view 2D vision cannot detect totally occluded subjects without multi-view fusion.*
2. *`chute16_cam1`: The subject falls at extreme distance (> 8 meters from the camera lens) near background furniture, yielding keypoint confidence below 0.35. Lowering thresholds caused false alarms on background coats, so the 0.50 threshold was retained to safeguard zero false alarms.*

**Q5: What are the processing speeds?**  
*A: Benchmark processing speed (Phase 5.2.1 report) averaged 24.7 FPS (arithmetic mean across the 6 videos; 25.3 FPS aggregate throughput across 9,659 frames) on an NVIDIA RTX 3050 Laptop GPU. Live demonstration processing speeds (Phase 5.3) operated between 23.5 FPS (multipart upload and status polling) and 30.8 FPS.*

**Q6: Is the system ready for clinical hospital deployment?**  
*A: No. This is an engineering research prototype. Hospital deployment requires multi-camera 3D fusion, clinical validation trials, medical device certification (FDA/CE), and integration with hospital nurse call systems.*

---
*(End of Mentor Demonstration Guide)*
"""
    MD_PATH.write_text(md, encoding="utf-8")
    print(f"[+] Markdown guide saved: {MD_PATH}")
    return md

def build_docx_guide():
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

        header = section.header
        hp = header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hrun = hp.add_run("Person Down Detection System — Mentor Demonstration Guide")
        hrun.font.size = Pt(8.5)
        hrun.font.color.rgb = COLOR_MUTED

        footer = section.footer
        fp = footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        frun = fp.add_run("Practical Evaluation Manual | Phase 6 Final Release")
        frun.font.size = Pt(8.5)
        frun.font.color.rgb = COLOR_MUTED

    # Title Block
    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_before = Pt(0)
    title_p.paragraph_format.space_after = Pt(4)
    run_t = title_p.add_run("Mentor Demonstration Guide")
    run_t.font.size = Pt(22)
    run_t.font.bold = True
    run_t.font.color.rgb = COLOR_PRIMARY

    sub_p = doc.add_paragraph()
    sub_p.paragraph_format.space_before = Pt(0)
    sub_p.paragraph_format.space_after = Pt(12)
    run_s = sub_p.add_run("Step-by-Step Practical Manual for Industry Mentors & Academic Evaluators")
    run_s.font.size = Pt(12)
    run_s.font.color.rgb = COLOR_SECONDARY

    add_callout(
        doc,
        "This guide provides exact terminal commands, URLs, and demonstration steps to evaluate the Person Down Detection System. All demonstrated features are live and operational on http://127.0.0.1:8000.",
        title="DEMONSTRATION QUICK NOTE"
    )

    def add_sec_heading(title, level=1):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(title)
        run.font.bold = True
        if level == 1:
            run.font.size = Pt(14)
            run.font.color.rgb = COLOR_PRIMARY
        else:
            run.font.size = Pt(11.5)
            run.font.color.rgb = COLOR_SECONDARY
        return p

    def add_body_p(text, bold_prefix=None):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.15
        if bold_prefix:
            r_pre = p.add_run(bold_prefix)
            r_pre.font.bold = True
            r_pre.font.size = Pt(9.5)
            r_pre.font.color.rgb = COLOR_PRIMARY
        r = p.add_run(text)
        r.font.size = Pt(9.5)
        r.font.color.rgb = COLOR_TEXT
        return p

    add_sec_heading("1. Application Launch Details")
    add_body_p(
        "Exact Launch Command:\n"
        ".\\.venv\\Scripts\\python.exe scripts/run_app.py --host 127.0.0.1 --port 8000\n\n"
        "Alternative Uvicorn Command:\n"
        ".\\.venv\\Scripts\\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000\n\n"
        "Local Dashboard URL: http://127.0.0.1:8000\n"
        "OpenAPI Swagger Documentation: http://127.0.0.1:8000/docs"
    )

    add_sec_heading("2. Multi-Page Dashboard Directory")
    add_body_p(
        "• Overview Dashboard: http://127.0.0.1:8000/\n"
        "• Real-Time Monitoring: http://127.0.0.1:8000/monitoring\n"
        "• Dataset Explorer: http://127.0.0.1:8000/dataset\n"
        "• Candidate Events Timeline: http://127.0.0.1:8000/alerts\n"
        "• Benchmark Evaluations: http://127.0.0.1:8000/evaluation\n"
        "• Spatial Zones & Calibration: http://127.0.0.1:8000/zones\n"
        "• System Diagnostics & Logs: http://127.0.0.1:8000/diagnostics"
    )

    add_sec_heading("3. Step-by-Step Demonstration Workflows")
    add_body_p(
        "Workflow 1: Living Room Floor Fall (floor_fall.mp4)\n"
        "1. Open http://127.0.0.1:8000/monitoring.\n"
        "2. Click 'Upload Local Video', select data/samples/floor_fall.mp4, and click 'Start Video Processing'.\n"
        "3. Observe progress: walking/standing shows NORMAL (Green). At frame ~75, subject collapses into floor_zone.\n"
        "4. At Frame 100 (4.00s), after 45 frames of verified floor persistence, the HUD flashes FALL CONFIRMED (Red) and an emergency siren chimes.\n"
        "5. Play the generated annotated MP4 (20.27 MB) with synchronized seek controls, and download the JSON report."
    )
    add_body_p(
        "Workflow 2: Normal Ward Activity Negative Control (normal_ward.mp4)\n"
        "1. Upload data/samples/normal_ward.mp4 on the monitoring page.\n"
        "2. Observe 187 frames of nurses and patients walking and sitting at 24.6 FPS.\n"
        "3. The HUD remains NORMAL throughout. Exactly 0 candidate events are logged (0 false alarms)."
    )
    add_body_p(
        "Workflow 3: MCFD Benchmark Mat Fall (mcfd_chute14_cam1.avi)\n"
        "1. Select mcfd_chute14_cam1.avi from the Server Library Sample dropdown.\n"
        "2. Click 'Start Video Processing'. The GPU processes 1,499 frames at ~30.8 FPS.\n"
        "3. At Frame 1116 (37.20s), the fall alert triggers with 0.90s detection delay (GT start: 1089).\n"
        "4. Telemetry confirms LYING posture in floor_zone with 0.88 confidence."
    )
    add_body_p(
        "Workflow 4: MCFD Benchmark Calibrated View Fall (mcfd_chute09_cam1.avi)\n"
        "1. Select mcfd_chute09_cam1.avi from the sample dropdown.\n"
        "2. Camera configuration is calibrated as cam1_chute09 (validated in configs/zones_config.yaml).\n"
        "3. Click 'Start Video Processing'. Processed at 25.6 FPS benchmark speed.\n"
        "4. At Frame 717, alert triggers: FALL CONFIRMED (1.57s delay, GT onset: 670). Confirms True Positive fall."
    )
    add_body_p(
        "Workflow 5: Automated E2E Verification & Concurrent State Isolation\n"
        "Run in PowerShell: .\\.venv\\Scripts\\python.exe scripts/demonstrate_e2e_application.py\n"
        "The script runs all 9 automated demonstration stages, testing two concurrent jobs (floor_fall and normal_ward) and proving complete state isolation without cross-talk."
    )

    add_sec_heading("4. How to View Candidate Events & Export CSV")
    add_body_p(
        "1. Navigate to http://127.0.0.1:8000/alerts.\n"
        "2. The Candidate Events Timeline displays detected falls with start, trigger, and end frames, duration, and peak posture.\n"
        "3. Filter events by status (CANDIDATE_CONFIRMED), posture (LYING), or zone (floor_zone).\n"
        "4. Click 'Export Events (CSV)' to download person_down_candidate_events.csv."
    )

    add_sec_heading("5. How to Download Official Benchmark Reports")
    add_body_p(
        "1. Navigate to http://127.0.0.1:8000/evaluation.\n"
        "2. Review the Protocol A and Protocol B confusion matrices and per-video metrics.\n"
        "3. Click 'Download' next to complete_mcfd_evaluation_report.json to inspect the official reconciled evaluation."
    )

    add_sec_heading("6. Automated Test Verification")
    add_body_p(
        "Run the complete test suite:\n"
        ".\\.venv\\Scripts\\python.exe -m pytest tests/ -q\n\n"
        "Result: 233 passed in ~16.5 seconds across 8 test suites with zero failures."
    )

    add_sec_heading("7. Mentor Evaluation FAQ")
    add_body_p(
        "• Recovery Logic: The system enforces a 5-consecutive-frame (0.167 seconds at 30 FPS) confirmed upright recovery requirement (upright_recovery_confirmation_frames: 5). A streak of 5 consecutive verified upright observations (STANDING, SITTING, or BED_SOFA_LYING) is required to confirm genuine recovery and reset state back to NORMAL.\n"
        "• Chute09 Calibration: chute09_cam1 is calibrated via cam1_chute09 in configs/zones_config.yaml with validated chair_table_zone, sofa_zone, and floor_zone polygons. It is detected as a True Positive at frame 717 with 1.57s delay.\n"
        "• Missed Falls: Only two falls are missed across the 6 MCFD videos: chute02_cam1 (opaque bed partition occlusion) and chute16_cam1 (low confidence at > 8m distance).\n"
        "• Processing Speed: Benchmark processing speed averaged 24.7 FPS (arithmetic mean across 6 MCFD videos; 25.3 FPS aggregate throughput). Live demonstration speeds operated between 23.5 FPS and 30.8 FPS on an NVIDIA RTX 3050 Laptop GPU.\n"
        "• Medical Disclaimer: This is an engineering research prototype, not a certified medical device."
    )

    doc.save(str(DOCX_PATH))
    print(f"[+] DOCX guide saved: {DOCX_PATH}")

if __name__ == "__main__":
    build_markdown_guide()
    build_docx_guide()
