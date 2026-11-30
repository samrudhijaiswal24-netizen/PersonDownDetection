# Person Down Detection System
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
cd c:\Users\SAMRUDHI\Desktop\PersonDownDetection_Claude

# Launch the FastAPI application server using the virtual environment Python
.\.venv\Scripts\python.exe scripts/run_app.py --host 127.0.0.1 --port 8000
```

*Alternatively, run directly via Uvicorn:*
```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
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
 Project Root   : C:\Users\SAMRUDHI\Desktop\PersonDownDetection_Claude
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
   - Initial frames (1–70): Subject is walking and standing $	o$ HUD displays **NORMAL 🛡️** (Green).
   - Frame ~75: Subject begins collapsing toward the floor $	o$ Posture transitions to **LYING** and Zone shows **floor_zone**.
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
   - Between frames 0 and 1088, the subject walks and sits $	o$ HUD shows **NORMAL 🛡️**.
   - Ground-truth fall begins at frame 1089.
   - At **Frame 1116 (37.20s)**, after 45 frames of verified floor persistence, the alert triggers: **FALL CONFIRMED 🚨**.
   - **Detection Delay**: $(1116 - 1089) / 30.0 = \mathbf{0.90	ext{ seconds}}$.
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
   - **Detection Delay**: $(717 - 670) / 30.0 = \mathbf{1.57	ext{ seconds}}$.
   - **Outcome**: Successfully detected as a **True Positive**. The table/chair clutter creates partial occlusion, accounting for the 1.57s latency, but the calibrated zone and posture rules successfully confirm the fall.

---

### Demonstration Scenario 5: Multi-Job State Isolation
*Objective: Verify that concurrent video processing jobs do not cross-contaminate tracking states.*

Mentors can run the automated end-to-end verification script from a separate PowerShell terminal while the server is active:

```powershell
.\.venv\Scripts\python.exe scripts/demonstrate_e2e_application.py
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
.\.venv\Scripts\python.exe -m pytest tests/ -v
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
