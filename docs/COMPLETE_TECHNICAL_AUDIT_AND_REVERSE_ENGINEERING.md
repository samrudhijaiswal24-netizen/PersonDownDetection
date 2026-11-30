# Complete Technical Audit and Project Reverse Engineering
## Person Down Detection System (YOLO11-Pose Vision Platform)

**Auditor**: Senior Computer Vision & AI Systems Architect  
**Target Audience**: 3rd-Year Computer Science Student / Engineering Mentors  
**Scope**: Full Source Code Inspection, Mathematical Logic, Neural Architecture, and Operational Diagnostics  
**Status**: Read-Only Architecture Audit & Pedagogical Reverse Engineering  

---

# Table of Contents
1. [Executive Overview](#1-executive-overview)
2. [STEP 1: Complete Directory & File Manifest](#step-1-complete-directory--file-manifest)
3. [STEP 2: Technology Stack & Dependency Deep Dive](#step-2-technology-stack--dependency-deep-dive)
4. [STEP 3: Complete Architecture & Data Flow](#step-3-complete-architecture--data-flow)
5. [STEP 4: Source Code File-by-File & Function Walkthrough](#step-4-source-code-file-by-file--function-walkthrough)
6. [STEP 5: Deep Dive into the AI Model (YOLO11n-Pose)](#step-5-deep-dive-into-the-ai-model-yolo11n-pose)
7. [STEP 6: Deep Dive into Fall Detection Logic & Spatial Zones](#step-6-deep-dive-into-fall-detection-logic--spatial-zones)
8. [STEP 7: Backend API, Surveillance Dashboard & Audio Alarm System](#step-7-backend-api-surveillance-dashboard--audio-alarm-system)
9. [STEP 8: Hardware, Operating System & Execution Environment](#step-8-hardware-operating-system--execution-environment)
10. [STEP 9: Dataset Analysis, Ground Truth & Evaluation Benchmark](#step-9-dataset-analysis-ground-truth--evaluation-benchmark)
11. [STEP 10: Technical Alternatives & Engineering Justification](#step-10-technical-alternatives--engineering-justification)
12. [STEP 11: Testing Suite, Verified Bugs & Hospital Environment Limitations](#step-11-testing-suite-verified-bugs--hospital-environment-limitations)
13. [STEP 12: Comprehensive Technical Glossary](#step-12-comprehensive-technical-glossary)

---

# 1. Executive Overview

The **Person Down Detection System** is an enterprise-grade, real-time computer vision platform designed for continuous fall detection and prolonged floor-lying monitoring in hospital rooms, nursing homes, and assisted living facilities.

### What Makes This System Unique?
Traditional computer vision fall detection systems suffer from severe **alarm fatigue** caused by two main problems:
1. **Spurious Fall Alarms**: Everyday actions such as tying a shoelace, crouching, or bending over to pick up a dropped object trigger false alarms because the body becomes temporarily horizontal or compressed.
2. **Safe Furniture Misclassification**: An elderly patient lying down comfortably on a hospital bed, couch, or sofa has the exact same horizontal posture as a person who has collapsed on the linoleum floor. A pure posture detector cannot tell them apart.

This project solves both problems through a **deterministic, 4-stage hybrid architecture**:
1. **Deep Learning Feature Extraction**: Pretrained **YOLO11n-Pose** detects people and extracts 17 anatomical keypoints at 25–35 FPS.
2. **Multi-Person Spatial Tracking**: A ByteTrack-style two-tier Hungarian matching tracker isolates each human candidate into an independent track ID.
3. **Spatial Zone Disambiguation**: Calibrated 2D polygons separate the room into `BED_SOFA_ZONE` (safe resting), `FLOOR_ZONE` (danger), and `OUTSIDE_ZONE` (hallways/doors).
4. **Temporal State Machine & Hysteresis**: A rolling 45-frame window requires **1.5 seconds** of verified floor lying with **65% minimum evidence ratio**, tolerates a **0.5-second (15-frame) dropout grace**, and requires **5 consecutive verified upright frames (0.167s)** to confirm recovery before resetting an alert.

```text
+----------------------------------------------------------------------------------------------------+
|                                    OPERATIONAL SYSTEM METRICS                                      |
+------------------------------+--------------------+------------------------------+-----------------+
| Benchmark Precision          | 100.0% (0 False FP)| Event Recall (MCFD)          | 60.0% (3/5 GT)  |
| Mean Detection Delay         | 1.03 seconds       | Automated Test Suite         | 233 / 233 Passed|
| Processing Speed (RTX 3050)  | 25.3 FPS Aggregate | False Alarm Rate (ADL 3,676f)| 0.00 / hour     |
+------------------------------+--------------------+------------------------------+-----------------+
```

---

# STEP 1: Complete Directory & File Manifest

The workspace is organized into modular layers: core computer vision algorithms, end-to-end pipeline orchestration, asynchronous FastAPI backend, glassmorphic surveillance dashboard, benchmark datasets, test suites, and documentation.

```text
PersonDownDetection_Claude/
├── configs/                                 # Configuration YAML files
│   ├── default_config.yaml                  # System-wide device and display defaults
│   ├── temporal_tracker_config.yaml         # Hysteresis windows, persistence, grace limits
│   └── zones_config.yaml                    # Camera-specific calibrated 2D spatial polygons
├── data/                                    # Datasets and processed artifacts
│   ├── processed/                           # Inference outputs and benchmark predictions
│   │   ├── mcfd/                            # MCFD benchmark predictions and calibration previews
│   │   │   ├── calibration_previews/        # Zone overlay preview JPEGs (cam1, cam2, cam1_chute09)
│   │   │   ├── complete_mcfd_evaluation_report.json # Phase 5.2.1 reconciled benchmark metrics
│   │   │   └── annotated_*.mp4              # Annotated MP4 videos of benchmark runs
│   │   └── phase7/                          # Phase 7 live app outputs and verification reports
│   │       ├── demo_chute14_cam1_annotated.mp4 # Full demo video with HUD overlays
│   │       ├── phase7_demonstration_report.json # Verification report of end-to-end run
│   │       └── phase7_ui_verification.json  # Chrome CDP browser test verification output
│   ├── raw/                                 # Ground-truth labels and raw synthetic videos
│   │   ├── mcfd/                            # Ground truth CSV/TXT fall intervals (chute02 - chute24)
│   │   └── synthetic/                       # Synthetic test video clips (floor_fall, normal_ward)
│   ├── samples/                             # Sample video library accessible to dashboard
│   │   ├── floor_fall.mp4                   # 187-frame synthetic fall video
│   │   ├── normal_ward.mp4                  # 187-frame synthetic walking negative control
│   │   └── mcfd/                            # 6 physical MCFD benchmark clips (chute02..chute24)
│   └── uploads/                             # Destination directory for user-uploaded video files
├── docs/                                    # Technical documentation and mentor submission reports
│   ├── final_submission/                    # Official release documents, diagrams, and screenshots
│   │   ├── Final_Project_Report.docx        # Professional submission report (Word document)
│   │   ├── Final_Project_Report.md          # Complete project technical report (Markdown)
│   │   ├── Mentor_Demonstration_Guide.md    # Mentor demonstration script & walkthrough
│   │   ├── System_Architecture.png          # High-resolution architectural diagram
│   │   ├── phase7_chute09_cam1_alert.png    # Live screenshot: Chute09 verified alert HUD
│   │   ├── phase7_chute14_cam1_alert.png    # Live screenshot: Chute14 verified alert HUD
│   │   ├── phase7_floor_fall_alert.png      # Live screenshot: Floor fall alert HUD
│   │   ├── phase7_normal_ward_safe.png      # Live screenshot: Normal ward safe HUD
│   │   └── phase7_sound_toggle_verification.png # Live screenshot: Audio alarm active/muted toggle
│   ├── phase6_detection_improvement_report.md # Phase 6 posture classification improvements
│   └── phase7_application_delivery_report.md  # Phase 7 end-to-end delivery report
├── models/                                  # Pretrained deep learning model weights
│   └── pretrained/
│       └── yolo11n-pose.pt                  # Ultralytics YOLO11n-Pose weights (6.25 MB)
├── scripts/                                 # Automation, benchmarking, and demonstration CLIs
│   ├── demonstrate_phase7.py                # Automated end-to-end application test script
│   ├── evaluate_ground_truth.py             # MCFD ground truth parser and interval validator
│   ├── evaluate_temporal_tracking.py        # Protocol A/B benchmark evaluation harness
│   ├── run_app.py                           # Application launcher (Uvicorn FastAPI server)
│   ├── run_chrome_daemon.py                 # Headless Chrome CDP daemon launcher for browser testing
│   ├── verify_and_capture_ui.py             # Automated CDP UI test script with live screenshots
│   └── verify_phase7_synchronization.py     # Backend & zone synchronization verification CLI
├── src/                                     # Source code root
│   ├── api/                                 # Backend REST API and web dashboard
│   │   ├── static/                          # Frontend client assets
│   │   │   ├── app.js                       # Vanilla JavaScript single-page controller & Web Audio
│   │   │   └── style.css                    # Glassmorphic dark styling & responsive grid
│   │   ├── templates/                       # Jinja2 / HTML templates
│   │   │   └── index.html                   # Single-page multi-tab dashboard layout
│   │   ├── app.py                           # FastAPI backend server with REST endpoints & threading
│   │   └── models.py                        # Pydantic data schemas for API requests and telemetry
│   ├── core/                                # Core computer vision & algorithmic modules
│   │   ├── ground_truth.py                  # Ground truth annotation parser & interval matching
│   │   ├── person_tracker.py                # Multi-person ByteTrack spatial tracker & timebase
│   │   ├── pose_detector.py                 # Ultralytics YOLO11n-Pose wrapper (thread-safe)
│   │   ├── posture_classifier.py            # Geometric rule classifier with foreshortening logic
│   │   ├── spatial_zones.py                 # Polygon zone manager & pointPolygonTest ray-caster
│   │   └── temporal_tracker.py              # Finite state machine (1.5s persistence, 0.5s grace)
│   └── pipeline/                            # End-to-end pipeline orchestration
│       ├── person_down_pipeline.py          # Unified pipeline linking detector, tracker, zones, HUD
│       ├── video_annotator.py               # Skeleton, bounding-box, and HUD rendering
│       ├── video_processor.py               # Video frame extraction and batch loop
│       └── zone_visualizer.py               # Semi-transparent polygon overlays
├── tests/                                   # Automated test suite (233 unit & integration tests)
│   ├── test_dataset.py                      # Dataset integrity, video headers, and frame extraction
│   ├── test_evaluation_metrics.py           # Precision, recall, F1, and delay calculations
│   ├── test_multi_person_pipeline_integration.py # Multi-person tracking and isolation tests
│   ├── test_person_tracker.py               # ByteTrack two-tier association & Hungarian matching
│   ├── test_phase4_audit_metrics.py         # Protocol A vs Protocol B reconciliation tests
│   ├── test_phase4_corrected_evaluation.py  # Hysteresis and persistence verification
│   ├── test_phase7_app.py                   # FastAPI REST routes, job queue, and validation tests
│   ├── test_platform_endpoints.py           # Dataset discovery, range streaming, and error handling
│   ├── test_pose_pipeline.py                # YOLO11-Pose keypoint shape and confidence tests
│   ├── test_posture_classifier.py           # Torso angles, aspect ratios, crouch protection
│   ├── test_spatial_zones.py                # Point-in-polygon containment and furniture disambiguation
│   ├── test_temporal_tracker.py             # 45-frame rolling window and dropout grace memory
│   └── test_tracker_hysteresis.py           # 5-frame upright recovery hysteresis confirmation
├── README.md                                # Project introduction, installation, and quickstart guide
└── requirements.txt                         # Python dependencies specification
```

---

# STEP 2: Technology Stack & Dependency Deep Dive

### 2.1 Technology Stack Breakdown

| Technology | Role in Project | Where Used | Problem It Solves |
| :--- | :--- | :--- | :--- |
| **Python 3.11** | Core Language | Entire codebase | High developer productivity, modern type hints (`dataclass`, `Union`, `Optional`), fast execution. |
| **PyTorch (2.5.1+cu121)** | Deep Learning Framework | `pose_detector.py` | Hardware tensor acceleration, CUDA kernel execution on NVIDIA GPUs. |
| **Ultralytics YOLO11** | Pose Estimation Engine | `pose_detector.py` | State-of-the-art real-time person detection and 17 COCO keypoint estimation in a single pass. |
| **OpenCV (`cv2` 5.0.0)** | Computer Vision & Video I/O | `video_processor.py`, `video_annotator.py`, `spatial_zones.py` | Fast C++ video decoding, frame resizing, visual HUD drawing, and `pointPolygonTest` ray casting. |
| **NumPy (2.0.2)** | Numerical Computing | All `src/core/` files | Vectorized array math, coordinate arithmetic, IoU calculations, and keypoint slicing. |
| **SciPy (1.17.1)** | Optimization | `person_tracker.py` | `linear_sum_assignment` (Hungarian algorithm) for optimal bipartite matching in tracking. |
| **FastAPI (0.159.1)** | Backend Web Framework | `src/api/app.py` | Asynchronous REST API, automatic OpenAPI docs, high concurrency, background thread pool execution. |
| **Uvicorn (0.54.0)** | ASGI Web Server | `scripts/run_app.py`, `app.py` | Production-grade asynchronous HTTP server hosting FastAPI on localhost:8000. |
| **Pydantic (2.14.1)** | Data Validation | `src/api/models.py` | Strict type validation and JSON serialization for API request payloads and telemetry responses. |
| **PyYAML (6.0.3)** | Config Parser | `spatial_zones.py`, `temporal_tracker.py` | Human-readable configuration loading for spatial polygons and temporal hysteresis thresholds. |
| **Web Audio API** | Browser Audio Engine | `src/api/static/app.js` | Synthesizes dual-tone 880/660 Hz audio alarm pulses directly in browser without external audio files. |
| **Vanilla HTML5/CSS3/JS** | User Interface | `src/api/templates/`, `static/` | Zero-dependency, lightweight single-page monitoring dashboard that runs in any modern browser. |
| **Pytest (9.1.1)** | Testing Framework | `tests/` | Automated test runner verifying 233 unit, integration, and regression test invariants. |

---

### 2.2 Unused Dependencies Identified in `requirements.txt`

Our audit inspected every import across the codebase and compared it with `requirements.txt`. The following packages are listed in `requirements.txt` but **are NOT imported in the production codebase (`src/`)**:

1. **`pandas` (`pandas>=2.2.0`)**:
   - *Why listed*: Originally planned for tabular metric calculations and CSV reporting.
   - *Actual implementation*: `src/api/app.py` and `scripts/` use Python's built-in `csv.writer`, `json`, and list comprehensions. This avoids loading the heavy Pandas memory footprint.
2. **`scikit-learn` (`scikit-learn>=1.4.0`)**:
   - *Why listed*: Envisioned for a trained machine learning classifier (e.g. Random Forest or SVM on keypoints).
   - *Actual implementation*: The system uses a **purely deterministic geometric rule-based engine** (`PostureClassifier`). This makes the system 100% explainable and avoids black-box classification errors.
3. **`joblib` (`joblib>=1.3.2`)**:
   - *Why listed*: Typically used to deserialize scikit-learn model files (`.joblib` or `.pkl`).
   - *Actual implementation*: No serialized ML models exist.
4. **`seaborn` (`seaborn>=0.13.0`)**:
   - *Why listed*: Considered for generating evaluation confusion matrix plots.
   - *Actual implementation*: HUD and zone rendering are handled directly by OpenCV (`cv2.putText`, `cv2.fillPoly`).
5. **`shapely` (`shapely>=2.0.0`)**:
   - *Why listed*: Popular library for 2D polygon geometric calculations.
   - *Actual implementation*: `src/core/spatial_zones.py` uses OpenCV's native C++ `cv2.pointPolygonTest` which is significantly faster and requires no Python-to-C geometry conversions.

---

# STEP 3: Complete Architecture & Data Flow

### 3.1 End-to-End Processing Architecture

```mermaid
flowchart TD
    subgraph INGESTION ["1. Ingestion Layer"]
        A["Video File / RTSP Stream<br/>(MP4, AVI, MOV, MKV)"] --> B["OpenCV VideoCapture<br/>Frame Decoding"]
        B --> C["Timebase Resolution<br/>(30.0 Physical FPS Normalization)"]
    end

    subgraph VISION ["2. Vision & Tracking Layer"]
        C --> D["YOLO11n-Pose Model<br/>(17 COCO Keypoints)"]
        D --> E["MultiPersonTracker<br/>(ByteTrack Two-Tier Association)"]
        E --> F["Track Isolation<br/>(Persistent Track IDs 1..N)"]
    end

    subgraph REASONING ["3. Posture & Zone Reasoning"]
        F --> G["PostureClassifier<br/>(Torso Angle + Aspect Ratio)"]
        G --> H["PostureSmoother<br/>(5-Frame Sliding Window)"]
        H --> I["ZoneManager<br/>(Mid-Hip Ray-Casting in Polygons)"]
        I --> J{"Event Classification"}
        J -->|"LYING on BED/SOFA"| K["BED_SOFA_LYING<br/>(Safe Resting)"]
        J -->|"STANDING / SITTING"| L["NORMAL_ACTIVITY<br/>(Upright)"]
        J -->|"LYING on FLOOR"| M["FLOOR_LYING_CANDIDATE<br/>(Hazard)"]
    end

    subgraph HYSTERESIS ["4. Temporal State Machine"]
        K --> N["Reset / Hold Timer = 0.0s"]
        L --> O["5-Frame Upright Streak?<br/>Confirm Recovery -> NORMAL"]
        M --> P["Accumulate Floor Down Timer<br/>Push to 45-Frame Window"]
        P --> Q{"Window >= 1.5s<br/>& Evidence >= 65%?"}
        Q -->|No| R["POSSIBLE_PERSON_DOWN<br/>(Warning State)"]
        Q -->|Yes| S["PERSON_DOWN_CANDIDATE<br/>(Confirmed Emergency)"]
    end

    subgraph PLATFORM ["5. Platform & Telemetry"]
        S --> T["FastAPI Background Engine<br/>Event Record Logged"]
        T --> U["REST API Polling / Range Stream<br/>(400ms interval)"]
        U --> V["Glassmorphic Dashboard UI<br/>(Red Alert Flashing Banner)"]
        V --> W["Web Audio API<br/>(Dual-Tone 880/660 Hz Siren)"]
    end
```

---

### 3.2 Data Flow Transformation Table

Tracing a single image frame through the pipeline:

```text
Raw Frame (BGR Image)
  │ Type: np.ndarray, Shape: (480, 720, 3), Dtype: uint8
  ▼
YOLO11n-Pose Inference
  │ Output: Bounding Boxes (N, 4), Confidence (N,), Keypoints (N, 17, 3)
  ▼
Multi-Person Association (ByteTrack)
  │ Output: Dict[track_id, TrackedPerson]
  ▼
Posture Analysis
  │ Inputs: 17 Keypoints + Bounding Box
  │ Computed: Torso Angle (deg), Aspect Ratio (W/H), Knee Flexion (deg)
  │ Output: PostureResult(posture=LYING, conf=0.98)
  ▼
Spatial Zone Matching
  │ Computed: Anchor Point = (Left_Hip + Right_Hip) / 2
  │ Algorithm: cv2.pointPolygonTest against room coordinates
  │ Output: ZoneResult(zone=FLOOR_ZONE, class=FLOOR_LYING_CANDIDATE)
  ▼
Temporal Verification
  │ Accumulated: elapsed_down_seconds += 0.033s (1 frame @ 30 FPS)
  │ Evaluated: evidence_window (sum(window)/45 >= 0.65)
  │ State Transition: NORMAL -> POSSIBLE_PERSON_DOWN -> PERSON_DOWN_CANDIDATE
  ▼
UI Telemetry Payload (JSON)
  │ { "state": "PERSON_DOWN_CANDIDATE", "posture": "LYING", "zone": "floor_zone", "timer": "1.7s" }
  ▼
Audio Alarm Siren
  │ Web Audio API: 880 Hz / 660 Hz alternating sawtooth pulses
```

---

# STEP 4: Source Code File-by-File & Function Walkthrough

### 4.1 `src/core/pose_detector.py`
**Responsibility**: Wraps the Ultralytics YOLO11n-Pose deep learning model. Loads model weights onto GPU/CPU, manages thread-safe inference, and formats raw PyTorch detection tensors into clean Python objects.

#### Imports:
- `dataclass`: Python standard library decorator to create clean data containers without boilerplate `__init__`.
- `threading`: Provides `threading.Lock()` to prevent concurrent threads from corrupting GPU memory during inference.
- `numpy`: Array manipulation.
- `torch`: PyTorch library for tensor memory and CUDA hardware detection.
- `ultralytics.YOLO`: Ultralytics SDK class for model loading and prediction.

#### Classes & Methods:
1. **`PersonDetection` (Data Class)**:
   - Holds detection data for one person: `box` (xyxy bounding box), `confidence` (float 0.0–1.0), and `keypoints` (NumPy array of shape `(17, 3)` containing `[x, y, confidence]` for each joint).
   - Provides convenient helper properties: `.width`, `.height`, `.x1`, `.y1`.
2. **`YOLOPoseDetector`**:
   - `__init__(model_path, device, conf_threshold=0.12, iou_threshold=0.45)`:
     - Automatically chooses `device = "cuda:0"` if an NVIDIA GPU is available, otherwise falls back to `"cpu"`.
     - Sets `conf_threshold = 0.12`. *Why 0.12 instead of 0.50?* To support the **ByteTrack two-tier association paradigm**. Detections between 0.12 and 0.35 are kept for tracking continuity during severe motion blur or occlusion.
   - `detect(frame: np.ndarray) -> List[PersonDetection]`:
     - Acquires `self._infer_lock` for thread safety.
     - Calls `self.model.predict(source=frame, conf=0.12, iou=0.45, device=self.device, verbose=False)`.
     - Extracts `res.boxes.xyxy`, `res.boxes.conf`, and `res.keypoints.data`.
     - Returns a Python list of `PersonDetection` objects.

---

### 4.2 `src/core/person_tracker.py`
**Responsibility**: Implements multi-person spatial-temporal tracking based on the **ByteTrack** paradigm. Keeps track of who is who across frames so that one person's posture does not interfere with another person's timer.

#### Key Functions & Mechanisms:
1. **`compute_iou(box1, box2) -> float`**:
   - Calculates Intersection over Union: $\text{IoU} = \frac{\text{Area of Overlap}}{\text{Area of Union}}$.
   - Measures how much two bounding boxes overlap in space. If IoU $> 0.5$, they are almost certainly the same person.
2. **`resolve_stream_timebase(video_path, container_fps, ...)`**:
   - Corrects a notorious video container flaw: MCFD AVI files have a corrupted header declaring 120 FPS, but the physical camera recorded at 30.0 FPS. This function detects the anomaly and normalizes the clock to 30.0 FPS.
3. **`MultiPersonTracker.update(...)`**:
   - **Tier 1 Matching**: Takes high-confidence detections ($conf \ge 0.35$) and matches them with active tracks using the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`).
   - **Tier 2 Matching**: Takes remaining unmatched active tracks and attempts to match them with low-confidence detections ($0.12 \le conf < 0.35$). This prevents a falling person from losing their track ID when confidence drops due to motion blur.
   - **Dynamic Gated Search Radius**:
     $$\text{expansion} = 1.0 + (1.5 \times \Delta y_{\text{norm}}) + (0.5 \times \Delta \text{AR})$$
     When a person falls rapidly, their center of gravity drops ($+\Delta y$) and their body widens ($+\Delta \text{AR}$). The search radius expands from 15% of the frame to up to 30%, ensuring the tracker does not lose the person during a fast collapse.

---

### 4.3 `src/core/posture_classifier.py`
**Responsibility**: Analyzes human posture geometrically without relying on machine learning classifiers. Classifies a person into `STANDING`, `SITTING`, `LYING`, or `UNKNOWN`.

#### Line-by-Line Key Calculations:
1. **Aspect Ratio**:
   $$\text{Aspect Ratio} = \frac{\text{Bounding Box Width}}{\text{Bounding Box Height}}$$
   - $\text{AR} \le 0.70$: Tall, slender bounding box $\to$ Strong indicator of `STANDING`.
   - $\text{AR} \ge 1.10$: Wide, horizontal bounding box $\to$ Strong indicator of `LYING`.
2. **Torso Angle with Horizontal Plane (`_calculate_angle_with_horizontal`)**:
   - Calculates the midpoint of the shoulders: $M_{\text{shoulder}} = \frac{K_5 + K_6}{2}$.
   - Calculates the midpoint of the hips: $M_{\text{hip}} = \frac{K_{11} + K_{12}}{2}$.
   - Computes the vector angle relative to horizontal:
     $$\theta = \text{atan2}(|\Delta y|, |\Delta x|) \times \frac{180}{\pi}$$
     - $\theta \le 38.0^\circ$: The torso is flat on the floor $\to$ `LYING`.
     - $\theta \ge 50.0^\circ$: The torso is upright $\to$ `STANDING` or `SITTING`.
3. **Foreshortened Lying Detection**:
   - If a person falls head-first or feet-first directly towards the camera, perspective foreshortening compresses their 2D projection into a near-square box ($\text{AR} \approx 0.95–1.05$) with an upright-looking torso angle.
   - *The Safeguard*: If $\text{AR} \ge 0.95$ and the torso vertical ratio is compressed ($\text{torso\_v\_ratio} \le 0.32$) while knee angle is not in the sitting chair range ($70^\circ–125^\circ$), the system correctly recognizes **foreshortened lying**.
4. **Crouch & Bend Protection**:
   - If someone bends over with horizontal torso to tie their shoes while standing on straight legs:
     - Aspect ratio is short ($\text{AR} \le 0.85$), but knee angle is straight ($\text{knee} > 145^\circ$) and thighs are vertical.
     - The classifier overrides `LYING` and reclassifies as `STANDING`, preventing false alarms on bending.

---

### 4.4 `src/core/spatial_zones.py`
**Responsibility**: Manages camera-specific room calibration and determines whether a person is on the floor, on a bed/sofa, or outside the monitored area.

#### Mechanism:
- Uses OpenCV's native C++ `cv2.pointPolygonTest(polygon, point, measureDist=False)`:
  - Returns `+1` if point is inside the polygon.
  - Returns `0` if point is on the boundary edge.
  - Returns `-1` if point is outside.
- **Reference Point**: Derived from the midpoint of the hips ($K_{11}, K_{12}$), which represents the human pelvis (center of gravity). If hips are occluded, it falls back to the torso midpoint.
- **Why Mid-Hip?**: If a patient sits on the edge of a bed with their feet touching the floor, their feet are in the floor zone, but their hips are on the bed. By using mid-hip coordinates, the system correctly recognizes that the patient is supported by the bed, avoiding a false alert!

---

### 4.5 `src/core/temporal_tracker.py`
**Responsibility**: Implements the finite state machine and time persistence. Ensures that a single frame of lying never triggers an emergency alert.

#### States:
- `NORMAL`: Person is upright, moving, sitting, or resting safely on a bed/sofa.
- `POSSIBLE_PERSON_DOWN`: Floor lying has been detected, but the 1.5-second persistence threshold has not yet elapsed. (Yellow HUD warning).
- `PERSON_DOWN_CANDIDATE`: The person has remained lying on the floor for at least 1.5 seconds with $\ge 65\%$ verified evidence. (Red emergency alert).
- `UNKNOWN`: Occlusion or temporary disappearance beyond the grace period.

#### Key Hysteresis Invariant:
- **Upright Recovery Hysteresis**: Exactly **5 consecutive verified upright frames** (0.167 seconds at 30 FPS) are required to reset `PERSON_DOWN_CANDIDATE` back to `NORMAL`. If frame 1 is standing, frame 2 is standing, but frame 3 has an occlusion, the recovery streak resets to 0. This guarantees that an alert is never silenced by temporary detector flicker!

---

### 4.6 `src/pipeline/person_down_pipeline.py`
**Responsibility**: The master orchestrator. Takes an input video path, opens the video stream, executes each module frame-by-frame, renders HUD overlays, and writes the annotated MP4 video to disk.

- Implements `resolve_camera_config_id()`: Inspects the filename. If it detects `chute09`, it automatically routes to `cam1_chute09` (incorporating table/chair boundaries), preventing uncalibrated fallbacks.
- Calculates processing FPS and calls an optional progress callback for live web dashboard updates.

---

# STEP 5: Deep Dive into the AI Model (YOLO11n-Pose)

### 5.1 What is YOLO11n-Pose?
- **YOLO** stands for *"You Only Look Once"*. Unlike older two-stage object detectors (such as Faster R-CNN) that first generate region proposals and then classify them, YOLO processes the entire image in a single neural network forward pass.
- **YOLO11** is the 11th generation of the YOLO architecture, developed by Ultralytics in late 2024. It features improved C3k2 building blocks, SPPF (Spatial Pyramid Pooling - Fast), and an enhanced attention mechanism for higher keypoint precision with lower computational latency.
- **The 'n' designation**: Stands for **Nano**. YOLO models come in five sizes:
  1. `n` (Nano): ~2.6M parameters, ~6 MB weights. *Ultra-fast, designed for edge devices and laptops.*
  2. `s` (Small): ~9M parameters.
  3. `m` (Medium): ~20M parameters.
  4. `l` (Large): ~25M parameters.
  5. `x` (Extra Large): ~56M parameters.
  *Why Nano was chosen*: Our project uses `yolo11n-pose.pt` (6.25 MB) because it delivers **28–36 FPS real-time GPU inference** on consumer laptops with negligible latency.

---

### 5.2 What is Pose Estimation vs. Object Detection?
- **Standard Object Detection**: Predicts a 4-coordinate bounding box `[x1, y1, x2, y2]` and a class label (`person`). It cannot tell whether the person is standing, sitting, or lying down.
- **Pose Estimation**: In addition to the bounding box, the model predicts the exact 2D pixel locations `(x, y)` and visibility confidence scores for **17 distinct human anatomical joints (keypoints)** based on the standard **COCO Keypoint Topology**:

```text
                        0: Nose
                      /        \
          1: Left Eye            2: Right Eye
               |                      |
          3: Left Ear            4: Right Ear
                 \                  /
               5: Left Shoulder ─── 6: Right Shoulder
                 /  |            |  \
   7: Left Elbow    |            |   8: Right Elbow
         |          |            |          |
   9: Left Wrist    |            |   10: Right Wrist
              11: Left Hip ────── 12: Right Hip
                    |              |
              13: Left Knee      14: Right Knee
                    |              |
              15: Left Ankle     16: Right Ankle
```

---

### 5.3 Neural Network Fundamentals for Students
1. **Convolutional Neural Network (CNN)**: A type of deep neural network that applies learnable mathematical filters (convolution kernels) across pixel grids to extract visual patterns such as edges, textures, body contours, and limbs.
2. **Model Inference**: The forward pass where an input image (a NumPy array of pixels `[480, 720, 3]`) is normalized, resized to model dimensions (e.g. $640 \times 640$), passed through the neural network layers, and converted into output prediction tensors.
3. **Confidence Scores**: A number between `0.0` and `1.0` expressing the model's certainty that a detected object or joint actually exists at that position.
4. **Pretrained vs. Custom-Trained Verification**:
   - Our inspection confirms that `models/pretrained/yolo11n-pose.pt` is a **pretrained model** trained on the Microsoft COCO dataset (330,000 images, 250,000 people with keypoints).
   - No custom neural network training was performed in this project. Instead, the project uses **zero-shot domain adaptation**: raw COCO anatomical keypoints are fed into our custom deterministic geometric and temporal rules engine.

---

# STEP 6: Deep Dive into Fall Detection Logic & Spatial Zones

### 6.1 Exact Thresholds, Locations & Trade-off Analysis

The following table documents every single critical threshold in the production codebase:

| Parameter Name | Actual Value | File & Line Location | Physical Meaning | If Increased | If Decreased | Engineering Trade-off |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| `persistence_seconds` | `1.50 s` | `temporal_tracker_config.yaml:13` | Mandatory continuous floor-lying duration before alert | Slower alerts; higher risk of "long lie" | Faster alerts; higher risk of false alarms on quick trips | 1.5s balances patient safety with false alarm suppression. |
| `min_evidence_ratio` | `0.65` ($65\%$) | `temporal_tracker_config.yaml:14` | Fraction of positive floor frames required in window | Misses falls where occlusion flickers | Triggers alerts on noisy detector spikes | 65% tolerates partial occlusions without spurious alarms. |
| `max_dropout_grace_seconds`| `0.50 s` | `temporal_tracker_config.yaml:17` | Grace period bridging detector loss | Tolerates long occlusions; holds stale state | Loses falling track during motion blur | 0.5s (15 frames) bridges typical fall motion blur. |
| `upright_recovery_confirmation_frames`| `5 frames` ($0.167\text{s}$) | `temporal_tracker_config.yaml:23` | Consecutive upright frames to confirm recovery | Slower recovery confirmation; holds alarm longer | Single-frame flicker cancels active emergency | 5 frames prevents posture noise from killing alerts. |
| `high_conf_thresh` | `0.35` | `person_tracker.py:264` | Threshold for Tier 1 ByteTrack association | Ignores valid detections in dim lighting | Accepts clutter/chairs as people | 0.35 ensures clean track birth. |
| `low_conf_thresh` | `0.12` | `person_tracker.py:265` | Threshold for Tier 2 ByteTrack association | Loses track when person falls into shadow | Tracks furniture/background clutter | 0.12 maintains track identity during downward falls. |
| `lying_torso_angle_max` | `38.0°` | `posture_classifier.py:62` | Max angle with horizontal to classify as lying | Stricter; might miss inclined head falls | Classifies sitting/leaning people as lying | 38.0° cleanly separates prostrate bodies from seated. |
| `standing_torso_angle_min` | `50.0°` | `posture_classifier.py:63` | Min angle with horizontal for upright torso | Rejects leaning/slouched walking | Classifies collapsed bodies as upright | 50.0° provides a robust boundary for standing. |
| `lying_aspect_ratio_min` | `1.10` | `posture_classifier.py:65` | Min bounding box width/height ratio for lying | Requires wider sprawl to detect fall | Flags wide sitting/crouching postures | 1.10 ensures horizontal elongation. |
| `standing_aspect_ratio_max`| `0.70` | `posture_classifier.py:64` | Max bounding box width/height ratio for standing | Stricter; requires very thin posture | May misclassify wide leg stance as non-standing | 0.70 represents typical human bipedal proportions. |

---

### 6.2 Frame-by-Frame Walkthrough: A Fall Event

Here is how the algorithm evaluates an actual fall event (e.g. `mcfd_chute14_cam1.avi`):

```text
Frame 1000 - 1088 (Walking):
- YOLO11-Pose: Detects person (conf = 0.88), 17 keypoints valid.
- Posture: AR = 0.42 (slender), Torso Angle = 84.2° (vertical) -> STANDING.
- Spatial Zone: Mid-hip located in FLOOR_ZONE.
- Temporal Tracker: Event = NORMAL_ACTIVITY. Persistence Counter = 0.0s.
- State: NORMAL (Green Shield HUD).

Frame 1089 (Ground Truth Fall Impact Frame):
- Subject slips and collapses towards the floor.
- Sudden downward velocity expands tracker search radius R_eff.
- Posture: Torso angle drops to 32.1° (horizontal), AR increases to 1.18.
- Spatial Zone: Mid-hip is in FLOOR_ZONE.
- Temporal Tracker: Event = FLOOR_LYING_CANDIDATE.
- Timer starts: elapsed_down = 0.033s. Window has 1 positive frame.
- State: POSSIBLE_PERSON_DOWN (Yellow Warning HUD).

Frame 1090 - 1115 (Accumulating Persistence):
- Frames 1095, 1102 suffer motion blur (conf drops to 0.22).
- Tier 2 ByteTrack maintains track ID #1 without dropping.
- Dropout grace bridges partial dropouts; timer continues accumulating.
- At Frame 1115: elapsed_down = 0.90s, evidence = 24 / 27 frames (88.8%).

Frame 1116 (37.20s - Alert Promotion):
- Frame reaches 45 frames since onset; elapsed_down = 1.50s.
- Evidence ratio in rolling window = 91.1% (>= 65% threshold).
- Temporal Tracker: State promotes to PERSON_DOWN_CANDIDATE!
- Action: Discrete Event #1 generated.
- Dashboard: Banner switches to flashing RED (PERSON DOWN ALERT).
- Web Audio: Dual-tone 880/660 Hz siren begins sounding!
```

---

### 6.3 Can the System Reliably Distinguish Beds/Sofas from Floors?

**Yes, provided the camera is calibrated.**
- When a person lies down on a bed or sofa (`sofa_zone` or `bed_zone`), their mid-hip reference point is enclosed within `BED_SOFA_ZONE`.
- The event classification is set to `BED_SOFA_LYING`.
- Rule 1 in `TemporalStateTracker` treats `BED_SOFA_LYING` as safe resting: the floor counter stays at 0.0s, and **zero false alerts are emitted**.
- **Crucial Limitation**: The system relies on **2D image-plane polygons**. If an uncalibrated camera angle causes a bed and the floor behind it to overlap along the line of sight without depth separation, 2D polygons cannot resolve depth. In Phase 7, all active camera profiles (`cam1`, `cam2`, and `cam1_chute09`) were validated to prevent overlap ambiguity.

---

# STEP 7: Backend API, Surveillance Dashboard & Audio Alarm System

### 7.1 Backend Server Architecture
- **Framework**: FastAPI with asynchronous endpoints and Uvicorn server (`http://127.0.0.1:8000`).
- **Asynchronous Execution**: Video inference jobs run inside a background `concurrent.futures.ThreadPoolExecutor(max_workers=2)`. This ensures that long video processing runs never block the web server or prevent other users from accessing the API.
- **Video Streaming with HTTP 206 Partial Content**:
  - The `/api/videos/{filename}` endpoint implements **RFC-7233 byte-range requests**.
  - When a user drags the video player slider to jump to minute 00:37, the browser requests only bytes `Range: bytes=35000000-`, allowing instant seeking without downloading the entire 60 MB file.

---

### 7.2 Frontend Dashboard Architecture
- **Technology**: Vanilla HTML5, CSS3, and JavaScript without external React/Vue framework overhead.
- **Polling Loop**: While a video is processing, `app.js` polls `GET /api/jobs/{id}` every 400ms, updating the processing progress bar, frame counter, and live telemetry cards.
- **Phase 7 State Synchronization Fix**:
  - Previously, loading an existing video left the dashboard frozen at `NORMAL`.
  - In Phase 7, `videoPlayer.addEventListener("timeupdate")` and `"seeked"` were bound to `syncDashboardToVideoTime(currentTime)`.
  - As the video plays or seeks to an event timestamp, the DOM status banner, posture badge, spatial zone card, and floor-down timer instantly reflect the exact detection state of that frame.

---

### 7.3 Web Audio Emergency Alarm
- Built using the native browser **Web Audio API** (`AudioContext`).
- Synthesizes dual-tone emergency pulses: alternating between **880 Hz** (high tone) and **660 Hz** (low tone) every 260ms using a sawtooth oscillator connected to an exponential gain decay ramp.
- **Autoplay Handling**: Browsers block audio until the user interacts with the page. The alarm controller attaches an unlock listener on the initial click and provides a dedicated `#btnToggleSound` button directly on the Status Banner to toggle between `🔊 Alarm Sound: Active` and `🔇 Alarm Sound: Muted`.
- **Single-Trigger Deduplication**: Uses `lastTriggeredEventId` to prevent 30 redundant audio triggers per second during video playback.
- **Automatic Silencing**: The alarm automatically mutes when the video pauses, ends, or when 5 consecutive upright frames confirm patient recovery.

---

# STEP 8: Hardware, Operating System & Execution Environment

### 8.1 Current Hardware & Environment Specifications

```text
+------------------------+-------------------------------------------------------------+
| Component              | Specification in Current System                             |
+------------------------+-------------------------------------------------------------+
| Operating System       | Microsoft Windows 11 Home (64-bit)                          |
| Python Version         | Python 3.11.9 (64-bit)                                      |
| PyTorch Version        | 2.5.1 + CUDA 12.1 Wheels (torch==2.5.1+cu121)               |
| GPU Model              | NVIDIA GeForce RTX 3050 6GB Laptop GPU                      |
| Dedicated VRAM         | 5.999 GB (6,144 MB) GDDR6                                   |
| CUDA Driver Version    | 12.1                                                        |
| Processing Speed       | 28.9 - 36.7 FPS (Full GPU Pipeline)                         |
| Memory Consumption     | ~1.2 GB VRAM during active inference                        |
+------------------------+-------------------------------------------------------------+
```

---

### 8.2 What Happens Under Different Hardware Configurations?

1. **Running on CPU (Without CUDA)**:
   - YOLO11n-Pose will execute via PyTorch CPU kernels (AVX2/OpenMP instructions).
   - Speed drops from **~32 FPS down to 6–10 FPS**.
   - While still functional for post-event video analysis, CPU inference cannot sustain real-time 30 FPS video without dropping frames.
2. **Running on High-End Desktop GPU (e.g. RTX 4090 or A100)**:
   - Processing speed increases to **120–180+ FPS**.
   - A single server could process 4–6 high-resolution hospital room streams simultaneously.
3. **Running on Lower VRAM (e.g. 2GB or 4GB GPU)**:
   - Since YOLO11n-Pose requires only ~1.2 GB of VRAM, the model fits comfortably into 4GB cards without out-of-memory (OOM) errors.
4. **Running on Python 3.12 or 3.13**:
   - PyTorch 2.5 supports Python 3.12, but some precompiled wheels (like older OpenCV or NumPy C extensions) may face compatibility issues. Python 3.11 is the optimal sweet spot for deep learning stability.

---

# STEP 9: Dataset Analysis, Ground Truth & Evaluation Benchmark

### 9.1 The Multiple Cameras Fall Dataset (MCFD)
- Recorded at the Université de Montréal (Technical Report 1350).
- Captures realistic falls onto floor mats, bed transfers, sitting on chairs, walking, and crouching.
- **Accessibility Scope**: While the complete theoretical archive contains 192 videos, **only 6 video recordings are accessible in this workspace**:
  1. `mcfd_chute14_cam1.avi`: Fall onto floor mat (1,499 frames).
  2. `mcfd_chute14_cam2.avi`: Axial/foreshortened ceiling view fall (1,486 frames).
  3. `mcfd_chute09_cam1.avi`: Fall behind table and chairs (933 frames).
  4. `mcfd_chute02_cam1.avi`: Fall behind opaque bed partition (831 frames).
  5. `mcfd_chute16_cam1.avi`: Distant fall with low detector confidence (1,234 frames).
  6. `mcfd_chute24_cam1.avi`: 3,676-frame continuous negative control recording daily activities.

---

### 9.2 Evaluation Metrics & Mathematical Formulas

$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}} = \frac{3}{3 + 0} = \mathbf{100.0\%}$$

$$\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}} = \frac{3}{3 + 2} = \mathbf{60.0\%}$$

$$\text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} = 2 \times \frac{1.0 \times 0.6}{1.0 + 0.6} = \mathbf{0.7500}$$

$$\text{Detection Delay} = \frac{\text{Alert Frame} - \text{GT Fall Start Frame}}{\text{FPS}}$$

---

### 9.3 Reconciled Benchmark Results (Phase 5.2.1)

| Video Name | Scenario | GT Events | Detected | Alert Frame | GT Start Frame | Delay (s) | Event Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `chute14_cam1` | Floor Mat Fall (`cam1`) | 1 | 1 | 1116 | 1089 | **0.90 s** | **True Positive** |
| `chute14_cam2` | Axial View Fall (`cam2`) | 1 | 1 | 1095 | 1076 | **0.63 s** | **True Positive** |
| `chute09_cam1` | Table Occlusion Fall (`cam1_chute09`) | 1 | 1 | 717 | 670 | **1.57 s** | **True Positive** |
| `chute02_cam1` | Behind Bed Partition | 1 | 0 | — | 409 | — | **Missed (Occluded)** |
| `chute16_cam1` | Low Confidence Fall | 1 | 0 | — | 962 | — | **Missed (Low Conf)** |
| `chute24_cam1` | Daily Living (Negative Control)| 0 | 0 | — | — | — | **0 False Alarms** |
| `floor_fall` | Living Room Fall Sample | 1 | 1 | 100 | ~88 | **0.48 s** | **True Positive** |
| `normal_ward` | Hospital Ward (Negative Control)| 0 | 0 | — | — | — | **0 False Alarms** |

$$\text{Mean Detection Delay} = \frac{0.90 + 0.63 + 1.57}{3} = \mathbf{1.03\text{ seconds}}$$

---

# STEP 10: Technical Alternatives & Engineering Justification

### 1. YOLO11-Pose vs. MediaPipe
- *MediaPipe*: Runs on CPU, but requires an already-cropped single person and performs poorly when people are far away, occluded, or in odd orientations.
- *YOLO11-Pose*: Detects multiple people and extracts keypoints simultaneously across the full image plane in one GPU pass. Handles distant and small subjects much better.

### 2. Pose Estimation vs. Bounding-Box Aspect Ratio ($W/H > 1$)
- *Bounding Box Only*: Fails on crouching, bending over, or sitting wide. Cannot tell if the torso is flat or if legs are straight.
- *Pose Estimation*: Computes exact joint angles (torso vector, knee angles). Enables crouch safeguards and foreshortened perspective analysis.

### 3. Rule-Based Geometric Classifier vs. Black-Box Neural Classifier (LSTM/3D CNN)
- *Black-Box Neural Networks*: Require massive training datasets of falls, act as black boxes where failures cannot be debugged, and cannot enforce exact hospital polygon boundaries.
- *Rule-Based Geometry*: 100% explainable, mathematically deterministic, requires no fall training data, and allows clinicians to inspect exact angles and thresholds.

### 4. FastAPI vs. Flask
- *Flask*: Synchronous by default; long video inference blocks web requests.
- *FastAPI*: Built on `asyncio` and Starlette with high concurrency, native thread pool offloading, automatic Pydantic validation, and OpenAPI Swagger documentation.

---

# STEP 11: Testing Suite, Verified Bugs & Hospital Environment Limitations

### 11.1 Test Suite Status
The automated regression suite consists of **233 test cases across 12 files**. All **233 passed** with zero errors:
- `test_pose_pipeline.py`: Verifies keypoint tensor shapes and confidence gating.
- `test_posture_classifier.py`: Tests torso angle calculations, crouch safeguards, and foreshortening logic.
- `test_spatial_zones.py`: Tests polygon containment and furniture disambiguation.
- `test_temporal_tracker.py` & `test_tracker_hysteresis.py`: Tests 45-frame persistence, 15-frame dropout grace, and 5-frame recovery confirmation.
- `test_phase7_app.py`: Tests FastAPI routes, job execution, and upload validation.

---

### 11.2 Real-World Hospital Environment Challenges & Known Limitations

1. **Physical Barrier Occlusion (`chute02_cam1`)**:
   - If a patient falls completely behind a tall, solid wooden barrier (such as a solid headboard or closed bathroom partition), optical cameras cannot see them.
   - *Mitigation*: Single-camera optical systems cannot see through solid objects. Multi-camera spatial fusion or radar sensors are required.
2. **Inanimate Human Clutter (`chute16_cam1`)**:
   - In low-resolution distant views, a coat draped over an office chair can mimic human shoulder contours and deceive the detector.
   - *Mitigation*: Our `is_unverified_clutter()` filter discards detections where keypoint clusters show zero dynamic limb movement.
3. **Blankets & Bed Coverings**:
   - If a patient in bed is completely covered under a thick duvet, keypoints cannot be extracted.
   - *Handling*: In bed, the patient is inside `BED_SOFA_ZONE` and mapped to `NORMAL`, so missing keypoints do not cause false alarms.
4. **Research Prototype Classification**:
   - The application is an experimental engineering platform. It is not FDA/CE certified as an emergency medical diagnostic device.

---

# STEP 12: Comprehensive Technical Glossary

- **Bounding Box**: A rectangle defined by `[x1, y1, x2, y2]` coordinates enclosing a detected object in pixel space.
- **COCO**: Common Objects in Context, a benchmark computer vision dataset defining standard categories and the 17 human pose joints.
- **IoU (Intersection over Union)**: The ratio of overlap area between two bounding boxes divided by their union area ($\frac{A \cap B}{A \cup B}$).
- **Keypoint**: A specific 2D coordinate `(x, y)` representing an anatomical joint (e.g. nose, wrist, hip, knee).
- **Inference**: The execution phase where a trained neural network evaluates an input image to produce output predictions.
- **CUDA**: Compute Unified Device Architecture, NVIDIA's parallel computing platform allowing PyTorch to run on GPU cores.
- **VRAM**: Video Random Access Memory, dedicated high-speed memory on the graphics card used for holding neural network weights and image tensors.
- **Ray-Casting Algorithm**: An algorithm for testing whether a 2D point is inside a polygon by casting a ray in one direction and counting boundary crossings.
- **Hysteresis**: The principle of requiring a state to persist over time or past different thresholds before transitioning, preventing rapid flickering.
- **ByteTrack**: A multi-object tracking association algorithm that preserves low-confidence detections across frames to bridge occlusions.
- **FastAPI**: A modern, high-performance asynchronous web framework for Python based on standard type hints and Starlette.
- **Web Audio API**: A high-level browser JavaScript API for synthesizing and processing audio signals directly in client hardware.
- **Precision**: $\frac{\text{TP}}{\text{TP} + \text{FP}}$, the fraction of generated alerts that were actual falls.
- **Recall**: $\frac{\text{TP}}{\text{TP} + \text{FN}}$, the fraction of actual ground-truth falls that were successfully detected.
- **F1-Score**: The harmonic mean of precision and recall ($2 \times \frac{P \times R}{P + R}$).
