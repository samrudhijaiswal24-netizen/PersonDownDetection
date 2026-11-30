#!/usr/bin/env python3
"""
Generates the System_Architecture.png diagram for Phase 6 Final Documentation.
Uses matplotlib to produce a publication-quality diagram of the end-to-end pipeline.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "docs" / "final_submission"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = OUTPUT_DIR / "System_Architecture.png"

def create_diagram():
    fig, ax = plt.subplots(figsize=(18, 11), dpi=300)
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 11)
    ax.axis("off")

    # Background color
    fig.patch.set_facecolor("#0F172A") # Deep slate navy
    ax.set_facecolor("#0F172A")

    # Title & Subtitle
    ax.text(9, 10.4, "PERSON DOWN DETECTION SYSTEM — END-TO-END SYSTEM ARCHITECTURE",
            ha="center", va="center", fontsize=18, fontweight="bold", color="#F8FAFC", family="sans-serif")
    ax.text(9, 9.95, "Real-Time Computer Vision, Spatial Zone Calibration & Temporal Verification Pipeline",
            ha="center", va="center", fontsize=12, color="#94A3B8", family="sans-serif")

    # Pipeline Stages Definition
    stages = [
        {
            "num": "01",
            "title": "Video Ingestion",
            "box_color": "#1E293B",
            "border_color": "#38BDF8",
            "x": 0.6, "y": 5.4, "w": 3.6, "h": 3.8,
            "badge": "INGESTION & DECODING",
            "badge_color": "#0284C7",
            "items": [
                "• Source Inputs: MP4, AVI, MOV, WEBM",
                "• Live Upload or Discovery Library",
                "• Frame Extraction (Decoded BGR)",
                "• Nominal 30.0 FPS Clock Rate",
                "• OpenCV Container Validation"
            ]
        },
        {
            "num": "02",
            "title": "YOLO11-Pose Detection",
            "box_color": "#1E293B",
            "border_color": "#818CF8",
            "x": 4.8, "y": 5.4, "w": 3.8, "h": 3.8,
            "badge": "FEATURE EXTRACTION",
            "badge_color": "#4F46E5",
            "items": [
                "• Pretrained yolo11n-pose.pt (COCO)",
                "• 17 Anatomical Keypoints (x, y, conf)",
                "• Primary Confidence Cutoff: 0.50",
                "• Multi-Person Bounding Box Output",
                "• GPU CUDA Accelerated (~30+ FPS)"
            ]
        },
        {
            "num": "03",
            "title": "Tracking & Association",
            "box_color": "#1E293B",
            "border_color": "#A855F7",
            "x": 9.2, "y": 5.4, "w": 3.8, "h": 3.8,
            "badge": "MULTI-PERSON TRACKING",
            "badge_color": "#9333EA",
            "items": [
                "• MultiPersonTracker Engine",
                "• Spatial Bounding Box IoU Matching",
                "• Independent Track IDs (Track #1..N)",
                "• Max Distance Grace Memory",
                "• Zero Cross-Track Contamination"
            ]
        },
        {
            "num": "04",
            "title": "Posture Classification",
            "box_color": "#1E293B",
            "border_color": "#EC4899",
            "x": 13.6, "y": 5.4, "w": 3.8, "h": 3.8,
            "badge": "GEOMETRIC REASONING",
            "badge_color": "#DB2777",
            "items": [
                "• 2D Torso Angle & Aspect Ratio (W/H)",
                "• Foreshortened Lying Enhancement",
                "• Knee & Thigh Angle Verification",
                "• Crouch / Straight-Leg Safeguards",
                "• 5-Frame Rolling Posture Smoother"
            ]
        },
        {
            "num": "05",
            "title": "Spatial Zone Disambiguation",
            "box_color": "#1E293B",
            "border_color": "#10B981",
            "x": 13.6, "y": 0.8, "w": 3.8, "h": 3.8,
            "badge": "CONTEXT FILTERING",
            "badge_color": "#059669",
            "items": [
                "• Camera-Calibrated Zone Polygons",
                "• BED_SOFA_ZONE (Safe Resting: Normal)",
                "• FLOOR_ZONE (Fall Emergency Target)",
                "• OUTSIDE_ZONE (Safe / Ignored)",
                "• Pelvic / Mid-Torso Ray Casting"
            ]
        },
        {
            "num": "06",
            "title": "Temporal State Tracking",
            "box_color": "#1E293B",
            "border_color": "#F59E0B",
            "x": 9.2, "y": 0.8, "w": 3.8, "h": 3.8,
            "badge": "HYSTERESIS VERIFICATION",
            "badge_color": "#D97706",
            "items": [
                "• 4-State Machine: NORMAL -> CANDIDATE",
                "• 45 Frames (1.5s) Persistence Threshold",
                "• 65% Minimum Down Evidence Ratio",
                "• 15 Frames (0.5s) Dropout Grace Memory",
                "• Verified Upright Recovery (5 Frames / 0.17s)"
            ]
        },
        {
            "num": "07",
            "title": "Fall Alert & Event Engine",
            "box_color": "#1E293B",
            "border_color": "#EF4444",
            "x": 4.8, "y": 0.8, "w": 3.8, "h": 3.8,
            "badge": "ALERT PROMOTION",
            "badge_color": "#DC2626",
            "items": [
                "• FALL_CONFIRMED Alert Promotion",
                "• Audio/Visual Emergency Siren Flag",
                "• Duplicate Alert Event Suppression",
                "• Start, Trigger & End Frame Bounds",
                "• Zero Spurious Alarms Verified"
            ]
        },
        {
            "num": "08",
            "title": "Dashboard & API Delivery",
            "box_color": "#1E293B",
            "border_color": "#38BDF8",
            "x": 0.6, "y": 0.8, "w": 3.6, "h": 3.8,
            "badge": "PRESENTATION LAYER",
            "badge_color": "#0284C7",
            "items": [
                "• FastAPI REST Server & Background Tasks",
                "• Multi-Page Glassmorphic UI (HTML/JS)",
                "• Live Telemetry HUD & Status Badges",
                "• HTML5 Annotated Video Streaming",
                "• CSV Timeline & JSON Report Downloads"
            ]
        }
    ]

    for s in stages:
        # Main card box
        rect = patches.FancyBboxPatch(
            (s["x"], s["y"]), s["w"], s["h"],
            boxstyle="round,pad=0.15,rounding_size=0.25",
            facecolor=s["box_color"],
            edgecolor=s["border_color"],
            linewidth=2.0,
            alpha=0.95
        )
        ax.add_patch(rect)

        # Stage number badge
        badge_rect = patches.FancyBboxPatch(
            (s["x"] + 0.2, s["y"] + s["h"] - 0.55), 0.7, 0.4,
            boxstyle="round,pad=0.08,rounding_size=0.1",
            facecolor=s["border_color"],
            edgecolor="none"
        )
        ax.add_patch(badge_rect)
        ax.text(s["x"] + 0.55, s["y"] + s["h"] - 0.35, s["num"],
                ha="center", va="center", fontsize=10, fontweight="bold", color="#0F172A")

        # Stage title
        ax.text(s["x"] + 1.05, s["y"] + s["h"] - 0.35, s["title"],
                ha="left", va="center", fontsize=11, fontweight="bold", color="#F1F5F9")

        # Category sub-badge
        cat_rect = patches.FancyBboxPatch(
            (s["x"] + 0.2, s["y"] + s["h"] - 0.95), s["w"] - 0.4, 0.28,
            boxstyle="round,pad=0.05,rounding_size=0.08",
            facecolor=s["badge_color"],
            edgecolor="none",
            alpha=0.6
        )
        ax.add_patch(cat_rect)
        ax.text(s["x"] + s["w"]/2, s["y"] + s["h"] - 0.81, s["badge"],
                ha="center", va="center", fontsize=8, fontweight="bold", color="#FFFFFF")

        # Bullet items
        for i, item in enumerate(s["items"]):
            ax.text(s["x"] + 0.25, s["y"] + s["h"] - 1.35 - (i * 0.48), item,
                    ha="left", va="center", fontsize=8.5, color="#CBD5E1", family="sans-serif")

    # Connective Flow Arrows
    arrow_props = dict(arrowstyle="->,head_width=0.4,head_length=0.5", linewidth=2.5, color="#38BDF8")

    # Top row: 1 -> 2 -> 3 -> 4
    ax.annotate("", xy=(4.8, 7.3), xytext=(4.2, 7.3), arrowprops=arrow_props)
    ax.annotate("", xy=(9.2, 7.3), xytext=(8.6, 7.3), arrowprops=arrow_props)
    ax.annotate("", xy=(13.6, 7.3), xytext=(13.0, 7.3), arrowprops=arrow_props)

    # Vertical transition: 4 -> 5
    ax.annotate("", xy=(15.5, 4.6), xytext=(15.5, 5.4), arrowprops=arrow_props)

    # Bottom row: 5 -> 6 -> 7 -> 8
    ax.annotate("", xy=(13.0, 2.7), xytext=(13.6, 2.7), arrowprops=arrow_props)
    ax.annotate("", xy=(8.6, 2.7), xytext=(9.2, 2.7), arrowprops=arrow_props)
    ax.annotate("", xy=(4.2, 2.7), xytext=(4.8, 2.7), arrowprops=arrow_props)

    # Footnote bar
    foot_rect = patches.FancyBboxPatch(
        (0.6, 0.15), 16.8, 0.45,
        boxstyle="round,pad=0.08,rounding_size=0.1",
        facecolor="#1E293B",
        edgecolor="#475569",
        linewidth=1.0
    )
    ax.add_patch(foot_rect)
    ax.text(9, 0.37, "Verified Metrics: Precision = 100.0% | Recall = 60.0% (3/5 GT Falls) | Mean Detection Delay = 1.03s | 233 Automated Regression Tests Passing",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color="#38BDF8")

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=300, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"[+] Architecture diagram saved successfully: {OUTPUT_PATH}")

if __name__ == "__main__":
    create_diagram()

