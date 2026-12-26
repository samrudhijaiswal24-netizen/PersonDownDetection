"""
Unified Person Down Detection Pipeline Module.

Phase 7: End-to-End Person Down Detection Application.
Integrates:
- YOLO11-Pose detection (YOLOPoseDetector)
- Geometric posture classification with Phase 6 foreshortening & crouch safeguards (PostureClassifier)
- Posture temporal smoothing (PostureSmoother)
- Spatial zone polygon disambiguation (SpatialZoneManager)
- Temporal persistence & state tracking with Phase 5 hysteresis default (TemporalStateTracker)
- Visual annotation & telemetry HUD rendering (VideoAnnotator, ZoneVisualizer)

Preserves all Phase 1-6 model weights, configs, baseline reports, and evaluation artifacts intact.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import json
import logging
import os
import time
import cv2
import numpy as np

from src.core.pose_detector import YOLOPoseDetector, PersonDetection
from src.core.posture_classifier import PostureClassifier, PostureSmoother, PostureType
from src.core.spatial_zones import (
    ZoneManager,
    ZoneType,
    ZoneEventClassification,
    ZoneResult,
    CameraZoneConfig,
)
from src.core.temporal_tracker import (
    TemporalStateTracker,
    TemporalTrackerConfig,
    TemporalState,
    TemporalStateUpdate,
)
from src.core.person_tracker import (
    MultiPersonTracker,
    TrackedPerson,
    TrackStatus,
    resolve_stream_timebase,
    select_primary_subject,
)
from src.pipeline.video_annotator import VideoAnnotator
from src.pipeline.zone_visualizer import (
    ZoneVisualizer,
    COLOR_SOFA_FILL,
    COLOR_SOFA_BORDER,
    COLOR_FLOOR_FILL,
    COLOR_FLOOR_BORDER,
)

logger = logging.getLogger(__name__)

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
RESEARCH_PROTOTYPE_DISCLAIMER = (
    "Research prototype for person down and fall detection. "
    "Not a certified medical diagnostic device or hospital emergency alert system."
)


@dataclass
class DetectedCandidateEvent:
    """Represents a discrete candidate event detected by the pipeline."""
    event_id: int
    track_id: int
    start_frame: int
    trigger_frame: int
    end_frame: int
    start_time_seconds: float
    trigger_time_seconds: float
    end_time_seconds: float
    duration_seconds: float
    duration_frames: int
    status: str  # "ACTIVE" or "RESOLVED"
    zone_name: Optional[str]
    peak_posture: str
    peak_confidence: float
    temporal_state: str = "PERSON_DOWN_CANDIDATE"
    reason: str = "verified_floor_lying_persistence"

    @property
    def timestamp(self) -> float:
        return self.trigger_time_seconds

    @property
    def zone(self) -> str:
        return self.zone_name or "FLOOR"

    @property
    def posture(self) -> str:
        return self.peak_posture

    @property
    def confidence(self) -> float:
        return self.peak_confidence

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "track_id": self.track_id,
            "timestamp": round(self.trigger_time_seconds, 2),
            "zone": self.zone_name or "FLOOR",
            "posture": self.peak_posture,
            "temporal_state": self.temporal_state,
            "confidence": round(self.peak_confidence, 4),
            "reason": self.reason,
            "start_frame": self.start_frame,
            "trigger_frame": self.trigger_frame,
            "end_frame": self.end_frame,
            "start_time_seconds": round(self.start_time_seconds, 2),
            "trigger_time_seconds": round(self.trigger_time_seconds, 2),
            "end_time_seconds": round(self.end_time_seconds, 2),
            "duration_seconds": round(self.duration_seconds, 2),
            "duration_frames": self.duration_frames,
            "status": self.status,
            "zone_name": self.zone_name or "FLOOR",
            "peak_posture": self.peak_posture,
            "peak_confidence": round(self.peak_confidence, 4),
        }


class PersonDownPipeline:
    """
    Unified end-to-end processing pipeline integrating pose detection,
    posture classification, spatial zones, temporal tracking, and annotation.
    """

    def __init__(
        self,
        model_path: Union[str, Path] = "models/pretrained/yolo11n-pose.pt",
        zones_config_path: Union[str, Path] = "configs/zones_config.yaml",
        tracker_config_path: Union[str, Path] = "configs/temporal_tracker_config.yaml",
        device: Optional[str] = None,
        conf_threshold: float = 0.12,
        iou_threshold: float = 0.45,
        enable_smoothing: bool = True,
        smoothing_window: int = 5,
        high_conf_thresh: float = 0.35,
        low_conf_thresh: float = 0.12,
        tentative_promotion_frames: int = 5,
        tentative_promotion_seconds: float = 0.25,
        max_lost_seconds: float = 2.0,
    ):
        """
        Initializes pipeline components with multi-person tracking support.
        """
        self.model_path = Path(model_path)
        self.zones_config_path = Path(zones_config_path)
        self.tracker_config_path = Path(tracker_config_path)

        self.conf_threshold = conf_threshold
        self.high_conf_thresh = high_conf_thresh
        self.low_conf_thresh = low_conf_thresh
        self.tentative_promotion_frames = tentative_promotion_frames
        self.tentative_promotion_seconds = tentative_promotion_seconds
        self.max_lost_seconds = max_lost_seconds
        self.enable_smoothing = enable_smoothing
        self.smoothing_window = smoothing_window

        # 1. Initialize Detector
        if not self.model_path.exists():
            raise FileNotFoundError(f"YOLO11-Pose model weights not found at: {self.model_path.resolve()}")

        self.detector = YOLOPoseDetector(
            model_path=self.model_path,
            device=device,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )

        # 2. Initialize Posture Classifier
        self.posture_classifier = PostureClassifier()
        # Per-track smoothers are instantiated on each TrackedPerson to prevent cross-job race conditions
        self.smoother = None

        # 3. Initialize Spatial Zone Manager
        if not self.zones_config_path.exists():
            raise FileNotFoundError(f"Zones config not found at: {self.zones_config_path.resolve()}")
        self.zone_manager = ZoneManager(self.zones_config_path)

        # 4. Initialize Tracker Configuration
        if not self.tracker_config_path.exists():
            raise FileNotFoundError(f"Temporal tracker config not found at: {self.tracker_config_path.resolve()}")
        self.tracker_config = TemporalTrackerConfig.from_yaml(self.tracker_config_path)

        # 5. Visualizers
        self.annotator = VideoAnnotator()
        self.zone_visualizer = ZoneVisualizer(alpha=0.22)

        logger.info(
            f"PersonDownPipeline initialized successfully on {self.detector.get_device_info()} "
            f"(Zones: {self.zones_config_path.name}, Tracker: {self.tracker_config_path.name})"
        )

    @staticmethod
    def validate_video_file(file_path: Union[str, Path]) -> Tuple[bool, Optional[str], Optional[Dict[str, Any]]]:
        """
        Validates whether a file exists, has a supported video extension, and can be opened by OpenCV.

        Returns:
            Tuple of (is_valid, error_message, video_metadata_dict)
        """
        p = Path(file_path)
        if not p.exists():
            return False, f"File not found: {p.resolve()}", None

        if p.is_dir():
            return False, f"Specified path is a directory, not a video file: {p.name}", None

        ext = p.suffix.lower()
        if ext not in SUPPORTED_VIDEO_EXTENSIONS:
            return (
                False,
                f"Unsupported video format '{ext}'. Supported formats: {', '.join(sorted(SUPPORTED_VIDEO_EXTENSIONS))}",
                None,
            )

        if p.stat().st_size == 0:
            return False, "Video file is empty (0 bytes).", None

        cap = cv2.VideoCapture(str(p.resolve()))
        if not cap.isOpened():
            return False, "Failed to decode video stream. The file may be corrupted or use an unsupported codec.", None

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        if width <= 0 or height <= 0:
            return False, f"Invalid video dimensions: {width}x{height}", None

        nominal_fps = 30.0 if (fps <= 0 or np.isnan(fps)) else round(float(fps), 2)
        duration_sec = round(total_frames / nominal_fps, 2) if total_frames > 0 else 0.0

        metadata = {
            "filename": p.name,
            "filepath": str(p.resolve()),
            "width": width,
            "height": height,
            "fps": nominal_fps,
            "total_frames": total_frames,
            "duration_seconds": duration_sec,
            "size_bytes": p.stat().st_size,
        }
        return True, None, metadata

    def resolve_camera_config_id(self, input_path: Union[str, Path], user_camera_id: Optional[str] = None) -> str:
        """
        Resolves the appropriate camera zone configuration ID based on user selection or filename hint.
        """
        name = Path(input_path).stem.lower()
        if user_camera_id and user_camera_id.lower() != "auto":
            # Safety auto-correction: if video is chute09 and user_camera_id was set to generic "cam1",
            # auto-correct to the validated camera profile "cam1_chute09"
            if "chute09" in name and user_camera_id == "cam1":
                logger.info(f"Auto-correcting camera_id 'cam1' to calibrated profile 'cam1_chute09' for {name}")
                return "cam1_chute09"
            if user_camera_id in self.zone_manager.camera_configs:
                return user_camera_id

        if "cam2" in name:
            return "cam2"
        elif "chute09" in name:
            return "cam1_chute09"
        else:
            return "cam1"  # Default calibrated MCFD camera

    def draw_pipeline_hud(
        self,
        frame: np.ndarray,
        frame_idx: int,
        total_frames: int,
        fps: float,
        camera_id: str,
        temporal_state: TemporalState,
        posture_label: str,
        zone_name: Optional[str],
        has_person: bool,
        elapsed_down_sec: float,
        active_candidate_event: bool,
    ) -> np.ndarray:
        """
        Renders a high-contrast, professional telemetry HUD at the top and bottom of the frame.
        """
        h, w = frame.shape[:2]
        out = frame.copy()

        # Top Bar (Telemetry Header)
        top_h = 44
        top_sub = out[0:top_h, 0:w]
        top_bar = np.zeros_like(top_sub)
        cv2.addWeighted(top_sub, 0.25, top_bar, 0.75, 0, top_sub)
        out[0:top_h, 0:w] = top_sub

        # Left Info: Camera, Frame, Time
        time_sec = frame_idx / max(1.0, self.tracker_config.fps)
        m, s = divmod(int(time_sec), 60)
        time_str = f"{m:02d}:{s:02d}"
        info_str = f"CAM: {camera_id.upper()} | FRAME: {frame_idx:04d}/{total_frames} ({time_str}) | FPS: {fps:.1f}"
        cv2.putText(out, info_str, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 220, 220), 1, cv2.LINE_AA)

        # Right Badge: Current Temporal State
        if temporal_state == TemporalState.PERSON_DOWN_CANDIDATE:
            badge_text = f"ALERT: PERSON DOWN CANDIDATE ({elapsed_down_sec:.1f}s)"
            badge_color = (30, 30, 235)  # Vivid Red
            text_color = (255, 255, 255)
        elif temporal_state == TemporalState.POSSIBLE_PERSON_DOWN:
            badge_text = f"MONITORING FLOOR EVIDENCE ({elapsed_down_sec:.1f}s)"
            badge_color = (30, 180, 240)  # Amber / Orange
            text_color = (0, 0, 0)
        elif temporal_state == TemporalState.UNKNOWN:
            badge_text = "STATE: UNKNOWN (EVIDENCE GAP)"
            badge_color = (130, 130, 130)  # Gray
            text_color = (255, 255, 255)
        else:
            badge_text = "STATUS: NORMAL ACTIVITY"
            badge_color = (50, 190, 50)  # Emerald Green
            text_color = (255, 255, 255)

        t_size = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)[0]
        bx1 = w - t_size[0] - 22
        by1 = 6
        bx2 = w - 10
        by2 = top_h - 6
        cv2.rectangle(out, (bx1, by1), (bx2, by2), badge_color, -1)
        cv2.rectangle(out, (bx1, by1), (bx2, by2), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(out, badge_text, (bx1 + 6, by2 - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.52, text_color, 2, cv2.LINE_AA)

        # Bottom Telemetry Strip (Subject Status)
        bot_h = 32
        bot_sub = out[h - bot_h:h, 0:w]
        bot_bar = np.zeros_like(bot_sub)
        cv2.addWeighted(bot_sub, 0.35, bot_bar, 0.65, 0, bot_sub)
        out[h - bot_h:h, 0:w] = bot_sub

        if not has_person:
            subj_str = "DETECTION: NO PERSON IN FIELD OF VIEW (STATE MEMORY ACTIVE)"
            subj_col = (180, 180, 180)
        else:
            z_display = zone_name if zone_name else "OUTSIDE CONFIGURED ZONES"
            subj_str = f"SUBJECT: {posture_label} | ZONE: {z_display} | DOWN TIMER: {elapsed_down_sec:.1f}s"
            subj_col = (0, 255, 255) if posture_label == "LYING" else (220, 220, 220)

        cv2.putText(out, subj_str, (14, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.46, subj_col, 1, cv2.LINE_AA)

        # Active candidate event pulsating red border
        if active_candidate_event:
            cv2.rectangle(out, (2, 2), (w - 3, h - 3), (0, 0, 255), 4, cv2.LINE_AA)

        return out

    @staticmethod
    def _init_video_writer_with_path(
        output_path: Union[str, Path],
        fps: float,
        width: int,
        height: int,
    ) -> Tuple[Optional[cv2.VideoWriter], Path]:
        """Initializes a browser-compatible VideoWriter.
        Prefers H.264 (.mp4) when available, then VP80 (.webm) for environments
        without an H.264 encoder (e.g. Linux opencv-python-headless), and finally mp4v."""
        base_path = Path(output_path)
        candidates = []
        if os.name == "nt" and hasattr(cv2, "CAP_MSMF"):
            candidates.append((cv2.CAP_MSMF, "avc1", base_path))
        candidates.extend([
            (None, "avc1", base_path),
            (None, "H264", base_path),
            (None, "VP80", base_path.with_suffix(".webm")),
            (None, "mp4v", base_path),
        ])

        for backend, tag, target_path in candidates:
            resolved_path = str(target_path.resolve())
            fourcc = cv2.VideoWriter_fourcc(*tag)
            try:
                if backend is not None:
                    writer = cv2.VideoWriter(resolved_path, backend, fourcc, fps, (width, height))
                else:
                    writer = cv2.VideoWriter(resolved_path, fourcc, fps, (width, height))
                if writer.isOpened():
                    logger.info(f"Initialized VideoWriter with codec '{tag}' (backend={backend}) at {resolved_path}")
                    return writer, target_path
            except Exception as e:
                logger.debug(f"VideoWriter attempt failed for {tag} ({backend}): {e}")

        logger.warning(f"Could not open VideoWriter with any codec for {base_path.resolve()}")
        return None, base_path

    @staticmethod
    def _init_video_writer(
        output_path: Union[str, Path],
        fps: float,
        width: int,
        height: int,
    ) -> Optional[cv2.VideoWriter]:
        """Initializes a VideoWriter configured for HTML5 browser-compatible H.264 (avc1) first,
        falling back to standard H.264, and then mp4v if H.264 encoding is unavailable."""
        writer, _ = PersonDownPipeline._init_video_writer_with_path(output_path, fps, width, height)
        return writer

    def process_video(
        self,
        input_video_path: Union[str, Path],
        output_video_path: Optional[Union[str, Path]] = None,
        camera_id: str = "auto",
        max_frames: Optional[int] = None,
        dataset_profile: Optional[str] = None,
        progress_callback: Optional[Callable[[int, int, float, str, int, float], None]] = None,
        frame_callback: Optional[Callable[[int, np.ndarray, Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """
        Executes end-to-end video processing through the detection, zone, temporal, and annotation pipeline.

        Args:
            input_video_path: Path to source video file.
            output_video_path: Destination path for annotated MP4 video.
            camera_id: Camera zone config key ('cam1', 'cam2', or 'auto').
            max_frames: Optional cap on frames to process.
            dataset_profile: Dataset profile identifier (e.g. 'MCFD' for 120-to-30 FPS anomaly normalization).
            progress_callback: Callback(current_frame, total_frames, fps, current_state, event_count, percent_complete).
            frame_callback: Callback(frame_idx, frame_bgr, telemetry_dict) for live display.
            cancel_check: Function returning True if execution should abort early.

        Returns:
            Structured processing report dictionary.
        """
        # 1. Input Validation
        is_valid, err_msg, meta = self.validate_video_file(input_video_path)
        if not is_valid:
            raise ValueError(f"Video input validation failed: {err_msg}")

        input_path = Path(input_video_path)
        cam_cfg_id = self.resolve_camera_config_id(input_path, camera_id)

        # 2. Output Path Setup
        if output_video_path is None:
            out_dir = Path("data/processed/phase7")
            out_dir.mkdir(parents=True, exist_ok=True)
            output_path = out_dir / f"annotated_{input_path.stem}.mp4"
        else:
            output_path = Path(output_video_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

        # 3. Resolve Stream Timebase with strict precedence & anomaly handling
        cap = cv2.VideoCapture(str(input_path.resolve()))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        container_fps = cap.get(cv2.CAP_PROP_FPS)

        # Container FPS is passed strictly as container_fps, never as metadata_fps
        video_fps = resolve_stream_timebase(
            video_path=input_path,
            container_fps=container_fps,
            metadata_fps=None,
            dataset_profile=dataset_profile,
        )
        dt = 1.0 / max(1.0, video_fps)
        frames_to_process = total_frames if (max_frames is None or max_frames <= 0) else min(total_frames, max_frames)

        # 4. Initialize Fresh Local MultiPersonTracker for this video session
        tracker = MultiPersonTracker(
            tracker_config=self.tracker_config,
            high_conf_thresh=self.high_conf_thresh,
            low_conf_thresh=self.low_conf_thresh,
            tentative_promotion_frames=self.tentative_promotion_frames,
            tentative_promotion_seconds=self.tentative_promotion_seconds,
            max_lost_seconds=self.max_lost_seconds,
            effective_fps=video_fps,
            smoothing_window=self.smoothing_window,
        )

        # 5. Initialize Video Writer with Browser-Compatible Codec Fallbacks (H.264 .mp4, then VP80 .webm, then mp4v .mp4)
        writer, output_path = self._init_video_writer_with_path(output_path, video_fps, width, height)
        if not writer or not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to create video writer at: {output_path.resolve()}")

        # 6. Get Camera Zone Polygons for Overlay (scaled to match frame dimensions)
        cam_zones = self.zone_manager.get_scaled_zones(cam_cfg_id, (width, height))

        # Processing Metrics Accumulators
        processed_frames = 0
        frames_with_person = 0
        posture_counts: Dict[str, int] = {
            PostureType.STANDING.value: 0,
            PostureType.SITTING.value: 0,
            PostureType.LYING.value: 0,
            PostureType.UNKNOWN.value: 0,
        }
        zone_counts: Dict[str, int] = {
            ZoneType.FLOOR_ZONE.value: 0,
            ZoneType.BED_SOFA_ZONE.value: 0,
            ZoneType.OUTSIDE_ZONE.value: 0,
        }

        # Multi-Person Event History Tracking (Keyed by Track ID)
        detected_events: List[DetectedCandidateEvent] = []
        active_events: Dict[int, DetectedCandidateEvent] = {}
        current_state = TemporalState.NORMAL
        start_time = time.perf_counter()
        rolling_fps = video_fps

        logger.info(
            f"Starting Phase 2 processing: '{input_path.name}' ({frames_to_process} frames @ {video_fps:.1f} FPS) "
            f"using camera config '{cam_cfg_id}' on {self.detector.get_device_info()}"
        )

        try:
            while processed_frames < frames_to_process:
                if cancel_check and cancel_check():
                    logger.warning("Processing cancelled by user request.")
                    break

                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                frame_start = time.perf_counter()

                # A. YOLO11-Pose Detection (captures proposals down to conf_threshold=0.12)
                raw_detections = self.detector.detect(frame)

                # B. Multi-Person Tracking Association & Lifecycle
                active_tracks = tracker.update(
                    detections=raw_detections,
                    frame_idx=processed_frames,
                    frame_shape=(height, width),
                    dt=dt,
                    zone_manager=self.zone_manager,
                    camera_id=cam_cfg_id,
                )

                num_tracks = len(active_tracks)
                has_person = num_tracks > 0
                if has_person:
                    frames_with_person += 1

                # C. Independent Per-Track Posture, Smoothing, Zone, and Temporal Update
                for trk in active_tracks:
                    if trk.is_matched_this_frame:
                        # 1. Posture Classification & Per-Track Smoothing
                        p_res = self.posture_classifier.classify(
                            keypoints=trk.keypoints,
                            box=trk.box,
                            detection_confidence=trk.confidence,
                        )
                        if self.enable_smoothing:
                            p_res = trk.posture_smoother.update(p_res)
                        trk.posture = p_res.label
                        trk.posture_confidence = float(p_res.confidence)
                        posture_counts[trk.posture] = posture_counts.get(trk.posture, 0) + 1

                        # 2. Spatial Zone Classification
                        z_res = self.zone_manager.classify_zone(
                            camera_id=cam_cfg_id,
                            posture=trk.posture,
                            keypoints=trk.keypoints,
                            box=trk.box,
                            frame_dimensions=(width, height),
                        )
                        trk.zone_type = z_res.zone_type.value
                        trk.zone_name = z_res.zone_name
                        trk.event_classification = z_res.event_classification.value
                        zone_counts[trk.zone_type] = zone_counts.get(trk.zone_type, 0) + 1

                        # 3. Temporal State Tracker Update
                        t_upd = trk.temporal_tracker.update(
                            frame_idx=processed_frames,
                            event_classification=trk.event_classification,
                            posture=trk.posture,
                            has_person=True,
                            zone_type=trk.zone_type,
                            dt=dt,
                        )
                        trk.temporal_state = t_upd.state
                        trk.elapsed_down_seconds = t_upd.elapsed_down_seconds

                        # 4. Discrete Candidate Event Management per Track (Confirmed tracks only)
                        if trk.is_confirmed and t_upd.is_new_candidate_event:
                            ev_id = len(detected_events) + 1
                            start_f = max(0, processed_frames - t_upd.accumulated_floor_frames + 1)
                            ev = DetectedCandidateEvent(
                                event_id=ev_id,
                                track_id=trk.track_id,
                                start_frame=start_f,
                                trigger_frame=processed_frames,
                                end_frame=processed_frames,
                                start_time_seconds=start_f / max(1.0, video_fps),
                                trigger_time_seconds=processed_frames / max(1.0, video_fps),
                                end_time_seconds=processed_frames / max(1.0, video_fps),
                                duration_seconds=round(t_upd.elapsed_down_seconds, 2),
                                duration_frames=1,
                                status="ACTIVE",
                                zone_name=trk.zone_name,
                                peak_posture=trk.posture,
                                peak_confidence=trk.posture_confidence,
                                temporal_state="PERSON_DOWN_CANDIDATE",
                                reason="verified_floor_lying_persistence",
                            )
                            active_events[trk.track_id] = ev
                            detected_events.append(ev)
                            logger.warning(
                                f"ALERT TRIGGERED: Event #{ev_id} for Track #{trk.track_id} at frame {processed_frames} "
                                f"({ev.trigger_time_seconds:.2f}s) in zone '{trk.zone_name}'"
                            )

                        elif trk.track_id in active_events:
                            ev = active_events[trk.track_id]
                            if trk.is_active_candidate:
                                ev.end_frame = processed_frames
                                ev.end_time_seconds = processed_frames / max(1.0, video_fps)
                                ev.duration_frames = ev.end_frame - ev.start_frame + 1
                                ev.duration_seconds = ev.duration_frames / max(1.0, video_fps)
                                if trk.posture_confidence > ev.peak_confidence:
                                    ev.peak_confidence = trk.posture_confidence
                            else:
                                ev.status = "RESOLVED"
                                logger.info(
                                    f"Event #{ev.event_id} (Track #{trk.track_id}) resolved at frame {processed_frames}. "
                                    f"Total duration: {ev.duration_seconds:.2f}s"
                                )
                                del active_events[trk.track_id]
                    else:
                        # Coasting / missing track: temporal tracker was updated with has_person=False in tracker.update
                        if trk.track_id in active_events and not trk.is_active_candidate:
                            ev = active_events[trk.track_id]
                            ev.status = "RESOLVED"
                            del active_events[trk.track_id]

                # Resolve events for tracks that got deleted this frame
                active_ids = {t.track_id for t in active_tracks}
                for lost_id in list(active_events.keys()):
                    if lost_id not in active_ids:
                        ev = active_events[lost_id]
                        ev.status = "RESOLVED"
                        del active_events[lost_id]

                # D. Hazard-Based Primary Subject Selection for HUD and Telemetry
                primary_track = select_primary_subject(active_tracks)
                if primary_track is not None:
                    current_state = primary_track.temporal_state
                    primary_posture = primary_track.posture
                    primary_conf = primary_track.posture_confidence
                    primary_zone_type = primary_track.zone_type
                    primary_zone_name = primary_track.zone_name
                    primary_elapsed = primary_track.elapsed_down_seconds
                else:
                    current_state = TemporalState.NORMAL
                    primary_posture = "NO_DETECTION"
                    primary_conf = 0.0
                    primary_zone_type = ZoneType.OUTSIDE_ZONE.value
                    primary_zone_name = None
                    primary_elapsed = 0.0

                # E. Visual Annotation
                annotated = frame.copy()

                # 1. Semi-transparent Zone Polygons
                if cam_zones:
                    annotated = self.zone_visualizer.draw_zones(annotated, cam_zones, draw_labels=True)

                # 2. Draw Skeletons and Bounding Boxes with Track IDs and Risk States
                for trk in active_tracks:
                    self.annotator.draw_skeleton(annotated, trk.keypoints)
                    self.annotator.draw_bounding_box(
                        annotated,
                        detection=trk,
                        track_id=trk.track_id,
                        risk_state=trk.temporal_state.value,
                    )

                # 3. Telemetry HUD Overlay
                is_any_candidate_active = any(t.is_active_candidate for t in active_tracks)
                annotated = self.draw_pipeline_hud(
                    frame=annotated,
                    frame_idx=processed_frames,
                    total_frames=frames_to_process,
                    fps=rolling_fps,
                    camera_id=cam_cfg_id,
                    temporal_state=current_state,
                    posture_label=primary_posture,
                    zone_name=primary_zone_name,
                    has_person=has_person,
                    elapsed_down_sec=primary_elapsed,
                    active_candidate_event=is_any_candidate_active,
                )

                # 4. Write Frame
                writer.write(annotated)

                # Calculate instantaneous rolling FPS
                frame_dur = time.perf_counter() - frame_start
                if frame_dur > 0:
                    inst_fps = 1.0 / frame_dur
                    rolling_fps = 0.9 * rolling_fps + 0.1 * inst_fps

                processed_frames += 1

                # Multi-person active tracks summary
                active_tracks_summary = [
                    {
                        "track_id": t.track_id,
                        "status": t.status.value,
                        "posture": t.posture,
                        "zone": t.zone_name,
                        "temporal_state": t.temporal_state.value,
                        "elapsed_down_seconds": round(t.elapsed_down_seconds, 2),
                        "confidence": round(t.confidence, 4),
                    }
                    for t in active_tracks
                ]

                # Telemetry dictionary for callbacks
                telemetry = {
                    "frame": processed_frames,
                    "total_frames": frames_to_process,
                    "fps": round(rolling_fps, 1),
                    "temporal_state": current_state.value,
                    "posture": primary_posture,
                    "posture_confidence": round(primary_conf, 4),
                    "zone_type": primary_zone_type,
                    "zone_name": primary_zone_name,
                    "has_person": has_person,
                    "elapsed_down_seconds": round(primary_elapsed, 2),
                    "active_events_count": len(detected_events),
                    "is_active_candidate": is_any_candidate_active,
                    "total_active_tracks": num_tracks,
                    "active_tracks": active_tracks_summary,
                }

                if progress_callback:
                    pct = round((processed_frames / max(1, frames_to_process)) * 100, 1)
                    progress_callback(
                        processed_frames,
                        frames_to_process,
                        rolling_fps,
                        current_state.value,
                        len(detected_events),
                        pct,
                    )

                if frame_callback:
                    frame_callback(processed_frames, annotated, telemetry)

        finally:
            cap.release()
            writer.release()

        # Wrap up any active candidate events at end of video
        for ev in active_events.values():
            ev.status = "RESOLVED"
        active_events.clear()

        elapsed_total = max(0.001, time.perf_counter() - start_time)
        overall_avg_fps = round(processed_frames / elapsed_total, 2)

        # 7. Verify and Package Output Report
        if not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError(f"Annotated output video is missing or corrupt at: {output_path.resolve()}")

        posture_dist = {
            k: round(v / max(1, frames_with_person), 4)
            for k, v in posture_counts.items()
        }
        zone_dist = {
            k: round(v / max(1, frames_with_person), 4)
            for k, v in zone_counts.items()
        }

        report = {
            "status": "COMPLETED",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "input_video": {
                "filename": input_path.name,
                "path": str(input_path.resolve()),
                "camera_config_id": cam_cfg_id,
            },
            "output_video": {
                "filename": output_path.name,
                "path": str(output_path.resolve()),
                "size_bytes": output_path.stat().st_size,
            },
            "video_metadata": {
                "width": width,
                "height": height,
                "fps": round(video_fps, 2),
                "total_frames": total_frames,
                "processed_frames": processed_frames,
                "duration_seconds": round(processed_frames / max(1.0, video_fps), 2),
            },
            "processing_performance": {
                "elapsed_time_seconds": round(elapsed_total, 2),
                "average_fps": overall_avg_fps,
                "hardware_device": self.detector.get_device_info(),
            },
            "detection_metrics": {
                "frames_with_person": frames_with_person,
                "person_presence_ratio": round(frames_with_person / max(1, processed_frames), 4),
                "posture_counts": posture_counts,
                "posture_distribution": posture_dist,
                "zone_counts": zone_counts,
                "zone_distribution": zone_dist,
                "total_unique_tracks": tracker.next_track_id - 1,
            },
            "temporal_summary": {
                "final_state": current_state.value,
                "total_candidate_events_triggered": len(detected_events),
                "detected_events": [ev.to_dict() for ev in detected_events],
            },
            "disclaimer": RESEARCH_PROTOTYPE_DISCLAIMER,
        }

        logger.info(
            f"Pipeline finished: {processed_frames} frames processed in {elapsed_total:.1f}s "
            f"({overall_avg_fps} FPS). Total candidate events: {len(detected_events)}."
        )
        return report
