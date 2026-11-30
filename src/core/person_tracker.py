"""
Multi-Person Spatial-Temporal Tracking Module for Person Down Detection.

Phase 1 Architecture:
- TrackedPerson encapsulates independent posture, spatial zone, and temporal tracking state.
- MultiPersonTracker implements two-tier confidence association (ByteTrack paradigm).
- Gated Hungarian matching with dynamic search radius for rapid fall transitions.
- Tentative and Confirmed track lifecycle (protects against clutter while supporting already-lying birth).
- Physical-seconds timebase normalization and stream FPS validation.
"""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
import logging
import math
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.core.pose_detector import PersonDetection
from src.core.posture_classifier import PostureClassifier, PostureSmoother, PostureResult, PostureType
from src.core.spatial_zones import ZoneManager, ZoneResult, ZoneType, ZoneEventClassification
from src.core.temporal_tracker import TemporalState, TemporalTrackerConfig, TemporalStateTracker, TemporalStateUpdate

logger = logging.getLogger(__name__)

# Association gating thresholds
GATING_MAX_COST = 0.95
INF_COST = 1e5


class TrackStatus(str, Enum):
    """Lifecycle states for a tracked human candidate."""
    TENTATIVE = "TENTATIVE"    # Low-confidence proposal under consecutive-frame verification
    CONFIRMED = "CONFIRMED"    # Actively verified human track
    COASTING = "COASTING"      # Active track temporarily unmatched (bridged by dropout grace)
    DELETED = "DELETED"        # Lost track past disappearance/lost threshold


@dataclass
class TrackedPerson:
    """Encapsulates all spatial, postural, zonal, and temporal state for a single tracked human."""
    track_id: int
    status: TrackStatus
    box: np.ndarray  # [x1, y1, x2, y2]
    confidence: float
    keypoints: np.ndarray  # (17, 3) [x, y, conf]
    posture: str = "UNKNOWN"
    posture_confidence: float = 0.0
    posture_smoother: PostureSmoother = field(default_factory=lambda: PostureSmoother(window_size=5))
    zone_type: str = "OUTSIDE"
    zone_name: Optional[str] = None
    event_classification: str = "NORMAL_ACTIVITY"
    temporal_tracker: TemporalStateTracker = field(default_factory=TemporalStateTracker)
    temporal_state: TemporalState = TemporalState.NORMAL
    elapsed_down_seconds: float = 0.0
    consecutive_matched_frames: int = 1
    consecutive_matched_seconds: float = 0.0
    dropout_gap_frames: int = 0
    dropout_seconds: float = 0.0
    total_detected_frames: int = 1
    first_frame_seen: int = 0
    last_frame_seen: int = 0
    is_matched_this_frame: bool = True

    @property
    def x1(self) -> float:
        return float(self.box[0])

    @property
    def y1(self) -> float:
        return float(self.box[1])

    @property
    def x2(self) -> float:
        return float(self.box[2])

    @property
    def y2(self) -> float:
        return float(self.box[3])

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def aspect_ratio(self) -> float:
        """Bounding box aspect ratio (W / H)."""
        return self.width / max(1.0, self.height)

    @property
    def centroid(self) -> Tuple[float, float]:
        """Center coordinates (cx, cy)."""
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def is_active_candidate(self) -> bool:
        """Whether this tracked human is currently in confirmed PERSON_DOWN_CANDIDATE state."""
        return self.status == TrackStatus.CONFIRMED and self.temporal_state == TemporalState.PERSON_DOWN_CANDIDATE

    @property
    def is_confirmed(self) -> bool:
        return self.status == TrackStatus.CONFIRMED


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Computes Intersection over Union (IoU) between two [x1, y1, x2, y2] boxes."""
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = max(0.0, float(box1[2] - box1[0])) * max(0.0, float(box1[3] - box1[1]))
    area2 = max(0.0, float(box2[2] - box2[0])) * max(0.0, float(box2[3] - box2[1]))

    union = area1 + area2 - inter_area
    if union <= 1e-6:
        return 0.0
    return float(inter_area / union)


def resolve_stream_timebase(
    video_path: Optional[Union[str, Path]] = None,
    container_fps: Optional[float] = None,
    metadata_fps: Optional[float] = None,
    dataset_profile: Optional[str] = None,
) -> float:
    """
    Resolves effective stream framerate with strict dataset anomaly correction and documented precedence.

    FPS Precedence Architecture:
    1. Dataset Profile Gating (Explicit Profile Precedence):
       - If dataset_profile is explicitly supplied:
         * "MCFD": applies MCFD anomaly handling (e.g. normalizing container 120 FPS to 30.0 FPS per TR 1350).
         * "STANDARD" or any other non-MCFD profile: strictly prevents MCFD handling; filename-based MCFD detection is bypassed.
       - If dataset_profile is None (unspecified):
         * Falls back to filename-based detection ("mcfd" or "chute" in path).
       - Conflicting Inputs: If container_fps >= 65.0 or metadata_fps >= 65.0 under MCFD profile,
         the >=65.0 value is recognized as the known 120 FPS container artifact and normalized to 30.0 FPS.
       - Validated MCFD Metadata: If metadata_fps is explicitly provided and in realistic range
         (1.0 <= metadata_fps < 65.0, e.g. 30.0), it is accepted.
    2. Validated Metadata Precedence (Genuine Non-MCFD Streams):
       - If metadata_fps is provided and valid (1.0 <= metadata_fps <= 300.0), it takes precedence over
         container_fps, preserving genuine high-framerate metadata (e.g. 60, 100, 120, 240 FPS).
    3. Container Header FPS:
       - If container_fps is provided and valid (1.0 <= container_fps <= 300.0), genuine high-FPS rates
         are preserved for non-MCFD videos.
    4. Fallback Default:
       - If metadata is missing, non-positive, NaN, infinite, or extreme (>300.0 FPS),
         safely defaults to nominal 30.0 FPS.
    """
    # Check if stream is positively identified as MCFD
    is_mcfd = False
    if dataset_profile is not None:
        if dataset_profile.strip().upper() == "MCFD":
            is_mcfd = True
    elif video_path is not None:
        v_str = str(video_path).lower()
        if "mcfd" in v_str or "chute" in v_str:
            is_mcfd = True

    # Precedence Rule 1: MCFD Anomaly Handling & Conflict Resolution
    if is_mcfd:
        if metadata_fps is not None and not (np.isnan(metadata_fps) or np.isinf(metadata_fps)):
            m_fps = float(metadata_fps)
            if 1.0 <= m_fps < 65.0:
                return m_fps
            elif m_fps >= 65.0:
                logger.info(
                    f"MCFD dataset 120-to-30 FPS correction applied to conflicting metadata_fps={m_fps} "
                    f"for '{video_path}'."
                )
                return 30.0

        if container_fps is not None and not (np.isnan(container_fps) or np.isinf(container_fps)):
            c_fps = float(container_fps)
            if c_fps >= 65.0:
                logger.info(
                    f"MCFD dataset 120-to-30 FPS correction applied for '{video_path}' "
                    f"(container_fps was {c_fps})."
                )
                return 30.0
            elif 1.0 <= c_fps < 65.0:
                return c_fps

        return 30.0

    # Precedence Rule 2: Explicit validated metadata for genuine non-MCFD streams
    if metadata_fps is not None and not (np.isnan(metadata_fps) or np.isinf(metadata_fps)):
        m_fps = float(metadata_fps)
        if 1.0 <= m_fps <= 300.0:
            return m_fps

    # Precedence Rule 3: Container FPS for genuine non-MCFD streams
    if container_fps is not None and not (np.isnan(container_fps) or np.isinf(container_fps)):
        c_fps = float(container_fps)
        if 1.0 <= c_fps <= 300.0:
            return c_fps

    # Precedence Rule 4: Fallback nominal default
    return 30.0


def select_primary_subject(tracks: List[TrackedPerson]) -> Optional[TrackedPerson]:
    """
    Selects primary subject based on hazard-prioritized hierarchy:
    PERSON_DOWN_CANDIDATE > POSSIBLE_PERSON_DOWN > UNKNOWN > NORMAL.

    Tie-breaking criteria:
    1. Confirmed track status over tentative/coasting.
    2. Longest elapsed_down_seconds.
    3. Highest detection confidence.
    """
    if not tracks:
        return None

    state_priority = {
        TemporalState.PERSON_DOWN_CANDIDATE: 40,
        TemporalState.POSSIBLE_PERSON_DOWN: 30,
        TemporalState.UNKNOWN: 20,
        TemporalState.NORMAL: 10,
    }

    status_priority = {
        TrackStatus.CONFIRMED: 5,
        TrackStatus.COASTING: 3,
        TrackStatus.TENTATIVE: 1,
        TrackStatus.DELETED: 0,
    }

    def hazard_score(trk: TrackedPerson) -> Tuple[int, int, float, float]:
        st_p = state_priority.get(trk.temporal_state, 0)
        st_status = status_priority.get(trk.status, 0)
        return (st_p, st_status, trk.elapsed_down_seconds, trk.confidence)

    return max(tracks, key=hazard_score)


class MultiPersonTracker:
    """
    Multi-person spatial-temporal tracker with two-tier confidence association.

    Features:
    1. Two-Tier Association: D_high (>=0.35) confirmed matching, D_low (0.12 - 0.34) track maintenance.
    2. Dynamic Gated Search Radius: Expands search radius R_eff during downward fall transitions.
    3. Tentative vs Confirmed Lifecycle: Low-confidence proposals create TENTATIVE tracks that must
       persist K frames before promotion, enabling detection of pre-existing lying persons.
    4. Seconds-based persistence and bounded dropout memory.
    """

    def __init__(
        self,
        tracker_config: Optional[TemporalTrackerConfig] = None,
        high_conf_thresh: float = 0.35,
        low_conf_thresh: float = 0.12,
        tentative_promotion_frames: int = 5,
        tentative_promotion_seconds: float = 0.25,
        max_lost_seconds: float = 2.0,
        base_search_radius: float = 0.15,
        max_search_radius: float = 0.30,
        effective_fps: float = 30.0,
        smoothing_window: int = 5,
    ):
        self.effective_fps = max(1.0, float(effective_fps))
        self.tracker_config = (tracker_config or TemporalTrackerConfig()).create_calibrated(self.effective_fps)
        self.high_conf_thresh = high_conf_thresh
        self.low_conf_thresh = low_conf_thresh
        self.tentative_promotion_frames = tentative_promotion_frames
        self.tentative_promotion_seconds = max(0.0, float(tentative_promotion_seconds))
        self.max_lost_seconds = max_lost_seconds
        self.base_search_radius = base_search_radius
        self.max_search_radius = max_search_radius
        self.smoothing_window = smoothing_window

        self.tracks: Dict[int, TrackedPerson] = {}
        self.next_track_id: int = 1

    def reset(self) -> None:
        """Clears all active tracks and resets track ID sequence."""
        self.tracks.clear()
        self.next_track_id = 1

    def compute_dynamic_search_radius(
        self,
        track: TrackedPerson,
        det: PersonDetection,
        frame_shape: Tuple[int, int],
    ) -> float:
        """
        Computes dynamic normalized search radius R_eff.
        Expands search radius when downward motion and horizontal flattening occur simultaneously.
        """
        frame_h = max(1.0, float(frame_shape[0]))
        det_cx, det_cy = (det.x1 + det.x2) / 2.0, (det.y1 + det.y2) / 2.0
        trk_cx, trk_cy = track.centroid

        delta_y_norm = max(0.0, (det_cy - trk_cy) / frame_h)
        det_ar = det.width / max(1.0, det.height)
        delta_ar = max(0.0, det_ar - track.aspect_ratio)

        # Dynamic expansion formula
        expansion = 1.0 + (1.5 * delta_y_norm) + (0.5 * min(2.0, delta_ar))
        r_eff = min(self.max_search_radius, self.base_search_radius * expansion)
        return float(r_eff)

    def compute_torso_distance(
        self,
        kpts1: np.ndarray,
        kpts2: np.ndarray,
        frame_diag: float,
    ) -> float:
        """
        Computes normalized torso center Euclidean distance between two keypoint sets.
        Gracefully returns 0.0 (neutral cost) if torso keypoints are missing or unreliable.
        """
        if kpts1 is None or kpts2 is None or len(kpts1) < 17 or len(kpts2) < 17:
            return 0.0

        # COCO joint indices: 5,6 = shoulders; 11,12 = hips
        s1_conf = (kpts1[5, 2] + kpts1[6, 2]) / 2.0
        h1_conf = (kpts1[11, 2] + kpts1[12, 2]) / 2.0
        s2_conf = (kpts2[5, 2] + kpts2[6, 2]) / 2.0
        h2_conf = (kpts2[11, 2] + kpts2[12, 2]) / 2.0

        if s1_conf >= 0.25 and h1_conf >= 0.25 and s2_conf >= 0.25 and h2_conf >= 0.25:
            c1_x = (kpts1[5, 0] + kpts1[6, 0] + kpts1[11, 0] + kpts1[12, 0]) / 4.0
            c1_y = (kpts1[5, 1] + kpts1[6, 1] + kpts1[11, 1] + kpts1[12, 1]) / 4.0
            c2_x = (kpts2[5, 0] + kpts2[6, 0] + kpts2[11, 0] + kpts2[12, 0]) / 4.0
            c2_y = (kpts2[5, 1] + kpts2[6, 1] + kpts2[11, 1] + kpts2[12, 1]) / 4.0

            dist = math.hypot(c2_x - c1_x, c2_y - c1_y)
            return float(min(1.0, dist / max(1.0, frame_diag)))

        return 0.0

    def compute_cost_matrix(
        self,
        track_list: List[TrackedPerson],
        det_list: List[PersonDetection],
        frame_shape: Tuple[int, int],
    ) -> np.ndarray:
        """
        Builds assignment cost matrix with spatial distance and IoU gating.
        """
        num_tracks = len(track_list)
        num_dets = len(det_list)
        cost_matrix = np.full((num_tracks, num_dets), fill_value=INF_COST, dtype=np.float32)

        if num_tracks == 0 or num_dets == 0:
            return cost_matrix

        frame_h = max(1.0, float(frame_shape[0]))
        frame_w = max(1.0, float(frame_shape[1]))
        frame_diag = math.hypot(frame_w, frame_h)

        for i, trk in enumerate(track_list):
            trk_cx, trk_cy = trk.centroid
            for j, det in enumerate(det_list):
                det_cx, det_cy = (det.x1 + det.x2) / 2.0, (det.y1 + det.y2) / 2.0
                dist_norm = math.hypot(det_cx - trk_cx, det_cy - trk_cy) / frame_diag
                r_eff = self.compute_dynamic_search_radius(trk, det, frame_shape)

                iou = compute_iou(trk.box, det.box)

                # Gating safeguard: if both centroid distance exceeds r_eff and IoU is negligible, forbid match
                if dist_norm > r_eff and iou < 0.05:
                    cost_matrix[i, j] = INF_COST
                    continue

                d_torso = self.compute_torso_distance(trk.keypoints, det.keypoints, frame_diag)
                c_dist = min(1.0, dist_norm / max(1e-4, r_eff))
                c_iou = 1.0 - iou

                cost = (0.50 * c_iou) + (0.30 * c_dist) + (0.20 * d_torso)
                cost_matrix[i, j] = float(min(GATING_MAX_COST, cost))

        return cost_matrix

    def update(
        self,
        detections: List[PersonDetection],
        frame_idx: int,
        frame_shape: Tuple[int, int],
        dt: Optional[float] = None,
        zone_manager: Optional[ZoneManager] = None,
        camera_id: Optional[str] = None,
    ) -> List[TrackedPerson]:
        """
        Updates multi-person tracker with new frame detections.

        Steps:
        1. Partition proposals into D_high (>=0.35) and D_low (0.12 - 0.34).
        2. First Hungarian association: Match active confirmed & tentative tracks with D_high.
        3. Second Hungarian association: Match remaining unmatched active tracks with D_low.
        4. Track creation: High-conf proposals spawn CONFIRMED tracks. Qualified low-conf proposals
           spawn TENTATIVE tracks (inside FLOOR_ZONE or valid skeleton).
        5. Promotion & expiration lifecycle.
        """
        current_dt = float(dt) if (dt is not None and dt > 0.0) else (1.0 / self.effective_fps)

        # 1. Filter and partition detections
        valid_dets = [d for d in detections if d.confidence >= self.low_conf_thresh]
        d_high: List[PersonDetection] = []
        d_low: List[PersonDetection] = []
        for d in valid_dets:
            if d.confidence >= self.high_conf_thresh:
                d_high.append(d)
            else:
                d_low.append(d)

        # Active tracks candidates for matching
        active_tracks = [t for t in self.tracks.values() if t.status in (TrackStatus.CONFIRMED, TrackStatus.TENTATIVE, TrackStatus.COASTING)]

        # Reset matched flags for this frame
        for t in active_tracks:
            t.is_matched_this_frame = False

        unmatched_tracks = list(active_tracks)
        unmatched_high_dets = list(d_high)

        # 2. First Association: Match active tracks with D_high
        if len(unmatched_tracks) > 0 and len(unmatched_high_dets) > 0:
            cost_matrix = self.compute_cost_matrix(unmatched_tracks, unmatched_high_dets, frame_shape)
            row_inds, col_inds = linear_sum_assignment(cost_matrix)

            matched_track_ids = set()
            matched_det_indices = set()

            for r, c in zip(row_inds, col_inds):
                if cost_matrix[r, c] <= GATING_MAX_COST:
                    trk = unmatched_tracks[r]
                    det = unmatched_high_dets[c]
                    self._update_track_with_detection(trk, det, frame_idx, current_dt)
                    matched_track_ids.add(trk.track_id)
                    matched_det_indices.add(c)

            unmatched_tracks = [t for t in unmatched_tracks if t.track_id not in matched_track_ids]
            unmatched_high_dets = [d for i, d in enumerate(unmatched_high_dets) if i not in matched_det_indices]

        # 3. Second Association: Match remaining unmatched active tracks with D_low
        unmatched_low_dets = list(d_low)
        if len(unmatched_tracks) > 0 and len(unmatched_low_dets) > 0:
            cost_matrix_low = self.compute_cost_matrix(unmatched_tracks, unmatched_low_dets, frame_shape)
            row_inds, col_inds = linear_sum_assignment(cost_matrix_low)

            matched_track_ids = set()
            matched_low_indices = set()

            for r, c in zip(row_inds, col_inds):
                if cost_matrix_low[r, c] <= GATING_MAX_COST:
                    trk = unmatched_tracks[r]
                    det = unmatched_low_dets[c]
                    self._update_track_with_detection(trk, det, frame_idx, current_dt)
                    matched_track_ids.add(trk.track_id)
                    matched_low_indices.add(c)

            unmatched_tracks = [t for t in unmatched_tracks if t.track_id not in matched_track_ids]
            unmatched_low_dets = [d for i, d in enumerate(unmatched_low_dets) if i not in matched_low_indices]

        # 4. Handle Unmatched Detections (Track Birth)
        # A. High-confidence detections create confirmed tracks
        for det in unmatched_high_dets:
            self._spawn_new_track(det, frame_idx, TrackStatus.CONFIRMED, dt=current_dt)

        # B. Low-confidence detections may create TENTATIVE tracks if supported by zone/skeleton
        for det in unmatched_low_dets:
            if self._is_qualified_for_tentative_birth(det, zone_manager, camera_id, frame_shape):
                self._spawn_new_track(det, frame_idx, TrackStatus.TENTATIVE, dt=current_dt)

        # 5. Handle Unmatched Tracks (Coasting, Grace & Purging)
        for trk in unmatched_tracks:
            if trk.status == TrackStatus.TENTATIVE:
                # Tentative tracks missed before confirmation are pruned immediately
                trk.status = TrackStatus.DELETED
            else:
                trk.status = TrackStatus.COASTING
                trk.dropout_gap_frames += 1
                trk.dropout_seconds += current_dt
                trk.is_matched_this_frame = False

                # Let the track's temporal tracker know this is a dropout frame (Freeze-in-grace)
                trk.temporal_tracker.update(
                    frame_idx=frame_idx,
                    event_classification="NO_DETECTION",
                    posture="NO_DETECTION",
                    has_person=False,
                    dt=current_dt,
                )
                trk.temporal_state = trk.temporal_tracker.state

                # Check track expiration timeout
                if trk.dropout_seconds > self.max_lost_seconds:
                    trk.status = TrackStatus.DELETED

        # 6. Purge Deleted Tracks
        self.tracks = {t_id: t for t_id, t in self.tracks.items() if t.status != TrackStatus.DELETED}

        # 7. Return Active Tracks (Sorted by track_id)
        active_output = [t for t in self.tracks.values() if t.status in (TrackStatus.CONFIRMED, TrackStatus.TENTATIVE, TrackStatus.COASTING)]
        active_output.sort(key=lambda t: t.track_id)
        return active_output

    def _update_track_with_detection(
        self,
        track: TrackedPerson,
        det: PersonDetection,
        frame_idx: int,
        dt: float,
    ) -> None:
        """Updates an existing track with a matched detection proposal."""
        track.box = det.box.copy()
        track.confidence = float(det.confidence)
        track.keypoints = det.keypoints.copy()
        track.dropout_gap_frames = 0
        track.dropout_seconds = 0.0
        track.total_detected_frames += 1
        track.last_frame_seen = frame_idx
        track.is_matched_this_frame = True

        if track.status == TrackStatus.TENTATIVE:
            track.consecutive_matched_frames += 1
            track.consecutive_matched_seconds += dt
            if (
                track.consecutive_matched_frames >= self.tentative_promotion_frames
                and track.consecutive_matched_seconds >= (self.tentative_promotion_seconds - 1e-4)
            ):
                track.status = TrackStatus.CONFIRMED
                logger.info(
                    f"Tentative Track #{track.track_id} promoted to CONFIRMED at frame {frame_idx} "
                    f"(conf={track.confidence:.2f}, consecutive={track.consecutive_matched_frames}, "
                    f"matched_sec={track.consecutive_matched_seconds:.3f}s)."
                )
        elif track.status == TrackStatus.COASTING:
            track.status = TrackStatus.CONFIRMED

    def _is_degenerate_clutter(self, det: PersonDetection) -> bool:
        """Validates whether a proposal is degenerate inanimate clutter or furniture hallucination."""
        kpts = det.keypoints
        if kpts is None or len(kpts) < 17:
            return True
        valid_mask = kpts[:, 2] >= 0.20
        # If very few valid keypoints despite high confidence, check degenerate cluster
        if np.sum(valid_mask) < 2:
            return True
        pts = kpts[valid_mask, :2]
        span_y = float(np.ptp(pts[:, 1]))
        span_x = float(np.ptp(pts[:, 0]))
        box_h = max(1.0, float(det.box[3] - det.box[1]))
        box_w = max(1.0, float(det.box[2] - det.box[0]))
        if span_y < 0.04 * box_h and span_x < 0.04 * box_w:
            return True
        return False

    def _is_qualified_for_tentative_birth(
        self,
        det: PersonDetection,
        zone_manager: Optional[ZoneManager],
        camera_id: Optional[str],
        frame_shape: Tuple[int, int],
    ) -> bool:
        """
        Determines whether a low-confidence proposal qualifies for tentative track creation.
        Requires skeletal keypoint support and location in FLOOR_ZONE.
        """
        kpts = det.keypoints
        valid_kpts_count = int(np.sum(kpts[:, 2] >= 0.20)) if kpts is not None and len(kpts) == 17 else 0
        aspect_ratio = det.width / max(1.0, det.height)

        # Must have horizontal shape or partial skeletal articulation
        has_structural_support = (aspect_ratio >= 1.15) or (valid_kpts_count >= 4)
        if not has_structural_support:
            return False

        # If zone manager available, check if centroid falls inside FLOOR_ZONE
        if zone_manager is not None and camera_id is not None and camera_id in zone_manager.camera_configs:
            z_res = zone_manager.classify_zone(
                camera_id=camera_id,
                posture="LYING",
                keypoints=det.keypoints,
                box=det.box,
                frame_dimensions=(frame_shape[1], frame_shape[0]),
            )
            if z_res.zone_type != ZoneType.FLOOR_ZONE:
                return False

        return True

    def _spawn_new_track(
        self,
        det: PersonDetection,
        frame_idx: int,
        status: TrackStatus,
        dt: Optional[float] = None,
    ) -> TrackedPerson:
        """Initializes a new track with independent smoother and temporal tracker instances."""
        t_id = self.next_track_id
        self.next_track_id += 1

        current_dt = float(dt) if (dt is not None and dt > 0.0) else (1.0 / self.effective_fps)

        trk = TrackedPerson(
            track_id=t_id,
            status=status,
            box=det.box.copy(),
            confidence=float(det.confidence),
            keypoints=det.keypoints.copy(),
            posture_smoother=PostureSmoother(window_size=self.smoothing_window),
            temporal_tracker=TemporalStateTracker(config=self.tracker_config),
            first_frame_seen=frame_idx,
            last_frame_seen=frame_idx,
            consecutive_matched_frames=1,
            consecutive_matched_seconds=0.0,
            is_matched_this_frame=True,
        )
        self.tracks[t_id] = trk
        return trk

