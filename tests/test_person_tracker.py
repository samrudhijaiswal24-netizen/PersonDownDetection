"""
Unit Tests for Multi-Person Spatial-Temporal Tracking and Evaluation Architecture.

Tests:
1. Video starts with person already lying on the floor (Tentative track birth -> Consecutive frame promotion -> Confirmed alert).
2. Incorrect container FPS metadata (MCFD 120-to-30 FPS correction and physical seconds invariance).
3. Sudden fall with rapid aspect-ratio expansion and dynamic search radius gating.
4. Crossing people and nearby static furniture disambiguation.
5. Dropout safety and alert deactivation bounds (Freeze-in-grace -> Downgrade to UNKNOWN -> Reset to NORMAL -> Purge).
6. Two-tier association: Established track rescued by low-confidence detection pool (0.12 - 0.34).
7. Invalid Hungarian associations gated safely.
"""

from pathlib import Path
import numpy as np
import pytest

from src.core.pose_detector import PersonDetection
from src.core.posture_classifier import PostureType
from src.core.spatial_zones import ZoneManager, ZoneType, ZoneEventClassification
from src.core.temporal_tracker import TemporalState, TemporalTrackerConfig, TemporalStateTracker
from src.core.person_tracker import (
    TrackedPerson,
    MultiPersonTracker,
    TrackStatus,
    compute_iou,
    resolve_stream_timebase,
    GATING_MAX_COST,
)


def make_dummy_keypoints(y_offset: float = 200.0, is_horizontal: bool = False) -> np.ndarray:
    """Generates synthetic 17-keypoint COCO array with valid shoulders and hips."""
    kpts = np.zeros((17, 3), dtype=np.float32)
    if is_horizontal:
        # Lying horizontally: shoulders at x=150, hips at x=250
        kpts[5] = [150.0, y_offset, 0.85]   # left shoulder
        kpts[6] = [150.0, y_offset + 10, 0.85]  # right shoulder
        kpts[11] = [250.0, y_offset, 0.80]  # left hip
        kpts[12] = [250.0, y_offset + 10, 0.80] # right hip
        kpts[13] = [320.0, y_offset, 0.75]  # left knee
        kpts[15] = [390.0, y_offset, 0.75]  # left ankle
    else:
        # Standing upright: shoulders at y=100, hips at y=200
        kpts[5] = [140.0, y_offset - 80, 0.90]
        kpts[6] = [180.0, y_offset - 80, 0.90]
        kpts[11] = [145.0, y_offset, 0.85]
        kpts[12] = [175.0, y_offset, 0.85]
        kpts[13] = [145.0, y_offset + 90, 0.80]
        kpts[15] = [145.0, y_offset + 180, 0.78]
    return kpts


class TestMultiPersonTrackerCore:
    """Core tracking, association, and dynamic search radius tests."""

    def test_two_tier_association_rescues_low_confidence_fall(self):
        """
        An established track drops from conf 0.85 to conf 0.14 upon falling.
        Second-tier association must match the low-conf box to the existing track.
        """
        tracker = MultiPersonTracker(effective_fps=30.0)
        frame_shape = (480, 720)

        # Frame 0: Upright standing person detected with high confidence (0.85)
        det_upright = PersonDetection(
            box=np.array([120.0, 100.0, 200.0, 380.0], dtype=np.float32),
            confidence=0.85,
            keypoints=make_dummy_keypoints(y_offset=200.0, is_horizontal=False),
        )
        tracks_f0 = tracker.update([det_upright], frame_idx=0, frame_shape=frame_shape)
        assert len(tracks_f0) == 1
        assert tracks_f0[0].track_id == 1
        assert tracks_f0[0].status == TrackStatus.CONFIRMED

        # Frame 1: Person collapses, detector confidence drops to 0.14 (in D_low)
        det_fallen = PersonDetection(
            box=np.array([110.0, 280.0, 380.0, 390.0], dtype=np.float32),
            confidence=0.14,
            keypoints=make_dummy_keypoints(y_offset=340.0, is_horizontal=True),
        )
        tracks_f1 = tracker.update([det_fallen], frame_idx=1, frame_shape=frame_shape)
        assert len(tracks_f1) == 1
        # Crucial: Must be assigned to Track 1, NOT a new track!
        assert tracks_f1[0].track_id == 1
        assert tracks_f1[0].confidence == pytest.approx(0.14, abs=1e-3)
        assert tracks_f1[0].is_matched_this_frame is True

    def test_dynamic_search_radius_expansion_on_sudden_fall(self):
        """
        Sudden fall flips aspect ratio and drops centroid.
        Asserts R_eff expands from base 0.15 towards 0.25+ and match succeeds.
        """
        tracker = MultiPersonTracker(base_search_radius=0.15, max_search_radius=0.30)
        frame_shape = (480, 720)

        det_standing = PersonDetection(
            box=np.array([200.0, 80.0, 270.0, 360.0], dtype=np.float32),  # W/H = 70/280 = 0.25
            confidence=0.90,
            keypoints=make_dummy_keypoints(y_offset=180.0, is_horizontal=False),
        )
        tracks = tracker.update([det_standing], frame_idx=0, frame_shape=frame_shape)
        trk = tracks[0]

        # Simulate sudden collapse: centroid drops from y=220 to y=330, AR expands to 1.70
        det_collapsed = PersonDetection(
            box=np.array([180.0, 270.0, 450.0, 390.0], dtype=np.float32),  # W/H = 270/120 = 2.25
            confidence=0.88,
            keypoints=make_dummy_keypoints(y_offset=330.0, is_horizontal=True),
        )

        r_eff = tracker.compute_dynamic_search_radius(trk, det_collapsed, frame_shape)
        assert r_eff > 0.20, f"Expected expanded radius, got {r_eff}"

        # Update and verify identity continuity
        tracks_f1 = tracker.update([det_collapsed], frame_idx=1, frame_shape=frame_shape)
        assert len(tracks_f1) == 1
        assert tracks_f1[0].track_id == 1
        assert tracks_f1[0].aspect_ratio >= 2.0

    def test_crossing_people_and_nearby_furniture(self):
        """
        Two crossing persons near a stationary office chair.
        Verifies:
        1. Chair maintains an independent Track ID throughout.
        2. Crossing persons do not bind to the chair track.
        """
        tracker = MultiPersonTracker()
        frame_shape = (480, 720)

        # Initial setup: Person 1 at x=100 moving right, Person 2 at x=500 moving left, Chair static at (300, 150)
        det_chair = PersonDetection(
            box=np.array([270.0, 100.0, 340.0, 240.0], dtype=np.float32),
            confidence=0.82,
            keypoints=np.zeros((17, 3), dtype=np.float32),
        )
        det_p1 = PersonDetection(
            box=np.array([100.0, 250.0, 170.0, 420.0], dtype=np.float32),
            confidence=0.88,
            keypoints=make_dummy_keypoints(y_offset=330.0),
        )
        det_p2 = PersonDetection(
            box=np.array([500.0, 250.0, 570.0, 420.0], dtype=np.float32),
            confidence=0.88,
            keypoints=make_dummy_keypoints(y_offset=330.0),
        )

        tracks_0 = tracker.update([det_chair, det_p1, det_p2], frame_idx=0, frame_shape=frame_shape)
        assert len(tracks_0) == 3
        chair_id = tracks_0[0].track_id
        p1_id = tracks_0[1].track_id
        p2_id = tracks_0[2].track_id

        # Frame 1: People take a step forward (15px displacement, natural walking velocity)
        det_chair_1 = PersonDetection(
            box=np.array([270.0, 100.0, 340.0, 240.0], dtype=np.float32),  # Stationary
            confidence=0.82,
            keypoints=np.zeros((17, 3), dtype=np.float32),
        )
        det_p1_1 = PersonDetection(
            box=np.array([115.0, 250.0, 185.0, 420.0], dtype=np.float32),  # P1 moved right +15px
            confidence=0.85,
            keypoints=make_dummy_keypoints(y_offset=330.0),
        )
        det_p2_1 = PersonDetection(
            box=np.array([485.0, 250.0, 555.0, 420.0], dtype=np.float32),  # P2 moved left -15px
            confidence=0.85,
            keypoints=make_dummy_keypoints(y_offset=330.0),
        )

        tracks_1 = tracker.update([det_chair_1, det_p1_1, det_p2_1], frame_idx=1, frame_shape=frame_shape)
        assert len(tracks_1) == 3

        # Confirm chair track ID was strictly preserved and not swapped
        t_chair = next(t for t in tracks_1 if t.track_id == chair_id)
        assert t_chair.y1 == pytest.approx(100.0, abs=2.0)
        assert t_chair.status == TrackStatus.CONFIRMED

        t_p1 = next(t for t in tracks_1 if t.track_id == p1_id)
        assert t_p1.x1 == pytest.approx(115.0, abs=1.0)

        t_p2 = next(t for t in tracks_1 if t.track_id == p2_id)
        assert t_p2.x1 == pytest.approx(485.0, abs=1.0)

    def test_gated_hungarian_association_rejects_distant_detection(self):
        """A proposal on the opposite side of the screen must not match an existing track."""
        tracker = MultiPersonTracker()
        frame_shape = (480, 720)

        # Track 1 at top-left
        det1 = PersonDetection(
            box=np.array([20.0, 20.0, 80.0, 150.0], dtype=np.float32),
            confidence=0.85,
            keypoints=make_dummy_keypoints(y_offset=80.0),
        )
        tracker.update([det1], frame_idx=0, frame_shape=frame_shape)

        # Next frame: Detection appears at bottom-right (x=600, y=380)
        det_distant = PersonDetection(
            box=np.array([600.0, 380.0, 680.0, 460.0], dtype=np.float32),
            confidence=0.85,
            keypoints=make_dummy_keypoints(y_offset=420.0),
        )
        tracks = tracker.update([det_distant], frame_idx=1, frame_shape=frame_shape)

        # Must spawn Track 2; Track 1 must enter COASTING
        assert len(tracks) == 2
        t1 = next(t for t in tracks if t.track_id == 1)
        t2 = next(t for t in tracks if t.track_id == 2)
        assert t1.status == TrackStatus.COASTING
        assert t2.status == TrackStatus.CONFIRMED


class TestTentativeTrackAndPreExistingLying:
    """Tests for low-confidence track birth and pre-existing collapsed subject monitoring."""

    def test_video_starts_with_person_already_lying(self):
        """
        Frame 0 opens with a pre-existing collapsed human on the floor (conf 0.22).
        Verifies:
        1. Low-conf proposal creates a TENTATIVE track.
        2. TENTATIVE track is masked from triggering alerts during frames 0-4.
        3. Frame 5 (K=5 matched frames) promotes track to CONFIRMED.
        4. Once confirmed, floor persistence accumulates and promotes to PERSON_DOWN_CANDIDATE at 1.5s.
        """
        cfg = TemporalTrackerConfig(fps=30.0, persistence_seconds=1.5, min_evidence_ratio=0.65)
        tracker = MultiPersonTracker(
            tracker_config=cfg,
            tentative_promotion_frames=5,
            effective_fps=30.0,
        )
        frame_shape = (480, 720)

        det_lying = PersonDetection(
            box=np.array([150.0, 320.0, 480.0, 410.0], dtype=np.float32),  # W/H = 330/90 = 3.66
            confidence=0.22,  # Low confidence proposal!
            keypoints=make_dummy_keypoints(y_offset=360.0, is_horizontal=True),
        )

        # Frame 0: Spawn tentative track
        tracks_f0 = tracker.update([det_lying], frame_idx=0, frame_shape=frame_shape)
        assert len(tracks_f0) == 1
        t0 = tracks_f0[0]
        assert t0.status == TrackStatus.TENTATIVE
        assert t0.is_active_candidate is False
        assert t0.is_confirmed is False
        assert t0.consecutive_matched_frames == 1
        assert t0.consecutive_matched_seconds == 0.0

        # Frames 1-7: Update as tentative. At frame 4, 5 consecutive frames are reached,
        # but only 4/30 = 0.133s has elapsed (< 0.25s required observation time). Must remain TENTATIVE!
        # At frame 7, 8 consecutive frames are reached, but 7/30 = 0.233s < 0.25s. Must remain TENTATIVE!
        for f in range(1, 8):
            t_list = tracker.update([det_lying], frame_idx=f, frame_shape=frame_shape)
            assert t_list[0].status == TrackStatus.TENTATIVE
            assert t_list[0].consecutive_matched_frames == f + 1
            if f == 4:
                # Exactly 5 consecutive frames, but verified seconds (4/30 = 0.133s) < 0.25s
                assert t_list[0].consecutive_matched_frames == 5
                assert t_list[0].consecutive_matched_seconds < 0.25
            elif f == 7:
                # 8 consecutive frames, but verified seconds (7/30 = 0.233s) < 0.25s
                assert t_list[0].consecutive_matched_frames == 8
                assert t_list[0].consecutive_matched_seconds < 0.25

        # Frame 8: 9th consecutive matched frame reaches 8/30 = 0.267s >= 0.25s AND >= 5 frames -> Promotes to CONFIRMED!
        t_list_f8 = tracker.update([det_lying], frame_idx=8, frame_shape=frame_shape)
        t8 = t_list_f8[0]
        assert t8.status == TrackStatus.CONFIRMED
        assert t8.is_confirmed is True
        assert t8.consecutive_matched_frames == 9
        assert t8.consecutive_matched_seconds >= 0.25

        # Now simulate confirmed floor-lying frames until persistence requirement (1.5s = 46 frames: 45 intervals @ 30 FPS)
        for f in range(9, 56):
            t_list = tracker.update([det_lying], frame_idx=f, frame_shape=frame_shape)
            trk = t_list[0]
            # Update temporal state for this confirmed track
            t_upd = trk.temporal_tracker.update(
                frame_idx=f,
                event_classification="FLOOR_LYING_CANDIDATE",
                posture="LYING",
                has_person=True,
                zone_type="FLOOR_ZONE",
                dt=1.0 / 30.0,
            )
            trk.temporal_state = t_upd.state

        # At frame 55 (47 floor frames observed, 46 intervals), track must be in PERSON_DOWN_CANDIDATE!
        final_track = tracker.tracks[1]
        assert final_track.temporal_state == TemporalState.PERSON_DOWN_CANDIDATE
        assert final_track.is_active_candidate is True


class TestDropoutSafetyAndAlertDeactivation:
    """Tests for bounded dropout grace and alert deactivation upon disappearance."""

    def test_short_dropout_freezes_timer_and_does_not_modify_evidence_window(self):
        """
        Targeted Test:
        - A short dropout does not modify the evidence_window.
        - A short dropout does not advance the floor timer.
        - Evidence remains unchanged during the grace period.
        """
        cfg = TemporalTrackerConfig(fps=30.0, persistence_seconds=1.5, max_dropout_grace_seconds=0.5)
        tracker = TemporalStateTracker(config=cfg)

        # Feed 20 floor lying frames
        for f in range(20):
            tracker.update(f, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        initial_evidence_len = len(tracker.evidence_window)
        initial_evidence_list = list(tracker.evidence_window)
        initial_floor_time = tracker.elapsed_down_seconds
        initial_floor_frames = tracker.consecutive_floor_frames

        assert initial_evidence_len == 20
        assert initial_floor_frames == 20
        assert initial_floor_time == pytest.approx(19.0 / 30.0, abs=1e-4)
        assert initial_evidence_list == [1] * 20

        # Feed 8 dropout frames (missing detections, within 0.5s grace)
        for f in range(20, 28):
            upd = tracker.update(f, "NORMAL_ACTIVITY", "NO_DETECTION", False, None)
            assert upd.state == TemporalState.POSSIBLE_PERSON_DOWN
            assert upd.details.get("state_memory") == "holding_within_grace"

            # 1. Evidence window must NOT be modified (no 0 or 1 appended)
            assert len(tracker.evidence_window) == initial_evidence_len
            assert list(tracker.evidence_window) == initial_evidence_list

            # 2. Floor timer must be frozen (does NOT advance)
            assert tracker.elapsed_down_seconds == pytest.approx(initial_floor_time, abs=1e-4)
            assert tracker.consecutive_floor_frames == initial_floor_frames

    def test_dropout_grace_scenario_25_floor_14_dropout_6_floor(self):
        """
        Targeted Scenario: 25 floor + 14 dropout + 6 floor:
        - 25 floor frames (0.833s)
        - 14 dropout frames (0.467s <= 0.5s grace)
        - 6 floor frames (total 31 observed floor frames = 1.033s)
        Asserts:
        - Person is NOT promoted after only 31 observed floor frames.
        - Promotion occurs only after required 45 verified floor observations (1.5s).
        """
        cfg = TemporalTrackerConfig(fps=30.0, persistence_seconds=1.5, max_dropout_grace_seconds=0.5)
        tracker = TemporalStateTracker(config=cfg)

        # 1. Feed 25 floor frames (24 intervals = 0.800s)
        for f in range(25):
            tracker.update(f, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        # 2. Feed 14 dropout frames within grace
        for f in range(25, 39):
            upd = tracker.update(f, "NORMAL_ACTIVITY", "NO_DETECTION", False, None)
            assert upd.state == TemporalState.POSSIBLE_PERSON_DOWN
            assert len(tracker.evidence_window) == 25
            assert tracker.consecutive_floor_frames == 25
            assert tracker.elapsed_down_seconds == pytest.approx(24.0 / 30.0, abs=1e-4)

        # 3. Feed 6 floor frames (total 31 observed floor frames = 30 intervals = 1.000s)
        for f in range(39, 45):
            tracker.update(f, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        # Assert: NOT promoted after only 31 observed floor frames!
        assert tracker.state == TemporalState.POSSIBLE_PERSON_DOWN
        assert tracker.total_candidate_events_triggered == 0
        assert tracker.consecutive_floor_frames == 31
        assert len(tracker.evidence_window) == 31
        assert tracker.elapsed_down_seconds == pytest.approx(30.0 / 30.0, abs=1e-4)

        # 4. Feed remaining 15 floor frames to achieve full 46 verified floor observations (45 intervals = 1.5s)
        for f in range(45, 60):
            tracker.update(f, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        # Assert: Promoted only after verified observation duration and evidence ratio satisfied
        assert tracker.state == TemporalState.PERSON_DOWN_CANDIDATE
        assert tracker.total_candidate_events_triggered == 1
        assert tracker.consecutive_floor_frames == 46
        assert tracker.elapsed_down_seconds >= 1.5 - 1e-4
        assert len(tracker.evidence_window) == 45

    def test_dropout_safety_alert_deactivation(self):
        """
        Track 1 is in active PERSON_DOWN_CANDIDATE alert state.
        Person is suddenly occluded/removed:
        1. Frames 1-15 (t <= 0.5s): Alert is held within grace; floor timer and evidence window are frozen.
        2. Frame 16 (t = 0.53s): State downgrades to UNKNOWN (alert deactivated!).
        3. Frame 46 (t = 1.53s): State resets to NORMAL and evidence window clears.
        4. Frame 61 (t = 2.03s): Track is deleted.
        """
        cfg = TemporalTrackerConfig(
            fps=30.0,
            persistence_seconds=1.5,
            max_dropout_grace_seconds=0.5,   # 15 frames
            max_disappearance_seconds=1.5,  # 45 frames
        )
        tracker = MultiPersonTracker(
            tracker_config=cfg,
            max_lost_seconds=2.0,            # 60 frames
            effective_fps=30.0,
        )
        frame_shape = (480, 720)

        # 1. Initialize track directly into confirmed candidate state
        det = PersonDetection(
            box=np.array([200.0, 300.0, 450.0, 400.0], dtype=np.float32),
            confidence=0.88,
            keypoints=make_dummy_keypoints(y_offset=350.0, is_horizontal=True),
        )
        tracker.update([det], frame_idx=0, frame_shape=frame_shape)
        trk = tracker.tracks[1]

        # Feed 46 floor lying frames to achieve PERSON_DOWN_CANDIDATE (45 intervals @ 30 FPS = 1.50s)
        for f in range(1, 47):
            tracker.update([det], frame_idx=f, frame_shape=frame_shape)
            trk.temporal_tracker.update(f, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE", dt=1.0/30.0)
            trk.temporal_state = trk.temporal_tracker.state

        assert trk.temporal_state == TemporalState.PERSON_DOWN_CANDIDATE
        assert trk.temporal_tracker.elapsed_down_seconds >= 1.5
        assert len(trk.temporal_tracker.evidence_window) == 45
        assert list(trk.temporal_tracker.evidence_window) == [1] * 45

        # 2. Sudden Disappearance (0 detections passed)
        # Frames 1-15 of dropout: held within grace period
        for f in range(47, 62):
            tracker.update([], frame_idx=f, frame_shape=frame_shape, dt=1.0/30.0)
            assert trk.status == TrackStatus.COASTING
            assert trk.temporal_state == TemporalState.PERSON_DOWN_CANDIDATE
            # Verify evidence window and floor timer remain frozen during grace
            assert len(trk.temporal_tracker.evidence_window) == 45
            assert list(trk.temporal_tracker.evidence_window) == [1] * 45
            assert trk.temporal_tracker.elapsed_down_seconds == pytest.approx(1.5, abs=1e-3)

        # 3. Frame 62 (16th dropout frame, t = 0.533s > 0.5s): Grace expired -> Downgrade to UNKNOWN
        tracker.update([], frame_idx=62, frame_shape=frame_shape, dt=1.0/30.0)
        assert trk.temporal_state == TemporalState.UNKNOWN
        assert trk.is_active_candidate is False  # Alert successfully deactivated!

        # 4. Frame 92 (46th dropout frame, t = 1.533s > 1.5s): Disappearance expired -> Reset to NORMAL
        for f in range(63, 93):
            tracker.update([], frame_idx=f, frame_shape=frame_shape, dt=1.0/30.0)

        assert trk.temporal_state == TemporalState.NORMAL
        assert len(trk.temporal_tracker.evidence_window) == 0

        # 5. Frame 108 (61st dropout frame, t = 2.033s > 2.0s): Max lost exceeded -> Track purged
        for f in range(93, 109):
            tracker.update([], frame_idx=f, frame_shape=frame_shape, dt=1.0/30.0)

        assert 1 not in tracker.tracks


class TestTimebaseAndFPSNormalization:
    """Tests for stream FPS normalization and dataset anomaly corrections."""

    def test_incorrect_container_fps_metadata(self):
        """
        OpenCV container reports 120 FPS, but MCFD Technical Report 1350 is 30 FPS.
        Asserts resolve_stream_timebase corrects MCFD framerate to 30.0 FPS.
        """
        # MCFD video with 120.0 container header -> corrected to 30.0
        fps_mcfd = resolve_stream_timebase(
            video_path=Path("data/samples/mcfd/mcfd_chute02_cam1.avi"),
            container_fps=120.0,
        )
        assert fps_mcfd == 30.0

        # Standard video with legitimate 25.0 FPS
        fps_standard = resolve_stream_timebase(
            video_path=Path("hospital_hallway_cam.mp4"),
            container_fps=25.0,
        )
        assert fps_standard == 25.0

    def test_explicitly_validated_non_mcfd_120_fps_metadata_is_preserved(self):
        """
        Explicitly validated metadata_fps must be preserved, including high-speed rates (>60 FPS).
        """
        # High-speed camera with explicitly validated 120 FPS
        fps_120 = resolve_stream_timebase(
            video_path=Path("high_speed_fall_test.mp4"),
            metadata_fps=120.0,
        )
        assert fps_120 == 120.0

        # Extreme high-speed camera with validated 240 FPS
        fps_240 = resolve_stream_timebase(
            video_path=Path("sports_biomechanics_cam.mp4"),
            metadata_fps=240.0,
        )
        assert fps_240 == 240.0

    def test_genuine_non_mcfd_high_fps_container_not_silently_changed_to_30(self):
        """
        Genuine high-FPS non-MCFD streams must preserve container FPS and not be silently converted to 30 FPS.
        """
        # Genuine 60 FPS security camera
        fps_60 = resolve_stream_timebase(
            video_path=Path("security_lobby_60fps.mp4"),
            container_fps=60.0,
        )
        assert fps_60 == 60.0

        # Genuine 100 FPS industrial surveillance
        fps_100 = resolve_stream_timebase(
            video_path=Path("factory_floor_100fps.mp4"),
            container_fps=100.0,
        )
        assert fps_100 == 100.0

        # Genuine 120 FPS camera on non-MCFD stream
        fps_120 = resolve_stream_timebase(
            video_path=Path("corridor_highspeed_120fps.mp4"),
            container_fps=120.0,
        )
        assert fps_120 == 120.0

    def test_missing_and_invalid_fps_metadata_handled_safely(self):
        """
        Missing (None), invalid (<=0, NaN, inf), or unphysical (>300 FPS) metadata safely defaults to 30.0 FPS.
        """
        assert resolve_stream_timebase(video_path=None, container_fps=None) == 30.0
        assert resolve_stream_timebase(container_fps=0.0) == 30.0
        assert resolve_stream_timebase(container_fps=-25.0) == 30.0
        assert resolve_stream_timebase(container_fps=float("nan")) == 30.0
        assert resolve_stream_timebase(container_fps=float("inf")) == 30.0
        assert resolve_stream_timebase(container_fps=9999.0) == 30.0
        assert resolve_stream_timebase(metadata_fps=float("nan")) == 30.0

    def test_seconds_based_persistence_invariance_across_frame_rates(self):
        """
        Persistence requirement is 1.5 seconds.
        At 15 FPS: Requires 23 frames.
        At 60 FPS: Requires 90 frames.
        Both require exactly 1.5 real seconds.
        """
        cfg_15 = TemporalTrackerConfig(fps=15.0, persistence_seconds=1.5)
        cfg_60 = TemporalTrackerConfig(fps=60.0, persistence_seconds=1.5)

        assert cfg_15.persistence_frames == 22
        assert cfg_60.persistence_frames == 90

        tracker_15 = TemporalStateTracker(config=cfg_15)
        tracker_60 = TemporalStateTracker(config=cfg_60)

        # Feed 1.5 seconds at 15 FPS (24 frames = 23 intervals = 1.533s >= 1.5s)
        for i in range(24):
            tracker_15.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE", dt=1.0/15.0)

        # Feed 1.5 seconds at 60 FPS (91 frames = 90 intervals = 1.500s >= 1.5s)
        for i in range(91):
            tracker_60.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE", dt=1.0/60.0)

        assert tracker_15.state == TemporalState.PERSON_DOWN_CANDIDATE
        assert tracker_60.state == TemporalState.PERSON_DOWN_CANDIDATE
        assert tracker_15.elapsed_down_seconds >= 1.5 - 1e-4
        assert tracker_60.elapsed_down_seconds >= 1.5 - 1e-4
