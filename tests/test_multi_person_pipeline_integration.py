"""
Comprehensive Integration Test Suite for Phase 2 Multi-Person Pipeline.

Tests:
1. Multi-person independent temporal states.
2. Crossing trajectories and track ID stability.
3. Tentative track confirmation gates (physical-time + consecutive frames).
4. Furniture/chair clutter alongside a fallen person (no alert suppression).
5. Temporary dropout for one person while another continues updating.
6. MCFD vs genuine non-MCFD FPS resolution and conflict handling.
7. Concurrent video jobs and state isolation.
8. Hazard-based primary subject selection hierarchy.
9. Discrete candidate event logging with track_id and required metadata.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pytest

from src.core.pose_detector import PersonDetection
from src.core.posture_classifier import PostureClassifier, PostureType
from src.core.spatial_zones import ZoneManager, ZoneType, ZoneEventClassification
from src.core.temporal_tracker import (
    TemporalState,
    TemporalStateTracker,
    TemporalTrackerConfig,
)
from src.core.person_tracker import (
    MultiPersonTracker,
    TrackedPerson,
    TrackStatus,
    resolve_stream_timebase,
    select_primary_subject,
)
from src.pipeline.person_down_pipeline import (
    PersonDownPipeline,
    DetectedCandidateEvent,
)


def make_keypoints(
    cx: float = 300.0,
    cy: float = 200.0,
    is_horizontal: bool = False,
    conf: float = 0.90,
) -> np.ndarray:
    """Helper to synthesize valid 17 COCO keypoints."""
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[:, 2] = conf

    if is_horizontal:
        # Lying horizontally: head left, hips center, feet right
        kpts[0] = [cx - 60, cy, conf]      # nose
        kpts[5] = [cx - 30, cy - 10, conf] # l_shoulder
        kpts[6] = [cx - 30, cy + 10, conf] # r_shoulder
        kpts[11] = [cx, cy - 10, conf]     # l_hip
        kpts[12] = [cx, cy + 10, conf]     # r_hip
        kpts[13] = [cx + 30, cy - 10, conf]# l_knee
        kpts[14] = [cx + 30, cy + 10, conf]# r_knee
        kpts[15] = [cx + 60, cy - 10, conf]# l_ankle
        kpts[16] = [cx + 60, cy + 10, conf]# r_ankle
    else:
        # Standing vertically: head top, feet bottom
        kpts[0] = [cx, cy - 70, conf]      # nose
        kpts[5] = [cx - 15, cy - 40, conf] # l_shoulder
        kpts[6] = [cx + 15, cy - 40, conf] # r_shoulder
        kpts[11] = [cx - 12, cy, conf]     # l_hip
        kpts[12] = [cx + 12, cy, conf]     # r_hip
        kpts[13] = [cx - 12, cy + 40, conf]# l_knee
        kpts[14] = [cx + 12, cy + 40, conf]# r_knee
        kpts[15] = [cx - 12, cy + 80, conf]# l_ankle
        kpts[16] = [cx + 12, cy + 80, conf]# r_ankle

    return kpts


class TestMultiPersonIndependentStates:
    """Verifies that multiple people in the same frame maintain completely isolated states."""

    def test_two_people_independent_temporal_states(self):
        """
        Two people in frame:
        Person 1: Lying on the floor (accumulates floor persistence).
        Person 2: Standing upright on the floor (normal activity).
        Verifies Person 1 promotes to CANDIDATE while Person 2 stays NORMAL.
        """
        cfg = TemporalTrackerConfig(fps=30.0, persistence_seconds=1.5, min_evidence_ratio=0.65)
        tracker = MultiPersonTracker(tracker_config=cfg, effective_fps=30.0)
        classifier = PostureClassifier()
        frame_shape = (480, 720)

        det_lying = PersonDetection(
            box=np.array([100.0, 300.0, 300.0, 380.0], dtype=np.float32),
            confidence=0.85,
            keypoints=make_keypoints(cx=200.0, cy=340.0, is_horizontal=True),
        )
        det_standing = PersonDetection(
            box=np.array([450.0, 150.0, 530.0, 420.0], dtype=np.float32),
            confidence=0.90,
            keypoints=make_keypoints(cx=490.0, cy=280.0, is_horizontal=False),
        )

        for f in range(50):  # 50 frames @ 30 FPS = 1.67s > 1.5s persistence
            tracks = tracker.update([det_lying, det_standing], frame_idx=f, frame_shape=frame_shape)
            assert len(tracks) == 2

            for trk in tracks:
                p_res = classifier.classify(trk.keypoints, trk.box)
                p_res = trk.posture_smoother.update(p_res)
                trk.posture = p_res.label
                trk.posture_confidence = p_res.confidence

                event_class = "FLOOR_LYING_CANDIDATE" if trk.posture == "LYING" else "NORMAL_ACTIVITY"
                t_upd = trk.temporal_tracker.update(
                    frame_idx=f,
                    event_classification=event_class,
                    posture=trk.posture,
                    has_person=True,
                    zone_type="FLOOR_ZONE",
                    dt=1.0 / 30.0,
                )
                trk.temporal_state = t_upd.state
                trk.elapsed_down_seconds = t_upd.elapsed_down_seconds

        # Find the two tracks
        t_lying = next(t for t in tracks if t.posture == "LYING")
        t_standing = next(t for t in tracks if t.posture == "STANDING")

        assert t_lying.temporal_state == TemporalState.PERSON_DOWN_CANDIDATE
        assert t_lying.is_active_candidate is True
        assert t_lying.elapsed_down_seconds >= 1.5

        assert t_standing.temporal_state == TemporalState.NORMAL
        assert t_standing.is_active_candidate is False
        assert t_standing.elapsed_down_seconds == 0.0

        # Hazard selection must pick the lying person
        primary = select_primary_subject(tracks)
        assert primary.track_id == t_lying.track_id


class TestCrossingTrajectoriesAndStability:
    """Verifies track identity persistence when trajectories cross and overlap."""

    def test_crossing_trajectories_maintain_unique_ids(self):
        tracker = MultiPersonTracker(effective_fps=30.0)
        frame_shape = (480, 720)

        # Person 1 walks left to right (x=100 -> x=400)
        # Person 2 walks right to left (x=400 -> x=100)
        # At frame 15, both are at x=250 (overlap)
        p1_id = None
        p2_id = None

        for f in range(30):
            p1_x = 100.0 + f * 10.0
            p2_x = 400.0 - f * 10.0

            d1 = PersonDetection(
                box=np.array([p1_x - 30, 200.0, p1_x + 30, 400.0], dtype=np.float32),
                confidence=0.88,
                keypoints=make_keypoints(cx=p1_x, cy=300.0, is_horizontal=False),
            )
            d2 = PersonDetection(
                box=np.array([p2_x - 30, 200.0, p2_x + 30, 400.0], dtype=np.float32),
                confidence=0.86,
                keypoints=make_keypoints(cx=p2_x, cy=300.0, is_horizontal=False),
            )

            tracks = tracker.update([d1, d2], frame_idx=f, frame_shape=frame_shape)
            assert len(tracks) == 2

            if f == 0:
                p1_id = tracks[0].track_id
                p2_id = tracks[1].track_id
                assert p1_id != p2_id

            # Ensure track IDs remained constant throughout the crossing
            curr_ids = {t.track_id for t in tracks}
            assert curr_ids == {p1_id, p2_id}

        # Monotonic track IDs must never have exceeded 2
        assert tracker.next_track_id == 3


class TestTentativeConfirmationGates:
    """Verifies tentative track confirmation requiring both consecutive frames and physical observation time."""

    def test_tentative_requires_both_5_frames_and_025_seconds(self):
        cfg = TemporalTrackerConfig(fps=30.0, persistence_seconds=1.5)
        # At 30 FPS: dt = 0.0333s. 5 frames = 0.167s (< 0.25s). 8 frames = 0.267s (>= 0.25s).
        tracker = MultiPersonTracker(
            tracker_config=cfg,
            tentative_promotion_frames=5,
            tentative_promotion_seconds=0.25,
            effective_fps=30.0,
        )
        frame_shape = (480, 720)

        det = PersonDetection(
            box=np.array([100.0, 300.0, 300.0, 380.0], dtype=np.float32),
            confidence=0.20,  # Low-confidence proposal
            keypoints=make_keypoints(cx=200.0, cy=340.0, is_horizontal=True),
        )

        # Frame 0: Spawn tentative (frame 0 has 0.0s elapsed observation time)
        t = tracker.update([det], frame_idx=0, frame_shape=frame_shape)[0]
        assert t.status == TrackStatus.TENTATIVE
        assert t.consecutive_matched_frames == 1
        assert t.consecutive_matched_seconds == 0.0

        # Frames 1 to 7 (frames seen = 8, elapsed = 7/30 = 0.233s < 0.25s)
        for f in range(1, 8):
            t = tracker.update([det], frame_idx=f, frame_shape=frame_shape)[0]
            assert t.status == TrackStatus.TENTATIVE
            assert t.is_confirmed is False

        # Frame 8 (frames seen = 9, elapsed = 8/30 = 0.267s >= 0.25s and >= 5 frames)
        t = tracker.update([det], frame_idx=8, frame_shape=frame_shape)[0]
        assert t.status == TrackStatus.CONFIRMED
        assert t.is_confirmed is True

    def test_tentative_dropout_before_confirmation_prunes_track(self):
        tracker = MultiPersonTracker(tentative_promotion_frames=5, effective_fps=30.0)
        frame_shape = (480, 720)

        det = PersonDetection(
            box=np.array([100.0, 300.0, 300.0, 380.0], dtype=np.float32),
            confidence=0.20,
            keypoints=make_keypoints(cx=200.0, cy=340.0, is_horizontal=True),
        )

        # 3 matched frames as tentative
        for f in range(3):
            tracks = tracker.update([det], frame_idx=f, frame_shape=frame_shape)
            assert len(tracks) == 1
            assert tracks[0].status == TrackStatus.TENTATIVE

        # Frame 3: Missing detection (dropout before confirmation)
        tracks_missing = tracker.update([], frame_idx=3, frame_shape=frame_shape)
        # Must be pruned immediately, no coasting grace for tentative proposals
        assert len(tracks_missing) == 0
        assert len(tracker.tracks) == 0


class TestClutterAndFallenPersonNonSuppression:
    """Verifies that an office chair / furniture clutter does not suppress a fallen person or produce alerts."""

    def test_furniture_clutter_alongside_fallen_person(self):
        cfg = TemporalTrackerConfig(fps=30.0, persistence_seconds=1.5)
        tracker = MultiPersonTracker(tracker_config=cfg, effective_fps=30.0)
        classifier = PostureClassifier()
        frame_shape = (480, 720)

        # High-confidence office chair clutter with degenerate keypoints
        det_chair = PersonDetection(
            box=np.array([280.0, 100.0, 360.0, 240.0], dtype=np.float32),
            confidence=0.84,  # High confidence false detection!
            keypoints=np.zeros((17, 3), dtype=np.float32),
        )

        # Low-confidence real fallen person on floor
        det_fallen = PersonDetection(
            box=np.array([100.0, 350.0, 340.0, 430.0], dtype=np.float32),
            confidence=0.18,  # Low confidence fallen person!
            keypoints=make_keypoints(cx=220.0, cy=390.0, is_horizontal=True),
        )

        for f in range(50):
            tracks = tracker.update([det_chair, det_fallen], frame_idx=f, frame_shape=frame_shape)
            assert len(tracks) == 2

            for trk in tracks:
                p_res = classifier.classify(trk.keypoints, trk.box, detection_confidence=trk.confidence)
                p_res = trk.posture_smoother.update(p_res)
                trk.posture = p_res.label
                trk.posture_confidence = p_res.confidence

                # Chair is UNVERIFIED_DETECTION, fallen person is LYING
                if trk.posture == "UNVERIFIED_DETECTION":
                    event_class = "NORMAL_ACTIVITY"
                elif trk.posture == "LYING":
                    event_class = "FLOOR_LYING_CANDIDATE"
                else:
                    event_class = "NORMAL_ACTIVITY"

                t_upd = trk.temporal_tracker.update(
                    frame_idx=f,
                    event_classification=event_class,
                    posture=trk.posture,
                    has_person=True,
                    zone_type="FLOOR_ZONE",
                    dt=1.0 / 30.0,
                )
                trk.temporal_state = t_upd.state
                trk.elapsed_down_seconds = t_upd.elapsed_down_seconds

        chair_track = next(t for t in tracks if t.confidence > 0.8)
        fallen_track = next(t for t in tracks if t.confidence < 0.3)

        assert chair_track.posture in ("UNVERIFIED_DETECTION", "UNKNOWN")
        assert chair_track.temporal_state == TemporalState.NORMAL

        assert fallen_track.posture == "LYING"
        assert fallen_track.temporal_state == TemporalState.PERSON_DOWN_CANDIDATE

        # Hazard selection must pick the fallen person despite chair having 0.84 confidence
        primary = select_primary_subject(tracks)
        assert primary.track_id == fallen_track.track_id


class TestDropoutIsolation:
    """Verifies that dropout on one person freezes evidence without affecting other people."""

    def test_one_person_dropout_freezes_while_second_continues(self):
        cfg = TemporalTrackerConfig(fps=30.0, persistence_seconds=1.5)
        tracker = MultiPersonTracker(tracker_config=cfg, effective_fps=30.0)
        classifier = PostureClassifier()
        frame_shape = (480, 720)

        det_p1 = PersonDetection(
            box=np.array([100.0, 300.0, 300.0, 380.0], dtype=np.float32),
            confidence=0.80,
            keypoints=make_keypoints(cx=200.0, cy=340.0, is_horizontal=True),
        )
        det_p2 = PersonDetection(
            box=np.array([450.0, 150.0, 530.0, 420.0], dtype=np.float32),
            confidence=0.88,
            keypoints=make_keypoints(cx=490.0, cy=280.0, is_horizontal=False),
        )

        # 1. 20 frames with both detected
        for f in range(20):
            tracks = tracker.update([det_p1, det_p2], frame_idx=f, frame_shape=frame_shape)
            for trk in tracks:
                p_res = classifier.classify(trk.keypoints, trk.box)
                p_res = trk.posture_smoother.update(p_res)
                trk.posture = p_res.label
                event_c = "FLOOR_LYING_CANDIDATE" if trk.posture == "LYING" else "NORMAL_ACTIVITY"
                t_upd = trk.temporal_tracker.update(f, event_c, trk.posture, True, "FLOOR_ZONE", dt=1.0 / 30.0)
                trk.temporal_state = t_upd.state
                trk.elapsed_down_seconds = t_upd.elapsed_down_seconds

        p1_track = tracker.tracks[1]
        p2_track = tracker.tracks[2]
        down_sec_before_gap = p1_track.elapsed_down_seconds
        assert down_sec_before_gap == pytest.approx(19.0 / 30.0, abs=0.02)

        # 2. 10 frames where Person 1 drops out (gap), but Person 2 continues
        for f in range(20, 30):
            tracks = tracker.update([det_p2], frame_idx=f, frame_shape=frame_shape)
            assert len(tracks) == 2  # p1 is coasting, p2 is matched
            p2_trk = next(t for t in tracks if t.track_id == 2)
            p_res = classifier.classify(p2_trk.keypoints, p2_trk.box)
            t_upd = p2_trk.temporal_tracker.update(f, "NORMAL_ACTIVITY", p_res.label, True, "FLOOR_ZONE", dt=1.0 / 30.0)
            p2_trk.temporal_state = t_upd.state

        # Person 1 evidence window and timer must be frozen during dropout grace
        assert p1_track.status == TrackStatus.COASTING
        assert p1_track.elapsed_down_seconds == down_sec_before_gap
        assert p1_track.dropout_gap_frames == 10

        # Person 2 was unaffected
        assert p2_track.status == TrackStatus.CONFIRMED
        assert p2_track.dropout_gap_frames == 0


class TestFpsPrecedenceAndMcfdNormalization:
    """Verifies strict stream timebase precedence and conflict resolution."""

    def test_mcfd_profile_with_container_120fps_normalizes_to_30fps(self):
        fps = resolve_stream_timebase(
            video_path="custom_dataset_video.avi",
            container_fps=120.0,
            metadata_fps=None,
            dataset_profile="MCFD",
        )
        assert fps == 30.0

    def test_mcfd_conflicting_metadata_and_container_fps(self):
        # Both container and metadata claim 120 FPS due to TR 1350 artifact
        fps = resolve_stream_timebase(
            video_path="chute16_cam1.avi",
            container_fps=120.0,
            metadata_fps=120.0,
            dataset_profile="MCFD",
        )
        assert fps == 30.0

    def test_mcfd_validated_30fps_metadata_accepted(self):
        fps = resolve_stream_timebase(
            video_path="chute16_cam1.avi",
            container_fps=120.0,
            metadata_fps=30.0,
            dataset_profile="MCFD",
        )
        assert fps == 30.0

    def test_genuine_non_mcfd_high_fps_preserved(self):
        # Genuine 120 FPS sports/action camera
        fps = resolve_stream_timebase(
            video_path="high_speed_capture_120fps.mp4",
            container_fps=120.0,
            metadata_fps=None,
            dataset_profile=None,
        )
        assert fps == 120.0

    def test_genuine_non_mcfd_metadata_precedence(self):
        # Validated external sidecar metadata takes precedence over unvalidated container
        fps = resolve_stream_timebase(
            video_path="surveillance.mp4",
            container_fps=29.97,
            metadata_fps=60.0,
            dataset_profile=None,
        )
        assert fps == 60.0


class TestConcurrentVideoJobsStateIsolation:
    """Verifies that simultaneous video jobs on separate threads have zero shared mutable state."""

    def test_concurrent_sessions_have_isolated_trackers_and_smoothers(self):
        def run_simulated_job(job_id: int, is_fall: bool) -> dict:
            cfg = TemporalTrackerConfig(fps=30.0, persistence_seconds=1.0)
            tracker = MultiPersonTracker(tracker_config=cfg, effective_fps=30.0)
            classifier = PostureClassifier()
            frame_shape = (480, 720)

            det = PersonDetection(
                box=np.array([100.0, 300.0, 300.0, 380.0], dtype=np.float32),
                confidence=0.85,
                keypoints=make_keypoints(cx=200.0, cy=340.0, is_horizontal=is_fall),
            )

            alerts = 0
            for f in range(40):
                tracks = tracker.update([det], frame_idx=f, frame_shape=frame_shape)
                trk = tracks[0]
                p_res = classifier.classify(trk.keypoints, trk.box)
                p_res = trk.posture_smoother.update(p_res)
                trk.posture = p_res.label
                event_c = "FLOOR_LYING_CANDIDATE" if trk.posture == "LYING" else "NORMAL_ACTIVITY"
                t_upd = trk.temporal_tracker.update(f, event_c, trk.posture, True, "FLOOR_ZONE", dt=1.0 / 30.0)
                trk.temporal_state = t_upd.state
                trk.elapsed_down_seconds = t_upd.elapsed_down_seconds
                if t_upd.is_new_candidate_event:
                    alerts += 1

            return {
                "job_id": job_id,
                "first_track_id": tracks[0].track_id,
                "final_state": tracks[0].temporal_state,
                "alerts": alerts,
            }

        with ThreadPoolExecutor(max_workers=2) as executor:
            future_a = executor.submit(run_simulated_job, 1, True)   # Job A: Person falls
            future_b = executor.submit(run_simulated_job, 2, False)  # Job B: Person stands

            res_a = future_a.result()
            res_b = future_b.result()

        # Both jobs started their track IDs at 1
        assert res_a["first_track_id"] == 1
        assert res_b["first_track_id"] == 1

        # Job A detected the fall, Job B was completely normal
        assert res_a["final_state"] == TemporalState.PERSON_DOWN_CANDIDATE
        assert res_a["alerts"] == 1

        assert res_b["final_state"] == TemporalState.NORMAL
        assert res_b["alerts"] == 0


class TestEventLoggingIdentity:
    """Verifies that all candidate alert events contain track_id, timestamp, and required fields."""

    def test_detected_event_has_all_required_fields(self):
        ev = DetectedCandidateEvent(
            event_id=1,
            track_id=2,
            start_frame=30,
            trigger_frame=75,
            end_frame=75,
            start_time_seconds=1.0,
            trigger_time_seconds=2.5,
            end_time_seconds=2.5,
            duration_seconds=1.5,
            duration_frames=45,
            status="ACTIVE",
            zone_name="FLOOR_MAIN",
            peak_posture="LYING",
            peak_confidence=0.88,
            temporal_state="PERSON_DOWN_CANDIDATE",
            reason="verified_floor_lying_persistence",
        )

        d = ev.to_dict()
        assert d["event_id"] == 1
        assert d["track_id"] == 2
        assert d["timestamp"] == 2.5
        assert d["zone"] == "FLOOR_MAIN"
        assert d["posture"] == "LYING"
        assert d["temporal_state"] == "PERSON_DOWN_CANDIDATE"
        assert d["confidence"] == 0.88
        assert d["reason"] == "verified_floor_lying_persistence"


class TestPhase22PrecedenceAndTimingFixes:
    """Regression tests for Phase 2.2 FPS precedence and first observation time accumulation."""

    def test_explicit_standard_profile_overrides_mcfd_filename(self):
        """dataset_profile='STANDARD' strictly prevents MCFD handling even if path contains 'chute'."""
        fps = resolve_stream_timebase(
            video_path=Path("data/chute16_cam1.avi"),
            container_fps=120.0,
            dataset_profile="STANDARD",
        )
        assert fps == 120.0

    def test_explicit_standard_profile_overrides_mcfd_substring(self):
        """dataset_profile='STANDARD' strictly prevents MCFD handling even if path contains 'mcfd'."""
        fps = resolve_stream_timebase(
            video_path=Path("data/mcfd_sample_video.mp4"),
            container_fps=60.0,
            dataset_profile="STANDARD",
        )
        assert fps == 60.0

    def test_explicit_mcfd_profile_with_120fps_normalizes_to_30(self):
        """dataset_profile='MCFD' normalizes container 120.0 to 30.0."""
        fps = resolve_stream_timebase(
            container_fps=120.0,
            dataset_profile="MCFD",
        )
        assert fps == 30.0

    def test_none_profile_retains_filename_fallback(self):
        """When dataset_profile is None, filename containing 'chute' or 'mcfd' triggers MCFD normalization."""
        fps = resolve_stream_timebase(
            video_path=Path("chute14.avi"),
            container_fps=120.0,
            dataset_profile=None,
        )
        assert fps == 30.0

    def test_first_tentative_observation_has_zero_elapsed_seconds(self):
        """Tentative track at birth (first observation) has consecutive_matched_seconds = 0.0."""
        tracker = MultiPersonTracker(effective_fps=30.0)
        det = PersonDetection(
            box=np.array([100.0, 300.0, 300.0, 380.0], dtype=np.float32),
            confidence=0.20,
            keypoints=make_keypoints(cx=200.0, cy=340.0, is_horizontal=True),
        )
        tracks = tracker.update([det], frame_idx=0, frame_shape=(480, 720))
        assert len(tracks) == 1
        t = tracks[0]
        assert t.status == TrackStatus.TENTATIVE
        assert t.consecutive_matched_frames == 1
        assert t.consecutive_matched_seconds == 0.0

    def test_first_floor_lying_observation_has_zero_elapsed_seconds(self):
        """Floor lying tracker at first observation (N=1) has elapsed_down_seconds = 0.0."""
        tracker = TemporalStateTracker(config=TemporalTrackerConfig(fps=30.0, persistence_seconds=1.5))
        upd1 = tracker.update(0, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE", dt=1.0 / 30.0)
        assert tracker.consecutive_floor_frames == 1
        assert tracker.elapsed_down_seconds == 0.0
        assert upd1.elapsed_down_seconds == 0.0

        upd2 = tracker.update(1, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE", dt=1.0 / 30.0)
        assert tracker.consecutive_floor_frames == 2
        assert tracker.elapsed_down_seconds == pytest.approx(1.0 / 30.0, abs=1e-4)
        assert upd2.elapsed_down_seconds == 0.03

    def test_tentative_gate_observation_count_vs_seconds(self):
        """5 observations at 30 FPS have only 4 intervals (0.133s < 0.25s) and do NOT promote."""
        tracker = MultiPersonTracker(
            tentative_promotion_frames=5,
            tentative_promotion_seconds=0.25,
            effective_fps=30.0,
        )
        det = PersonDetection(
            box=np.array([100.0, 300.0, 300.0, 380.0], dtype=np.float32),
            confidence=0.20,
            keypoints=make_keypoints(cx=200.0, cy=340.0, is_horizontal=True),
        )
        # Frame 0 to 4 (5 observations total)
        for f in range(5):
            t = tracker.update([det], frame_idx=f, frame_shape=(480, 720))[0]

        assert t.consecutive_matched_frames == 5
        assert t.consecutive_matched_seconds == pytest.approx(4.0 / 30.0, abs=1e-4)
        assert t.status == TrackStatus.TENTATIVE  # Dual gate: seconds < 0.25s blocks promotion

        # Frames 5 to 7 (8 observations total, elapsed = 7/30 = 0.233s < 0.25s)
        for f in range(5, 8):
            t = tracker.update([det], frame_idx=f, frame_shape=(480, 720))[0]
        assert t.consecutive_matched_frames == 8
        assert t.status == TrackStatus.TENTATIVE

        # Frame 8 (9 observations total, elapsed = 8/30 = 0.267s >= 0.25s) -> Promoted!
        t = tracker.update([det], frame_idx=8, frame_shape=(480, 720))[0]
        assert t.consecutive_matched_frames == 9
        assert t.consecutive_matched_seconds >= 0.25
        assert t.status == TrackStatus.CONFIRMED

    def test_floor_persistence_requires_full_physical_interval(self):
        """45 observations at 30 FPS (44 intervals = 1.467s) remain POSSIBLE_PERSON_DOWN; 46th promotes."""
        tracker = TemporalStateTracker(config=TemporalTrackerConfig(fps=30.0, persistence_seconds=1.5))
        for f in range(45):
            upd = tracker.update(f, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE", dt=1.0 / 30.0)

        assert tracker.consecutive_floor_frames == 45
        assert tracker.elapsed_down_seconds == pytest.approx(44.0 / 30.0, abs=1e-4)
        assert tracker.elapsed_down_seconds < 1.5 - 1e-4
        assert upd.state == TemporalState.POSSIBLE_PERSON_DOWN

        # 46th observation (45 elapsed intervals = 1.500s) -> Promotes!
        upd_46 = tracker.update(45, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE", dt=1.0 / 30.0)
        assert tracker.consecutive_floor_frames == 46
        assert tracker.elapsed_down_seconds >= 1.5 - 1e-4
        assert upd_46.state == TemporalState.PERSON_DOWN_CANDIDATE
        assert upd_46.is_new_candidate_event is True
