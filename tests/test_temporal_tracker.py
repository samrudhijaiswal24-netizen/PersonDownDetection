"""
Unit and Integration Tests for Phase 4: Temporal State Tracking and Alert Persistence.

Tests:
- Brief false lying bursts (crouching/bending transients)
- Sustained floor lying meets persistence threshold
- Safe sofa/bed lying suppression
- Detector dropouts with bounded state memory (grace vs unknown vs reset)
- Immediate recovery on standing or sitting
- Unknown zone handling without floor counter advance
- Intermittent detection jitter within evidence ratio
- Configuration loading from YAML
"""

import pytest
from pathlib import Path
from src.core.temporal_tracker import (
    TemporalState,
    TemporalTrackerConfig,
    TemporalStateTracker,
    TemporalStateUpdate,
)

CONFIG_PATH = Path("configs/temporal_tracker_config.yaml")


class TestTemporalTrackerConfig:
    """Tests for configuration defaults, derived properties, and YAML loading."""

    def test_default_config_properties(self):
        cfg = TemporalTrackerConfig(
            fps=30.0,
            persistence_seconds=1.5,
            min_evidence_ratio=0.65,
            max_dropout_grace_seconds=0.5,
            max_disappearance_seconds=1.5,
        )
        assert cfg.fps == 30.0
        assert cfg.persistence_frames == 45
        assert cfg.grace_frames == 15
        assert cfg.max_disappearance_frames == 45

    def test_load_from_yaml(self):
        assert CONFIG_PATH.exists(), f"Missing config file at {CONFIG_PATH}"
        cfg = TemporalTrackerConfig.from_yaml(CONFIG_PATH)
        assert cfg.fps == 30.0
        assert cfg.persistence_seconds == 1.5
        assert cfg.persistence_frames == 45
        assert cfg.grace_frames == 15
        assert cfg.max_disappearance_frames == 45
        assert cfg.reset_on_upright_posture is True
        assert cfg.reset_on_safe_furniture is True
        assert cfg.upright_recovery_confirmation_frames == 5


class TestTemporalStateTransitions:
    """Tests for temporal state tracking transitions and persistence rules."""

    @pytest.fixture
    def tracker(self):
        cfg = TemporalTrackerConfig(
            fps=30.0,
            persistence_seconds=1.5,     # 45 frames
            min_evidence_ratio=0.65,     # >= 65% floor evidence
            max_dropout_grace_seconds=0.5,  # 15 frames
            max_disappearance_seconds=1.5,  # 45 frames
            reset_on_upright_posture=True,
            reset_on_safe_furniture=True,
        )
        return TemporalStateTracker(config=cfg)

    def test_single_lying_prediction_does_not_trigger_candidate(self, tracker):
        """Requirement 1: A single LYING prediction must not immediately trigger a persistent alert."""
        update = tracker.update(
            frame_idx=10,
            event_classification="FLOOR_LYING_CANDIDATE",
            posture="LYING",
            has_person=True,
            zone_type="FLOOR_ZONE",
        )
        assert update.state == TemporalState.POSSIBLE_PERSON_DOWN
        assert update.is_new_candidate_event is False
        assert tracker.total_candidate_events_triggered == 0
        assert update.accumulated_floor_frames == 1

    def test_brief_crouching_burst_suppressed(self, tracker):
        """Requirement 7: Crouching bursts (<45 frames) must stay in POSSIBLE_PERSON_DOWN and revert to NORMAL."""
        # Simulate 9 frames of crouching (empirically observed max in chute24)
        for i in range(9):
            update = tracker.update(
                frame_idx=i,
                event_classification="FLOOR_LYING_CANDIDATE",
                posture="LYING",
                has_person=True,
                zone_type="FLOOR_ZONE",
            )
            assert update.state == TemporalState.POSSIBLE_PERSON_DOWN
            assert update.is_new_candidate_event is False

        assert tracker.total_candidate_events_triggered == 0

        # Person stands up (requires 5 consecutive verified upright observations for confirmed recovery)
        for f in range(9, 14):
            update = tracker.update(
                frame_idx=f,
                event_classification="NORMAL_ACTIVITY",
                posture="STANDING",
                has_person=True,
                zone_type="FLOOR_ZONE",
            )
        assert update.state == TemporalState.NORMAL
        assert update.accumulated_floor_frames == 0
        assert tracker.total_candidate_events_triggered == 0

    def test_sustained_floor_lying_promotion(self, tracker):
        """Requirement 2: Sustained floor evidence promotes to PERSON_DOWN_CANDIDATE at 46 frames (45 intervals @ 30 FPS = 1.5s)."""
        # Feed 45 frames (indices 0 to 44): all should be POSSIBLE_PERSON_DOWN (elapsed < 1.5s)
        for i in range(45):
            update = tracker.update(
                frame_idx=i,
                event_classification="FLOOR_LYING_CANDIDATE",
                posture="LYING",
                has_person=True,
                zone_type="FLOOR_ZONE",
            )
            assert update.state == TemporalState.POSSIBLE_PERSON_DOWN
            assert update.is_new_candidate_event is False

        # Frame 46 reaches persistence requirement (46 frames @ 30 FPS = 45 intervals = 1.5s)
        update_46 = tracker.update(
            frame_idx=45,
            event_classification="FLOOR_LYING_CANDIDATE",
            posture="LYING",
            has_person=True,
            zone_type="FLOOR_ZONE",
        )
        assert update_46.state == TemporalState.PERSON_DOWN_CANDIDATE
        assert update_46.is_new_candidate_event is True
        assert tracker.total_candidate_events_triggered == 1
        assert update_46.elapsed_down_seconds == 1.5

        # Frame 47 continues candidate state without re-triggering new event
        update_47 = tracker.update(
            frame_idx=46,
            event_classification="FLOOR_LYING_CANDIDATE",
            posture="LYING",
            has_person=True,
            zone_type="FLOOR_ZONE",
        )
        assert update_47.state == TemporalState.PERSON_DOWN_CANDIDATE
        assert update_47.is_new_candidate_event is False
        assert tracker.total_candidate_events_triggered == 1

    def test_sofa_lying_never_triggers_floor_candidate(self, tracker):
        """Requirement 6: Bed/sofa lying must not become a floor-collapse candidate."""
        for i in range(60):
            update = tracker.update(
                frame_idx=i,
                event_classification="BED_SOFA_LYING",
                posture="LYING",
                has_person=True,
                zone_type="BED_SOFA_ZONE",
            )
            assert update.state == TemporalState.NORMAL
            assert update.is_new_candidate_event is False
            assert update.accumulated_floor_frames == 0

        assert tracker.total_candidate_events_triggered == 0

    def test_detector_dropout_bridged_by_grace_period(self, tracker):
        """Requirement 4: Brief detector dropouts held by bounded state memory."""
        # 46 frames of sustained floor lying (45 intervals @ 30 FPS = 1.50s)
        for i in range(46):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        assert tracker.state == TemporalState.PERSON_DOWN_CANDIDATE

        # 10 frames of detector dropout (grace period is 15 frames)
        for i in range(46, 56):
            update = tracker.update(i, "NORMAL_ACTIVITY", "NO_DETECTION", False, None)
            assert update.state == TemporalState.PERSON_DOWN_CANDIDATE
            assert update.details.get("state_memory") == "holding_within_grace"

        # Frame 56: floor lying resumes
        update_resume = tracker.update(56, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")
        assert update_resume.state == TemporalState.PERSON_DOWN_CANDIDATE
        assert update_resume.is_new_candidate_event is False
        assert tracker.total_candidate_events_triggered == 1

    def test_prolonged_dropout_downgrades_to_unknown(self, tracker):
        """Requirement 4: Prolonged dropout (>15 frames, <=45 frames) downgrades to UNKNOWN, not asserted down."""
        # 46 frames of sustained floor lying (45 intervals @ 30 FPS = 1.50s)
        for i in range(46):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        assert tracker.state == TemporalState.PERSON_DOWN_CANDIDATE

        # 15 frames held within grace
        for i in range(46, 61):
            update = tracker.update(i, "NORMAL_ACTIVITY", "NO_DETECTION", False, None)
            assert update.state == TemporalState.PERSON_DOWN_CANDIDATE

        # Frame 61 (16th dropout frame) exceeds grace -> UNKNOWN
        update_16 = tracker.update(61, "NORMAL_ACTIVITY", "NO_DETECTION", False, None)
        assert update_16.state == TemporalState.UNKNOWN
        assert update_16.details.get("state_memory") == "downgraded_to_unknown"

    def test_extended_absence_resets_to_normal(self, tracker):
        """Requirement 4: Absence > 45 frames resets tracker to NORMAL."""
        for i in range(45):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        # 46 dropout frames total
        for i in range(45, 91):
            tracker.update(i, "NORMAL_ACTIVITY", "NO_DETECTION", False, None)

        assert tracker.state == TemporalState.NORMAL
        assert tracker.consecutive_floor_frames == 0

    def test_standing_recovery_resets_candidate(self, tracker):
        """Requirement 5: Standing up immediately resets PERSON_DOWN_CANDIDATE to NORMAL."""
        for i in range(50):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        assert tracker.state == TemporalState.PERSON_DOWN_CANDIDATE

        # Reliable standing detected (requires 5 consecutive frames to confirm recovery)
        for f in range(50, 55):
            update = tracker.update(f, "NORMAL_ACTIVITY", "STANDING", True, "FLOOR_ZONE")
        assert update.state == TemporalState.NORMAL
        assert tracker.consecutive_floor_frames == 0
        assert len(tracker.evidence_window) == 0

    def test_sitting_recovery_resets_candidate(self, tracker):
        """Requirement 5: Sitting up resets candidate to NORMAL after 5 verified observations."""
        for i in range(50):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        assert tracker.state == TemporalState.PERSON_DOWN_CANDIDATE

        for f in range(50, 55):
            update = tracker.update(f, "NORMAL_ACTIVITY", "SITTING", True, "FLOOR_ZONE")
        assert update.state == TemporalState.NORMAL
        assert tracker.consecutive_floor_frames == 0

    def test_unknown_zone_does_not_advance_floor_counter(self, tracker):
        """Requirement: Unknown zones must not advance down counter."""
        update = tracker.update(0, "UNKNOWN_ZONE_LYING", "LYING", True, "UNKNOWN_ZONE")
        assert update.state == TemporalState.UNKNOWN
        assert update.accumulated_floor_frames == 0

        # Feed another unknown zone frame
        update2 = tracker.update(1, "UNKNOWN_ZONE_LYING", "LYING", True, "UNKNOWN_ZONE")
        assert update2.state == TemporalState.UNKNOWN
        assert update2.accumulated_floor_frames == 0
        assert tracker.total_candidate_events_triggered == 0

    def test_jitter_within_evidence_ratio_promotes_candidate(self, tracker):
        """Interleaved dropouts freeze the floor timer; candidate promotion requires 45 verified floor frames."""
        # 20 floor frames, 8 dropout frames, then 17 floor frames (total 37 floor frames observed)
        for i in range(20):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        for i in range(20, 28):
            tracker.update(i, "NORMAL_ACTIVITY", "NO_DETECTION", False, None)

        for i in range(28, 45):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        # 37 observed floor frames = 1.233s < 1.5s requirement: must NOT promote yet
        assert tracker.state == TemporalState.POSSIBLE_PERSON_DOWN
        assert tracker.total_candidate_events_triggered == 0
        assert tracker.consecutive_floor_frames == 37

        # Feed 9 more floor frames to reach full 46 verified floor frames (45 intervals @ 30 FPS = 1.5s observation)
        for i in range(45, 54):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        # Now 46 verified floor frames accumulated: promotes to candidate
        assert tracker.state == TemporalState.PERSON_DOWN_CANDIDATE
        assert tracker.total_candidate_events_triggered == 1
        assert tracker.consecutive_floor_frames == 46
        assert tracker.elapsed_down_seconds >= 1.5 - 1e-4

    def test_dropout_grace_freezes_timer_and_requires_full_verified_observation(self, tracker):
        """
        Reproducing 25 floor + 14 dropout + 6 floor scenario:
        - Dropout grace (14 frames <= 0.5s) freezes the floor timer and preserves evidence deque.
        - Person is NOT promoted after only 31 observed floor frames (30 intervals = 1.000s < 1.5s).
        - Promotion occurs only after full 46 verified floor observations (45 intervals = 1.5s) are satisfied.
        """
        # 1. Feed 25 floor frames (24 intervals = 0.800s)
        for i in range(25):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        assert tracker.consecutive_floor_frames == 25
        assert tracker.elapsed_down_seconds == pytest.approx(24.0 / 30.0, abs=1e-4)
        assert len(tracker.evidence_window) == 25
        assert list(tracker.evidence_window) == [1] * 25

        # 2. Feed 14 dropout frames (0.467s <= 0.5s grace)
        for i in range(25, 39):
            upd = tracker.update(i, "NORMAL_ACTIVITY", "NO_DETECTION", False, None)
            assert upd.state == TemporalState.POSSIBLE_PERSON_DOWN
            assert upd.details.get("state_memory") == "holding_within_grace"
            # Evidence deque and floor timers remain frozen
            assert len(tracker.evidence_window) == 25
            assert list(tracker.evidence_window) == [1] * 25
            assert tracker.consecutive_floor_frames == 25
            assert tracker.elapsed_down_seconds == pytest.approx(24.0 / 30.0, abs=1e-4)

        # 3. Feed 6 floor frames (total 31 observed floor frames = 30 intervals = 1.000s)
        for i in range(39, 45):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        # Crucial: Must NOT be promoted after only 31 observed floor frames!
        assert tracker.state == TemporalState.POSSIBLE_PERSON_DOWN
        assert tracker.total_candidate_events_triggered == 0
        assert tracker.consecutive_floor_frames == 31
        assert len(tracker.evidence_window) == 31
        assert tracker.elapsed_down_seconds == pytest.approx(30.0 / 30.0, abs=1e-4)

        # 4. Feed remaining 15 floor frames to achieve full 1.5s (46 frames, 45 intervals) verified observation
        for i in range(45, 60):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        # Full 46 verified floor frames achieved: promotes to PERSON_DOWN_CANDIDATE!
        assert tracker.state == TemporalState.PERSON_DOWN_CANDIDATE
        assert tracker.total_candidate_events_triggered == 1
        assert tracker.consecutive_floor_frames == 46
        assert tracker.elapsed_down_seconds >= 1.5 - 1e-4
        assert len(tracker.evidence_window) == 45

    def test_jitter_below_evidence_ratio_does_not_promote(self, tracker):
        """Window with <65% floor evidence does NOT promote to candidate."""
        # Alternating: 1 floor frame, 2 dropouts (15 floor frames out of 45 = 33.3% < 65%)
        for i in range(45):
            if i % 3 == 0:
                tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")
            else:
                tracker.update(i, "NORMAL_ACTIVITY", "NO_DETECTION", False, None)

        assert tracker.state != TemporalState.PERSON_DOWN_CANDIDATE
        assert tracker.total_candidate_events_triggered == 0

    def test_high_fps_45_frames_at_120fps_does_not_promote_candidate(self):
        """
        Targeted Test: 45 observed frames at 120 FPS (44 intervals * 1/120s = 0.3667s) do NOT promote.
        Verifies that frame count alone cannot substitute for verified physical observation duration.
        """
        # Test with default config (persistence_frames = 45) to ensure frame count alone cannot promote
        cfg_default = TemporalTrackerConfig(fps=30.0, persistence_seconds=1.5)
        tracker = TemporalStateTracker(config=cfg_default)

        # Feed 45 floor frames at 120 FPS (dt = 1/120s -> 44 intervals -> elapsed = 0.3667s)
        for i in range(45):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE", dt=1.0 / 120.0)

        assert tracker.consecutive_floor_frames == 45
        assert len(tracker.evidence_window) == 45
        assert tracker.elapsed_down_seconds == pytest.approx(44.0 / 120.0, abs=1e-4)

        # Crucial: Must NOT promote after only 0.3667s even though frame count reached 45!
        assert tracker.state == TemporalState.POSSIBLE_PERSON_DOWN
        assert tracker.total_candidate_events_triggered == 0

    def test_high_fps_promotes_only_after_full_physical_persistence_duration(self):
        """
        Targeted Test: At 120 FPS, candidate promotion occurs strictly after 1.5 real seconds (181 frames = 180 intervals).
        Verifies physical observation time requirement and evidence ratio enforcement.
        """
        cfg_120 = TemporalTrackerConfig(fps=120.0, persistence_seconds=1.5, min_evidence_ratio=0.65)
        assert cfg_120.persistence_frames == 180
        tracker = TemporalStateTracker(config=cfg_120)

        # Feed 180 frames at 120 FPS (179 intervals = 1.4917 seconds < 1.5s requirement)
        for i in range(180):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE", dt=1.0 / 120.0)

        assert tracker.consecutive_floor_frames == 180
        assert tracker.elapsed_down_seconds < 1.5 - 1e-4
        assert tracker.state == TemporalState.POSSIBLE_PERSON_DOWN
        assert tracker.total_candidate_events_triggered == 0

        # Feed 181st frame (frame index 180, reaching exactly 180 elapsed intervals = 1.500 real seconds)
        tracker.update(180, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE", dt=1.0 / 120.0)

        # Full 1.5 seconds satisfied: promotes to PERSON_DOWN_CANDIDATE!
        assert tracker.state == TemporalState.PERSON_DOWN_CANDIDATE
        assert tracker.total_candidate_events_triggered == 1
        assert tracker.consecutive_floor_frames == 181
        assert tracker.elapsed_down_seconds >= 1.5 - 1e-4
        assert (sum(tracker.evidence_window) / len(tracker.evidence_window)) >= 0.65


# =========================================================================
# Phase 3.2: P3 Multi-Frame Upright Recovery Hysteresis Tests
# =========================================================================

class TestMultiFrameUprightRecoveryHysteresis:
    """
    Tests for multi-frame upright recovery hysteresis:
    - 1 to 4 frames of STANDING do not reset floor-lying timer or deactivate candidate alert.
    - Exactly 5 consecutive verified upright observations confirm recovery and reset to NORMAL.
    - UNKNOWN, UNVERIFIED_DETECTION, and missing detections do not count as recovery and break the recovery streak.
    - Recovery is strictly isolated per tracked person.
    """

    @pytest.fixture
    def tracker(self):
        cfg = TemporalTrackerConfig(
            fps=30.0,
            persistence_seconds=1.5,
            min_evidence_ratio=0.65,
            max_dropout_grace_seconds=0.5,
            max_disappearance_seconds=1.5,
            reset_on_upright_posture=True,
            reset_on_safe_furniture=True,
            upright_recovery_confirmation_frames=5,
        )
        return TemporalStateTracker(config=cfg)

    def test_one_frame_standing_glitch_during_floor_lying(self, tracker):
        """Scenario 1: One-frame STANDING glitch must NOT reset elapsed floor-lying timer or state."""
        # Accumulate 30 frames of floor lying (elapsed = 29/30 = 0.967s)
        for i in range(30):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        elapsed_before = tracker.elapsed_down_seconds
        assert elapsed_before > 0.95
        assert tracker.state == TemporalState.POSSIBLE_PERSON_DOWN

        # Frame 30: 1 single STANDING glitch observation
        update_glitch = tracker.update(30, "NORMAL_ACTIVITY", "STANDING", True, "FLOOR_ZONE")

        # Must NOT reset to NORMAL or clear timer
        assert update_glitch.state == TemporalState.POSSIBLE_PERSON_DOWN
        assert tracker.elapsed_down_seconds == pytest.approx(elapsed_before, abs=1e-4)
        assert tracker.upright_recovery_frames == 1
        assert update_glitch.details.get("transition") == "pending_upright_recovery"

        # Frame 31: Returns to FLOOR_LYING_CANDIDATE
        update_resume = tracker.update(31, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")
        assert tracker.upright_recovery_frames == 0
        assert tracker.elapsed_down_seconds > elapsed_before
        assert update_resume.state == TemporalState.POSSIBLE_PERSON_DOWN

    def test_two_to_four_consecutive_standing_observations(self, tracker):
        """Scenario 2: 2 to 4 consecutive STANDING observations remain in pending recovery without resetting."""
        for i in range(30):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        elapsed_before = tracker.elapsed_down_seconds

        # Feed frames with 1, 2, 3, 4 consecutive STANDING observations
        for streak in range(1, 5):
            upd = tracker.update(30 + streak, "NORMAL_ACTIVITY", "STANDING", True, "FLOOR_ZONE")
            assert tracker.upright_recovery_frames == streak
            assert upd.state == TemporalState.POSSIBLE_PERSON_DOWN
            assert tracker.elapsed_down_seconds == pytest.approx(elapsed_before, abs=1e-4)
            assert upd.details.get("transition") == "pending_upright_recovery"

    def test_five_consecutive_verified_upright_observations_confirm_recovery(self, tracker):
        """Scenario 3: Exactly 5 consecutive verified upright observations confirm recovery and reset to NORMAL."""
        for i in range(30):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        # Feed 4 pending frames
        for f in range(30, 34):
            upd = tracker.update(f, "NORMAL_ACTIVITY", "STANDING", True, "FLOOR_ZONE")
            assert upd.state == TemporalState.POSSIBLE_PERSON_DOWN

        # 5th consecutive verified STANDING frame: Confirmed recovery!
        upd_5 = tracker.update(34, "NORMAL_ACTIVITY", "STANDING", True, "FLOOR_ZONE")
        assert upd_5.state == TemporalState.NORMAL
        assert tracker.elapsed_down_seconds == 0.0
        assert tracker.consecutive_floor_frames == 0
        assert len(tracker.evidence_window) == 0
        assert upd_5.details.get("transition") == "recovered_or_safe_furniture"

    def test_unknown_observations_between_upright_observations(self, tracker):
        """Scenario 4: UNKNOWN observations between upright observations break the recovery streak."""
        for i in range(30):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        # 3 consecutive standing frames
        for f in range(30, 33):
            tracker.update(f, "NORMAL_ACTIVITY", "STANDING", True, "FLOOR_ZONE")
        assert tracker.upright_recovery_frames == 3

        # Frame 33: UNKNOWN posture observation
        upd_unk = tracker.update(33, "NORMAL_ACTIVITY", "UNKNOWN", True, "FLOOR_ZONE")
        assert tracker.upright_recovery_frames == 0  # Streak reset!
        assert upd_unk.state == TemporalState.POSSIBLE_PERSON_DOWN

        # 2 more standing frames -> upright_recovery_frames is 2, NOT 5!
        tracker.update(34, "NORMAL_ACTIVITY", "STANDING", True, "FLOOR_ZONE")
        upd_stand2 = tracker.update(35, "NORMAL_ACTIVITY", "STANDING", True, "FLOOR_ZONE")
        assert tracker.upright_recovery_frames == 2
        assert upd_stand2.state == TemporalState.POSSIBLE_PERSON_DOWN  # Still NOT recovered

    def test_unverified_detection_during_recovery(self, tracker):
        """Scenario 5: UNVERIFIED_DETECTION does NOT count as recovery and resets recovery streak."""
        for i in range(30):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        # 2 standing frames
        tracker.update(30, "NORMAL_ACTIVITY", "STANDING", True, "FLOOR_ZONE")
        tracker.update(31, "NORMAL_ACTIVITY", "STANDING", True, "FLOOR_ZONE")
        assert tracker.upright_recovery_frames == 2

        # Frame 32: UNVERIFIED_DETECTION arrives (e.g. keypoint failure / clutter proposal)
        upd_unv = tracker.update(32, "UNVERIFIED_ACTIVITY", "UNVERIFIED_DETECTION", True, "FLOOR_ZONE")
        assert tracker.upright_recovery_frames == 0  # Streak reset to 0!
        assert upd_unv.state == TemporalState.POSSIBLE_PERSON_DOWN
        assert upd_unv.details.get("state_memory") == "holding_within_grace"

    def test_missing_detections_during_recovery(self, tracker):
        """Scenario 6: Missing detections (dropouts) preserve dropout freeze-in-grace and reset recovery streak."""
        for i in range(30):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        # 2 standing frames
        tracker.update(30, "NORMAL_ACTIVITY", "STANDING", True, "FLOOR_ZONE")
        tracker.update(31, "NORMAL_ACTIVITY", "STANDING", True, "FLOOR_ZONE")
        assert tracker.upright_recovery_frames == 2

        # Frame 32: Detector dropout (has_person=False, NO_DETECTION)
        upd_drop = tracker.update(32, "NO_DETECTION", "NO_DETECTION", False, "FLOOR_ZONE")
        assert tracker.upright_recovery_frames == 0  # Recovery streak reset!
        assert tracker.dropout_gap_frames == 1
        assert upd_drop.state == TemporalState.POSSIBLE_PERSON_DOWN
        assert upd_drop.details.get("state_memory") == "holding_within_grace"

    def test_two_people_recover_independently(self):
        """Scenario 7: Multi-person tracking foundation: two people recover independently without cross-talk."""
        cfg = TemporalTrackerConfig(fps=30.0, persistence_seconds=1.5, upright_recovery_confirmation_frames=5)
        tracker_person1 = TemporalStateTracker(config=cfg)
        tracker_person2 = TemporalStateTracker(config=cfg)

        # Person 1 and Person 2 both fall and accumulate floor evidence (46 frames -> promoted to candidate)
        for i in range(46):
            tracker_person1.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")
            tracker_person2.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        assert tracker_person1.state == TemporalState.PERSON_DOWN_CANDIDATE
        assert tracker_person2.state == TemporalState.PERSON_DOWN_CANDIDATE

        # Person 1 stands up (feeds 5 consecutive STANDING frames)
        for f in range(46, 51):
            tracker_person1.update(f, "NORMAL_ACTIVITY", "STANDING", True, "FLOOR_ZONE")

        # Person 2 remains lying on the floor (feeds continued FLOOR_LYING_CANDIDATE)
        for f in range(46, 51):
            tracker_person2.update(f, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        # Person 1 has recovered to NORMAL
        assert tracker_person1.state == TemporalState.NORMAL
        assert tracker_person1.elapsed_down_seconds == 0.0

        # Person 2 remains in PERSON_DOWN_CANDIDATE alert state!
        assert tracker_person2.state == TemporalState.PERSON_DOWN_CANDIDATE
        assert tracker_person2.elapsed_down_seconds >= 1.5

    def test_candidate_alert_deactivation_after_confirmed_recovery(self, tracker):
        """Scenario 8: PERSON_DOWN_CANDIDATE active alert holds through 1-4 glitch frames, then deactivates at frame 5."""
        # 46 frames of floor lying -> promotes to PERSON_DOWN_CANDIDATE
        for i in range(46):
            tracker.update(i, "FLOOR_LYING_CANDIDATE", "LYING", True, "FLOOR_ZONE")

        assert tracker.state == TemporalState.PERSON_DOWN_CANDIDATE
        assert tracker.total_candidate_events_triggered == 1

        # Frame 46-49 (1 to 4 frames of STANDING): Alert MUST remain active!
        for f in range(46, 50):
            upd = tracker.update(f, "NORMAL_ACTIVITY", "STANDING", True, "FLOOR_ZONE")
            assert upd.state == TemporalState.PERSON_DOWN_CANDIDATE
            assert tracker.elapsed_down_seconds >= 1.5

        # Frame 50 (5th consecutive STANDING): Alert deactivates!
        upd_final = tracker.update(50, "NORMAL_ACTIVITY", "STANDING", True, "FLOOR_ZONE")
        assert upd_final.state == TemporalState.NORMAL
        assert tracker.elapsed_down_seconds == 0.0
        assert tracker.consecutive_floor_frames == 0
        assert len(tracker.evidence_window) == 0

