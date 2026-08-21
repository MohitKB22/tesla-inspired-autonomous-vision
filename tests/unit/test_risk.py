"""Unit tests for the collision-risk heuristic.

These encode the specification's rules as executable assertions. If a future
change lets proximity alone produce HIGH, or drops the `reason` field, or asserts
a TTC for a receding object, these fail.
"""

from __future__ import annotations

import pytest

from ml.risk.estimator import HeuristicRiskEstimator, RiskConfig, summarise_ego_state
from ml.types import (
    BBox,
    DepthEstimate,
    EgoLane,
    LaneLine,
    LaneResult,
    RiskLevel,
    Track,
)

FRAME = (384, 640)


def make_track(
    *,
    track_id: int = 1,
    class_name: str = "car",
    x_center: float = 320.0,
    distance: float | None = 10.0,
    velocity: float | None = -5.0,
    quality: float = 0.8,
    age: int = 12,
    hits: int = 12,
    confirmed: bool = True,
    confidence: float = 0.9,
) -> Track:
    half = 40.0
    return Track(
        track_id=track_id,
        class_name=class_name,
        bbox=BBox(x_center - half, 200, x_center + half, 320),
        confidence=confidence,
        age=age,
        hits=hits,
        confirmed=confirmed,
        depth=(
            None
            if distance is None
            else DepthEstimate(distance, metric=False, quality=quality, method="geometric")
        ),
        velocity_mps=velocity,
    )


@pytest.fixture
def estimator() -> HeuristicRiskEstimator:
    return HeuristicRiskEstimator()


@pytest.fixture
def no_lanes() -> LaneResult:
    return LaneResult(degraded=True, reason="no lanes in this test")


class TestConfig:
    def test_rejects_inconsistent_ttc_bands(self):
        with pytest.raises(ValueError, match="ttc_high_seconds"):
            RiskConfig(ttc_high_seconds=5.0, ttc_medium_seconds=2.0)

    def test_rejects_inconsistent_distance_bands(self):
        with pytest.raises(ValueError, match="distance_high_m"):
            RiskConfig(distance_high_m=30.0, distance_medium_m=10.0)

    def test_rejects_invalid_track_age(self):
        with pytest.raises(ValueError, match="min_track_age_frames"):
            RiskConfig(min_track_age_frames=0)


class TestSpecificationRules:
    def test_proximity_alone_never_produces_high(self, estimator, no_lanes):
        """A very close but stationary object must not be HIGH."""
        track = make_track(distance=2.0, velocity=0.0)
        overall, _ = estimator.assess([track], no_lanes, FRAME)
        assert overall.level is not RiskLevel.HIGH
        assert "proximity alone" in overall.reason

    def test_high_requires_temporal_evidence(self, estimator, no_lanes):
        """An urgent TTC on a brand-new track is capped at MEDIUM."""
        young = make_track(distance=6.0, velocity=-8.0, age=1, hits=1)
        overall, _ = estimator.assess([young], no_lanes, FRAME)
        assert overall.level is RiskLevel.MEDIUM
        assert "temporal evidence" in overall.reason

    def test_high_is_reached_with_evidence_and_urgency(self, estimator, no_lanes):
        track = make_track(distance=6.0, velocity=-8.0, age=20, hits=20)
        overall, _ = estimator.assess([track], no_lanes, FRAME)
        assert overall.level is RiskLevel.HIGH
        assert overall.ttc_seconds is not None
        assert overall.ttc_seconds < 1.8

    def test_poor_quality_downgrades_to_unknown(self, estimator, no_lanes):
        track = make_track(distance=5.0, velocity=-9.0, quality=0.01, confidence=0.15, hits=1)
        overall, _ = estimator.assess([track], no_lanes, FRAME)
        assert overall.level is RiskLevel.UNKNOWN
        assert "quality" in overall.reason.lower()

    def test_object_outside_ego_path_is_not_high(self, estimator, no_lanes):
        far_left = make_track(x_center=20.0, distance=5.0, velocity=-9.0)
        overall, _ = estimator.assess([far_left], no_lanes, FRAME)
        assert overall.level is not RiskLevel.HIGH
        assert "outside" in overall.reason

    def test_every_assessment_carries_a_reason(self, estimator, no_lanes):
        scenarios = [
            make_track(distance=5.0, velocity=-9.0),
            make_track(distance=None),
            make_track(distance=60.0, velocity=1.0),
            make_track(x_center=10.0),
            make_track(class_name="traffic_light"),
        ]
        for track in scenarios:
            overall, _ = estimator.assess([track], no_lanes, FRAME)
            assert overall.reason
            assert len(overall.reason) > 15

    def test_infrastructure_never_generates_risk(self, estimator, no_lanes):
        for class_name in ("traffic_light", "traffic_sign"):
            track = make_track(class_name=class_name, distance=1.0, velocity=-15.0)
            overall, events = estimator.assess([track], no_lanes, FRAME)
            assert overall.level is RiskLevel.LOW
            assert events == []


class TestTimeToCollision:
    def test_none_when_receding(self, estimator, no_lanes):
        track = make_track(distance=10.0, velocity=+4.0)
        overall, _ = estimator.assess([track], no_lanes, FRAME)
        assert overall.ttc_seconds is None

    def test_none_when_velocity_unknown(self, estimator, no_lanes):
        track = make_track(distance=10.0, velocity=None)
        overall, _ = estimator.assess([track], no_lanes, FRAME)
        assert overall.ttc_seconds is None
        assert "not yet estimable" in overall.reason

    def test_none_when_depth_quality_is_poor(self, estimator):
        assert estimator._time_to_collision(10.0, -5.0, depth_quality=0.05) is None

    def test_computed_when_valid(self, estimator):
        ttc = estimator._time_to_collision(20.0, -10.0, depth_quality=0.8)
        assert ttc == pytest.approx(2.0)

    def test_capped_at_sixty_seconds(self, estimator):
        ttc = estimator._time_to_collision(10_000.0, -1.0, depth_quality=0.9)
        assert ttc == 60.0


class TestMissingData:
    def test_unknown_distance_yields_unknown_level(self, estimator, no_lanes):
        track = make_track(distance=None)
        overall, _ = estimator.assess([track], no_lanes, FRAME)
        assert overall.level is RiskLevel.UNKNOWN
        assert "Distance unavailable" in overall.reason

    def test_no_tracks_is_low_with_an_explanation(self, estimator, no_lanes):
        overall, events = estimator.assess([], no_lanes, FRAME)
        assert overall.level is RiskLevel.LOW
        assert events == []
        assert "No confirmed road users" in overall.reason

    def test_unconfirmed_tracks_are_ignored(self, estimator, no_lanes):
        track = make_track(distance=3.0, velocity=-12.0, confirmed=False)
        overall, _ = estimator.assess([track], no_lanes, FRAME)
        assert overall.level is RiskLevel.LOW

    def test_disabled_estimator_reports_unknown(self, no_lanes):
        estimator = HeuristicRiskEstimator(RiskConfig(enabled=False))
        overall, events = estimator.assess([make_track()], no_lanes, FRAME)
        assert overall.level is RiskLevel.UNKNOWN
        assert "disabled" in overall.reason
        assert events == []


class TestAggregation:
    def test_worst_object_drives_the_overall_state(self, estimator, no_lanes):
        benign = [make_track(track_id=i, distance=80.0, velocity=0.0) for i in range(2, 8)]
        dangerous = make_track(track_id=1, distance=5.0, velocity=-9.0, age=20, hits=20)
        overall, _ = estimator.assess([*benign, dangerous], no_lanes, FRAME)
        assert overall.level is RiskLevel.HIGH
        assert overall.track_id == 1

    def test_events_contain_only_medium_and_high(self, estimator, no_lanes):
        tracks = [
            make_track(track_id=1, distance=5.0, velocity=-9.0, age=20, hits=20),
            make_track(track_id=2, distance=90.0, velocity=0.0),
        ]
        _, events = estimator.assess(tracks, no_lanes, FRAME)
        assert all(e.level in (RiskLevel.MEDIUM, RiskLevel.HIGH) for e in events)

    def test_events_sorted_by_severity(self, estimator, no_lanes):
        tracks = [
            make_track(track_id=1, distance=18.0, velocity=-3.0),
            make_track(track_id=2, distance=5.0, velocity=-9.0, age=20, hits=20),
        ]
        _, events = estimator.assess(tracks, no_lanes, FRAME)
        if len(events) >= 2:
            assert events[0].level is RiskLevel.HIGH


class TestLaneAwareness:
    def test_lane_geometry_defines_the_corridor(self, estimator):
        lanes = LaneResult(
            lanes=[
                LaneLine("left", [(260, 380), (300, 200)], [0.0, 260.0], 0.9, 60),
                LaneLine("right", [(380, 380), (340, 200)], [0.0, 380.0], 0.9, 60),
            ],
            lane_confidence=0.9,
            ego_lane=EgoLane.CENTER,
            lane_center_x=320.0,
            degraded=False,
        )
        inside = make_track(x_center=320.0, distance=12.0, velocity=-2.0)
        outside = make_track(track_id=2, x_center=560.0, distance=12.0, velocity=-2.0)

        _, in_path = estimator._lateral_position(inside, lanes, 640)
        _, off_path = estimator._lateral_position(outside, lanes, 640)
        assert in_path is True
        assert off_path is False

    def test_degraded_lanes_widen_the_corridor(self, estimator, no_lanes):
        track = make_track(x_center=400.0)
        ratio, _ = estimator._lateral_position(track, no_lanes, 640)
        # 80px off centre in a 0.22*640 = 141px half-corridor.
        assert abs(ratio) < 1.0


class TestEgoSummary:
    def test_reports_unknown_for_degraded_lanes(self):
        assert "unknown" in summarise_ego_state(LaneResult(degraded=True)).lower()

    def test_reports_centred(self):
        lanes = LaneResult(ego_lane=EgoLane.CENTER, lane_confidence=0.8, degraded=False)
        assert "Centred" in summarise_ego_state(lanes)

    def test_reports_offset_direction(self):
        lanes = LaneResult(ego_lane=EgoLane.LEFT, lane_confidence=0.8, degraded=False)
        assert "left" in summarise_ego_state(lanes)


class TestSerialisation:
    def test_dict_contains_the_spec_fields(self, estimator, no_lanes):
        overall, _ = estimator.assess([make_track()], no_lanes, FRAME)
        payload = overall.to_dict()
        for key in ("risk", "level", "score", "ttc_seconds", "reason", "quality"):
            assert key in payload
        # The spec's example uses "risk"; the UI uses "level". Both must agree.
        assert payload["risk"] == payload["level"]
