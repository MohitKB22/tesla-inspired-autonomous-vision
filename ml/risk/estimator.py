"""Transparent collision-risk heuristic.

**This is not a safety-certified model.** It is an inspectable scoring function
whose purpose is to make the perception stack's temporal reasoning visible. It
has not been validated against ISO 26262, ISO 21448/SOTIF, or any other
automotive safety standard, and it must never be used to make a driving
decision.

Design rules, taken directly from the platform specification:

1. **Never HIGH on proximity alone.** A parked car one metre to the side of the
   ego path is not a collision risk. HIGH requires the object to be inside the
   predicted ego path *and* closing.
2. **Require temporal evidence.** A track must have survived
   ``min_track_age_frames`` before it can produce HIGH. A single-frame detection
   is not enough to justify the strongest state.
3. **Degrade on poor input quality.** When depth or tracking quality is below the
   floor, the level is capped and the assessment says why.
4. **Always explain.** Every assessment carries a human-readable ``reason`` and a
   ``factors`` breakdown of the score contributions.

Time-to-collision is only emitted when it is mathematically valid: the object
must be closing (negative range rate) with usable depth quality. Otherwise it is
``None`` - never a placeholder.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ml.base import ModelInfo, RiskEstimator
from ml.types import EgoLane, LaneResult, RiskAssessment, RiskLevel, Track

#: Classes that are infrastructure, not collision partners.
INFRASTRUCTURE_CLASSES = frozenset({"traffic_light", "traffic_sign"})

#: Ordering used to pick the worst assessment in a frame.
_SEVERITY: dict[RiskLevel, int] = {
    RiskLevel.HIGH: 3,
    RiskLevel.MEDIUM: 2,
    RiskLevel.LOW: 1,
    RiskLevel.UNKNOWN: 0,
}


@dataclass
class RiskConfig:
    """Tuning parameters for the risk heuristic."""

    enabled: bool = True
    #: TTC thresholds, seconds.
    ttc_high_seconds: float = 1.8
    ttc_medium_seconds: float = 3.5
    #: Temporal evidence required before HIGH can be produced.
    min_track_age_frames: int = 3
    #: Half-width of the predicted ego corridor, metres (documentation value;
    #: the corridor is measured in pixels from lane geometry at runtime).
    ego_path_width_m: float = 2.2
    #: Distance bands, metres - used only in combination with other evidence.
    distance_high_m: float = 8.0
    distance_medium_m: float = 20.0
    #: Below this input quality, certainty is downgraded.
    quality_floor: float = 0.35
    #: Per-class multipliers. Zero suppresses the class entirely.
    class_weights: dict[str, float] = field(
        default_factory=lambda: {
            "pedestrian": 1.25,
            "bicycle": 1.15,
            "motorcycle": 1.10,
            "car": 1.00,
            "truck": 1.05,
            "bus": 1.05,
            "traffic_light": 0.0,
            "traffic_sign": 0.0,
        }
    )
    #: Score thresholds, reported alongside the rule-based level.
    score_high: float = 0.70
    score_medium: float = 0.40

    def __post_init__(self) -> None:
        if self.ttc_high_seconds >= self.ttc_medium_seconds:
            raise ValueError("ttc_high_seconds must be < ttc_medium_seconds")
        if self.distance_high_m >= self.distance_medium_m:
            raise ValueError("distance_high_m must be < distance_medium_m")
        if self.min_track_age_frames < 1:
            raise ValueError("min_track_age_frames must be >= 1")
        if not 0.0 <= self.quality_floor <= 1.0:
            raise ValueError("quality_floor must be in [0, 1]")
        if self.score_medium >= self.score_high:
            raise ValueError("score_medium must be < score_high")


class HeuristicRiskEstimator(RiskEstimator):
    """Explainable, rule-gated collision-risk scoring."""

    def __init__(self, config: RiskConfig | None = None) -> None:
        self.config = config or RiskConfig()

    # ------------------------------------------------------------------ info

    @property
    def info(self) -> ModelInfo:
        return ModelInfo(
            name="heuristic-risk",
            stage="risk",
            backend="heuristic",
            version="1.0.0",
            available=True,
            device="cpu",
            limitations=[
                "NOT a safety-certified model. Not validated against ISO 26262, "
                "ISO 21448/SOTIF or any automotive standard.",
                "Inherits every error in the depth stage; with an uncalibrated "
                "camera the absolute thresholds are approximate.",
                "Assumes the ego vehicle continues straight; it does not model "
                "steering input, which it has no access to.",
                "TTC assumes constant relative velocity over the horizon.",
                "The ego corridor is estimated from lane geometry when "
                "available and from image centre otherwise.",
            ],
        )

    # ------------------------------------------------------------------ main

    def assess(
        self,
        tracks: list[Track],
        lanes: LaneResult,
        frame_shape: tuple[int, int],
        timestamp: float = 0.0,
    ) -> tuple[RiskAssessment, list[RiskAssessment]]:
        if not self.config.enabled:
            return (
                RiskAssessment(
                    level=RiskLevel.UNKNOWN,
                    reason="Risk estimation disabled by configuration",
                    timestamp=timestamp,
                ),
                [],
            )

        height, width = frame_shape
        per_track = [
            self._assess_track(track, lanes, width, height, timestamp)
            for track in tracks
            if track.confirmed and track.class_name not in INFRASTRUCTURE_CLASSES
        ]

        if not per_track:
            return (
                RiskAssessment(
                    level=RiskLevel.LOW,
                    score=0.0,
                    reason=(
                        "No confirmed road users are being tracked"
                        if not tracks
                        else "No confirmed road users among the current tracks"
                    ),
                    quality=1.0 if not tracks else 0.6,
                    timestamp=timestamp,
                ),
                [],
            )

        # The overall state is driven by the single worst object, ordered by
        # level severity first and score second. Averaging would let a crowd of
        # harmless distant cars mask one imminent hazard.
        worst = max(per_track, key=lambda a: (_SEVERITY[a.level], a.score))

        overall = RiskAssessment(
            level=worst.level,
            score=worst.score,
            ttc_seconds=worst.ttc_seconds,
            reason=worst.reason,
            quality=worst.quality,
            track_id=worst.track_id,
            class_name=worst.class_name,
            timestamp=timestamp,
            factors=dict(worst.factors),
        )

        # Report only the assessments worth surfacing in the timeline.
        events = [a for a in per_track if a.level in (RiskLevel.MEDIUM, RiskLevel.HIGH)]
        events.sort(key=lambda a: (_SEVERITY[a.level], a.score), reverse=True)
        return overall, events

    # ------------------------------------------------------------- per-track

    def _assess_track(
        self,
        track: Track,
        lanes: LaneResult,
        width: int,
        height: int,
        timestamp: float,
    ) -> RiskAssessment:
        cfg = self.config
        class_weight = cfg.class_weights.get(track.class_name, 1.0)

        if class_weight <= 0.0:
            return RiskAssessment(
                level=RiskLevel.LOW,
                score=0.0,
                reason=f"{track.class_name} is infrastructure, not a collision partner",
                quality=1.0,
                track_id=track.track_id,
                class_name=track.class_name,
                timestamp=timestamp,
            )

        distance = track.distance_m
        depth_quality = track.depth.quality if track.depth else 0.0
        lateral_ratio, in_path = self._lateral_position(track, lanes, width)

        # --- Input quality ------------------------------------------------
        maturity = min(1.0, track.hits / max(cfg.min_track_age_frames * 2, 1))
        quality = float(
            np.clip(0.45 * depth_quality + 0.30 * track.confidence + 0.25 * maturity, 0.0, 1.0)
        )

        if distance is None:
            return RiskAssessment(
                level=RiskLevel.UNKNOWN,
                score=0.0,
                ttc_seconds=None,
                reason=(
                    f"Distance unavailable for {track.class_name} #{track.track_id}; "
                    "cannot assess collision risk"
                ),
                quality=quality,
                track_id=track.track_id,
                class_name=track.class_name,
                timestamp=timestamp,
                factors={"lateral_ratio": lateral_ratio},
            )

        # --- Factors ------------------------------------------------------
        # Proximity: 1.0 at the HIGH band, decaying to 0 at the MEDIUM band.
        proximity = float(
            np.clip(
                (cfg.distance_medium_m - distance)
                / max(cfg.distance_medium_m - cfg.distance_high_m, 1e-6),
                0.0,
                1.0,
            )
        )
        # Lateral: 1.0 dead ahead, 0 at the corridor edge.
        lateral = float(np.clip(1.0 - abs(lateral_ratio), 0.0, 1.0))

        closing_speed = track.velocity_mps  # negative = approaching
        ttc = self._time_to_collision(distance, closing_speed, depth_quality)

        if ttc is not None:
            urgency = float(
                np.clip(
                    (cfg.ttc_medium_seconds - ttc)
                    / max(cfg.ttc_medium_seconds - cfg.ttc_high_seconds, 1e-6),
                    0.0,
                    1.0,
                )
            )
        else:
            urgency = 0.0

        factors = {
            "proximity": proximity,
            "lateral": lateral,
            "urgency": urgency,
            "class_weight": class_weight,
            "quality": quality,
            "lateral_ratio": lateral_ratio,
        }

        # TTC dominates when it exists; otherwise proximity and alignment carry
        # the score, but only enough to reach MEDIUM (see the gates below).
        base = 0.55 * urgency + 0.25 * proximity + 0.20 * lateral
        score = float(np.clip(base * class_weight * (0.6 + 0.4 * quality), 0.0, 1.0))

        level, reason = self._decide_level(
            track=track,
            score=score,
            ttc=ttc,
            distance=distance,
            in_path=in_path,
            lateral_ratio=lateral_ratio,
            closing_speed=closing_speed,
            quality=quality,
        )

        return RiskAssessment(
            level=level,
            score=score,
            ttc_seconds=ttc,
            reason=reason,
            quality=quality,
            track_id=track.track_id,
            class_name=track.class_name,
            timestamp=timestamp,
            factors=factors,
        )

    # -------------------------------------------------------------- decision

    def _decide_level(
        self,
        *,
        track: Track,
        score: float,
        ttc: float | None,
        distance: float,
        in_path: bool,
        lateral_ratio: float,
        closing_speed: float | None,
        quality: float,
    ) -> tuple[RiskLevel, str]:
        """Apply the gating rules and produce the explanation string."""
        cfg = self.config
        label = f"{track.class_name} #{track.track_id}"
        closing = closing_speed is not None and closing_speed < -0.2
        speed_text = f"{abs(closing_speed):.1f}" if closing_speed is not None else "unknown"

        # Rule 3 - poor input quality caps certainty.
        if quality < cfg.quality_floor:
            return (
                RiskLevel.UNKNOWN,
                f"{label}: input quality {quality:.2f} below floor "
                f"{cfg.quality_floor:.2f} (depth or tracking unreliable) - "
                "risk not asserted",
            )

        # Rule 1 - outside the predicted ego path cannot be HIGH.
        if not in_path:
            if score >= cfg.score_medium and abs(lateral_ratio) < 1.6 and closing:
                return (
                    RiskLevel.MEDIUM,
                    f"{label} is outside the ego path (lateral {lateral_ratio:+.2f} "
                    f"lane-half-widths) but closing at {speed_text} m/s "
                    "- monitoring for cut-in",
                )
            return (
                RiskLevel.LOW,
                f"{label} is outside the predicted ego path "
                f"(lateral {lateral_ratio:+.2f} lane-half-widths)",
            )

        # Rule 2 - HIGH needs temporal evidence.
        has_evidence = (
            track.age >= cfg.min_track_age_frames and track.hits >= cfg.min_track_age_frames
        )

        if ttc is not None and ttc <= cfg.ttc_high_seconds:
            if not has_evidence:
                return (
                    RiskLevel.MEDIUM,
                    f"{label}: TTC {ttc:.1f}s is in the HIGH band but the track is "
                    f"only {track.age} frames old (needs {cfg.min_track_age_frames}) "
                    "- insufficient temporal evidence, capped at MEDIUM",
                )
            return (
                RiskLevel.HIGH,
                f"{label} in ego path at {distance:.1f} m, closing at "
                f"{speed_text} m/s - TTC {ttc:.1f}s "
                f"(below {cfg.ttc_high_seconds:.1f}s), confirmed over "
                f"{track.age} frames",
            )

        if ttc is not None and ttc <= cfg.ttc_medium_seconds:
            return (
                RiskLevel.MEDIUM,
                f"{label} in ego path at {distance:.1f} m - TTC {ttc:.1f}s "
                f"(below {cfg.ttc_medium_seconds:.1f}s)",
            )

        # Rule 1 restated - proximity alone never reaches HIGH.
        if distance <= cfg.distance_high_m:
            if closing and has_evidence:
                return (
                    RiskLevel.MEDIUM,
                    f"{label} in ego path at {distance:.1f} m and closing at "
                    f"{speed_text} m/s, but TTC is not in the HIGH band "
                    "- proximity alone does not justify HIGH",
                )
            return (
                RiskLevel.MEDIUM,
                f"{label} in ego path at {distance:.1f} m but not closing "
                "- proximity alone does not justify HIGH",
            )

        if distance <= cfg.distance_medium_m and closing:
            return (
                RiskLevel.MEDIUM,
                f"{label} in ego path at {distance:.1f} m, closing at {speed_text} m/s",
            )

        if closing_speed is None:
            return (
                RiskLevel.LOW,
                f"{label} in ego path at {distance:.1f} m; relative speed not yet "
                "estimable, so no TTC is asserted",
            )

        if closing:
            # Closing, but far enough away that TTC is outside both bands.
            horizon = f"TTC {ttc:.1f}s" if ttc is not None else "TTC not assertable"
            return (
                RiskLevel.LOW,
                f"{label} in ego path at {distance:.1f} m, closing at "
                f"{speed_text} m/s - {horizon}, outside the "
                f"{cfg.ttc_medium_seconds:.1f}s attention window",
            )

        return (
            RiskLevel.LOW,
            f"{label} in ego path at {distance:.1f} m, "
            + (
                f"receding at {speed_text} m/s"
                if closing_speed > 0.2
                else "holding station"
            ),
        )

    # -------------------------------------------------------------- geometry

    def _lateral_position(
        self, track: Track, lanes: LaneResult, width: int
    ) -> tuple[float, bool]:
        """Where the object sits relative to the ego corridor.

        Returns ``(lateral_ratio, in_path)`` where ``lateral_ratio`` is the
        offset in lane-half-widths: 0.0 dead ahead, +/-1.0 at the corridor edge.

        Lane geometry is used as the corridor reference when it is trustworthy;
        otherwise the image centre is used and the corridor is widened to reflect
        the extra uncertainty.
        """
        object_x, _ = track.bbox.bottom_center

        usable_lanes = (
            lanes.lane_center_x is not None
            and lanes.lane_confidence >= 0.35
            and not lanes.degraded
        )

        if usable_lanes:
            centre = float(lanes.lane_center_x)  # type: ignore[arg-type]
            half_width = width * 0.16
            if len(lanes.lanes) >= 2:
                y_eval = track.bbox.y2
                left_x = lanes.lanes[0].x_at(y_eval)
                right_x = lanes.lanes[1].x_at(y_eval)
                if np.isfinite(left_x) and np.isfinite(right_x):
                    measured = abs(right_x - left_x) / 2.0
                    if measured > 0:
                        half_width = measured
        else:
            centre = width / 2.0
            # No usable lanes: widen the corridor rather than pretend precision.
            half_width = width * 0.22

        half_width = max(half_width, width * 0.06)
        ratio = (object_x - centre) / half_width
        return float(ratio), bool(abs(ratio) <= 1.0)

    # ------------------------------------------------------------------- ttc

    def _time_to_collision(
        self, distance: float, closing_speed: float | None, depth_quality: float
    ) -> float | None:
        """Compute TTC, or ``None`` when it would not be mathematically valid.

        Requires a genuinely closing object, a usable depth quality, and a
        finite positive result. Everything else returns ``None`` rather than a
        misleading number.
        """
        if closing_speed is None or closing_speed >= -0.2:
            return None                     # stationary or receding
        if depth_quality < self.config.quality_floor * 0.6:
            return None                     # depth too poor for a rate estimate
        ttc = distance / abs(closing_speed)
        if not np.isfinite(ttc) or ttc <= 0:
            return None
        return float(min(ttc, 60.0))        # cap: beyond a minute is not useful


def summarise_ego_state(lanes: LaneResult) -> str:
    """One-line description of the ego vehicle's lane position, for the UI."""
    if lanes.degraded or lanes.ego_lane is EgoLane.UNKNOWN:
        return "Lane position unknown"
    if lanes.ego_lane is EgoLane.CENTER:
        return "Centred in lane"
    return f"Offset toward the {lanes.ego_lane.value} of the lane"
