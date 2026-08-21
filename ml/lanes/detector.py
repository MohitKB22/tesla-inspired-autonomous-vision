"""Classical lane detection pipeline.

Stages: colour + gradient thresholding -> trapezoidal ROI -> perspective warp to
a bird's-eye view -> histogram seeding -> sliding-window pixel search ->
polynomial fit -> plausibility check -> temporal smoothing -> unwarp for
rendering.

The bird's-eye warp matters: in that space lane markings are near-vertical and
roughly parallel, so a sliding-window search is stable and a 2nd-order fit
describes real curvature rather than perspective distortion.

**Honesty rule.** When support is thin, the fit is poor, or the left/right pair
is implausible, the detector returns a degraded :class:`LaneResult` with an empty
``lanes`` list, ``ego_lane = UNKNOWN`` and a stated ``reason``. It never
extrapolates geometry it cannot see.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ml.base import LaneDetector, ModelInfo
from ml.lanes.fitting import (
    PolyFit,
    fit_confidence,
    fit_lane_polynomial,
    is_plausible_lane_pair,
    lane_separation,
    sample_curve,
    smooth_coefficients,
)
from ml.types import EgoLane, LaneLine, LaneResult


@dataclass
class LaneConfig:
    """Tuning parameters for the classical lane pipeline."""

    enabled: bool = True
    #: Everything above this fraction of frame height is ignored (sky/buildings).
    roi_top_ratio: float = 0.55
    canny_low: int = 60
    canny_high: int = 160
    poly_degree: int = 2
    min_points_for_fit: int = 12
    #: Below this confidence, geometry is suppressed entirely.
    min_confidence: float = 0.25
    #: EMA weight for the new frame's coefficients.
    smoothing: float = 0.5
    #: Sliding-window search parameters (bird's-eye space).
    num_windows: int = 10
    window_margin: int = 60
    min_pixels_to_recenter: int = 40
    #: Trapezoid defining the warp source, as fractions of (width, height).
    src_top_y: float = 0.62
    src_top_left_x: float = 0.44
    src_top_right_x: float = 0.56
    src_bottom_left_x: float = 0.06
    src_bottom_right_x: float = 0.94
    #: Warped canvas size.
    warp_width: int = 480
    warp_height: int = 360
    #: Consecutive low-confidence frames tolerated before state is dropped.
    max_stale_frames: int = 8
    #: Reject the frame outright when this fraction of the ROI is "lane pixel".
    #: Real markings are thin - a saturated mask means texture, noise or glare,
    #: not a road with lines on it.
    max_mask_density: float = 0.28
    #: Reject a fit whose residual exceeds this fraction of the search window.
    #: Points scattered across the whole corridor still admit a polynomial, but
    #: it describes nothing.
    max_rmse_ratio: float = 0.38

    def __post_init__(self) -> None:
        if not 0.0 < self.roi_top_ratio < 1.0:
            raise ValueError("roi_top_ratio must be in (0, 1)")
        if self.canny_low >= self.canny_high:
            raise ValueError("canny_low must be < canny_high")
        if self.poly_degree < 1:
            raise ValueError("poly_degree must be >= 1")
        if not 0.0 <= self.smoothing <= 1.0:
            raise ValueError("smoothing must be in [0, 1]")


@dataclass
class _LaneState:
    """Temporal state carried between frames."""

    left_coeffs: list[float] | None = None
    right_coeffs: list[float] | None = None
    confidence: float = 0.0
    stale_frames: int = 0


class ClassicalLaneDetector(LaneDetector):
    """Lane detector built from OpenCV primitives - no weights required."""

    def __init__(self, config: LaneConfig | None = None) -> None:
        self.config = config or LaneConfig()
        self._state = _LaneState()
        self._warp_matrix: np.ndarray | None = None
        self._unwarp_matrix: np.ndarray | None = None
        self._matrix_shape: tuple[int, int] | None = None

    # ------------------------------------------------------------------ info

    @property
    def info(self) -> ModelInfo:
        return ModelInfo(
            name="classical-lanes",
            stage="lanes",
            backend="classical",
            version="1.0.0",
            available=True,
            device="cpu",
            limitations=[
                "Assumes a roughly forward-facing camera and a flat road.",
                "Degrades in rain, snow, night, glare, worn or absent markings.",
                "The warp trapezoid is a fixed heuristic, not a calibrated "
                "homography; curvature is reported in pixel space only.",
                "Reports low confidence and ego_lane=unknown rather than "
                "guessing when evidence is weak.",
            ],
        )

    def reset(self) -> None:
        self._state = _LaneState()

    # ------------------------------------------------------------- geometry

    def _build_matrices(self, width: int, height: int) -> None:
        """Compute (and cache) the perspective warp for this frame size."""
        if self._matrix_shape == (width, height) and self._warp_matrix is not None:
            return
        cfg = self.config
        src = np.float32([
            [width * cfg.src_bottom_left_x, height * 0.95],
            [width * cfg.src_top_left_x, height * cfg.src_top_y],
            [width * cfg.src_top_right_x, height * cfg.src_top_y],
            [width * cfg.src_bottom_right_x, height * 0.95],
        ])
        dst = np.float32([
            [cfg.warp_width * 0.20, cfg.warp_height],
            [cfg.warp_width * 0.20, 0],
            [cfg.warp_width * 0.80, 0],
            [cfg.warp_width * 0.80, cfg.warp_height],
        ])
        self._warp_matrix = cv2.getPerspectiveTransform(src, dst)
        self._unwarp_matrix = cv2.getPerspectiveTransform(dst, src)
        self._matrix_shape = (width, height)

    def _threshold(self, frame: np.ndarray) -> np.ndarray:
        """Binary mask of likely lane-marking pixels.

        Combines three cues: bright/white pixels (HLS lightness), yellow pixels
        (HLS hue+saturation), and near-vertical gradient energy (Sobel-x). Any
        one alone is fragile; their union survives more conditions.
        """
        cfg = self.config
        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
        hue, lightness, saturation = hls[:, :, 0], hls[:, :, 1], hls[:, :, 2]

        # Adaptive white threshold: fixed values blow out in bright scenes.
        white_cut = float(np.clip(np.percentile(lightness, 92), 150, 245))
        white = (lightness >= white_cut).astype(np.uint8) * 255
        yellow = (((hue >= 15) & (hue <= 35)) & (saturation >= 80)).astype(np.uint8) * 255

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
        abs_sobel = np.absolute(sobel_x)
        peak = float(abs_sobel.max())
        if peak > 0:
            scaled = np.uint8(255 * abs_sobel / peak)
            gradient = (scaled >= 25).astype(np.uint8) * 255
        else:
            gradient = np.zeros_like(gray)

        edges = cv2.Canny(gray, cfg.canny_low, cfg.canny_high)
        combined = cv2.bitwise_or(cv2.bitwise_or(white, yellow), cv2.bitwise_and(gradient, edges))
        return cv2.morphologyEx(combined, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    def _apply_roi(self, mask: np.ndarray) -> np.ndarray:
        """Zero out everything outside the road trapezoid."""
        height, width = mask.shape[:2]
        cfg = self.config
        polygon = np.array([[
            (int(width * 0.02), height),
            (int(width * cfg.src_top_left_x * 0.92), int(height * cfg.roi_top_ratio)),
            (int(width * (1 - (1 - cfg.src_top_right_x) * 0.92)), int(height * cfg.roi_top_ratio)),
            (int(width * 0.98), height),
        ]], dtype=np.int32)
        roi = np.zeros_like(mask)
        cv2.fillPoly(roi, polygon, 255)
        return cv2.bitwise_and(mask, roi)

    # ------------------------------------------------------------ search

    def _sliding_window_search(self, warped: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Find left/right lane pixels in the bird's-eye mask."""
        cfg = self.config
        height, width = warped.shape[:2]

        # Seed from the column histogram of the lower half.
        histogram = np.sum(warped[height // 2:, :], axis=0)
        if histogram.max() == 0:
            return np.empty((0, 2)), np.empty((0, 2))

        midpoint = width // 2
        left_base = int(np.argmax(histogram[:midpoint]))
        right_base = int(np.argmax(histogram[midpoint:]) + midpoint)

        nonzero_y, nonzero_x = warped.nonzero()
        window_height = max(1, height // cfg.num_windows)
        left_current, right_current = left_base, right_base
        left_indices: list[np.ndarray] = []
        right_indices: list[np.ndarray] = []

        for window in range(cfg.num_windows):
            y_low = height - (window + 1) * window_height
            y_high = height - window * window_height
            in_band = (nonzero_y >= y_low) & (nonzero_y < y_high)

            left_hits = np.where(
                in_band
                & (nonzero_x >= left_current - cfg.window_margin)
                & (nonzero_x < left_current + cfg.window_margin)
            )[0]
            right_hits = np.where(
                in_band
                & (nonzero_x >= right_current - cfg.window_margin)
                & (nonzero_x < right_current + cfg.window_margin)
            )[0]

            left_indices.append(left_hits)
            right_indices.append(right_hits)

            # Recentre the next window only on solid evidence.
            if len(left_hits) > cfg.min_pixels_to_recenter:
                left_current = int(np.mean(nonzero_x[left_hits]))
            if len(right_hits) > cfg.min_pixels_to_recenter:
                right_current = int(np.mean(nonzero_x[right_hits]))

        def gather(indices: list[np.ndarray]) -> np.ndarray:
            if not indices:
                return np.empty((0, 2))
            flat = np.concatenate(indices)
            if flat.size == 0:
                return np.empty((0, 2))
            return np.stack([nonzero_x[flat], nonzero_y[flat]], axis=1).astype(np.float64)

        return gather(left_indices), gather(right_indices)

    # ------------------------------------------------------------ pipeline

    def detect(self, frame: np.ndarray) -> LaneResult:
        if not self.config.enabled:
            return LaneResult(reason="lane detection disabled by configuration")
        if frame is None or frame.size == 0:
            return LaneResult(degraded=True, reason="empty frame")
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        cfg = self.config
        height, width = frame.shape[:2]
        self._build_matrices(width, height)
        if self._warp_matrix is None or self._unwarp_matrix is None:
            return self._degrade("failed to build perspective transform")

        mask = self._apply_roi(self._threshold(frame))
        warped = cv2.warpPerspective(
            mask, self._warp_matrix, (cfg.warp_width, cfg.warp_height), flags=cv2.INTER_NEAREST
        )

        # Density gate. Lane markings are sparse: on a real road the warped mask
        # is a few percent foreground. A saturated mask means the thresholding
        # latched onto texture, noise or glare, and any polynomial fitted
        # through it would be geometry the detector cannot actually see.
        density = float(np.count_nonzero(warped)) / float(warped.size or 1)
        if density > cfg.max_mask_density:
            return self._degrade(
                f"lane mask density {density:.2f} exceeds {cfg.max_mask_density:.2f} "
                "- the image lacks distinguishable lane markings"
            )

        left_points, right_points = self._sliding_window_search(warped)
        left_fit = fit_lane_polynomial(
            left_points, cfg.poly_degree, cfg.min_points_for_fit, cfg.warp_height
        )
        right_fit = fit_lane_polynomial(
            right_points, cfg.poly_degree, cfg.min_points_for_fit, cfg.warp_height
        )

        # Residual gate. A fit through points scattered across the whole search
        # corridor is arithmetically valid and physically meaningless, so it is
        # rejected before it can contribute confidence.
        rmse_limit = cfg.window_margin * cfg.max_rmse_ratio
        for fit, side in ((left_fit, "left"), (right_fit, "right")):
            if fit.ok and fit.rmse > rmse_limit:
                fit.ok = False
                fit.reason = (
                    f"{side} residual {fit.rmse:.1f}px exceeds {rmse_limit:.1f}px "
                    "- support points are scattered, not on a marking"
                )

        left_conf = fit_confidence(left_fit)
        right_conf = fit_confidence(right_fit)

        plausible, reject_reason = is_plausible_lane_pair(
            left_fit, right_fit, float(cfg.warp_width), float(cfg.warp_height) * 0.95
        )

        # A single trustworthy boundary is still useful; both-invalid is not.
        if not plausible:
            if left_conf >= cfg.min_confidence and right_conf < cfg.min_confidence:
                return self._single_boundary_result(
                    left_fit, left_conf, "left", width, height,
                    f"right boundary rejected: {reject_reason}",
                )
            if right_conf >= cfg.min_confidence and left_conf < cfg.min_confidence:
                return self._single_boundary_result(
                    right_fit, right_conf, "right", width, height,
                    f"left boundary rejected: {reject_reason}",
                )
            return self._degrade(reject_reason or "no plausible lane pair found")

        confidence = float(min(left_conf, right_conf))
        if confidence < cfg.min_confidence:
            return self._degrade(
                f"confidence {confidence:.2f} below floor {cfg.min_confidence:.2f}"
            )

        # Temporal smoothing, guarded by a staleness counter.
        left_coeffs = smooth_coefficients(
            self._state.left_coeffs, left_fit.coefficients, cfg.smoothing
        )
        right_coeffs = smooth_coefficients(
            self._state.right_coeffs, right_fit.coefficients, cfg.smoothing
        )
        self._state.left_coeffs = left_coeffs
        self._state.right_coeffs = right_coeffs
        self._state.confidence = confidence
        self._state.stale_frames = 0

        lanes = [
            self._to_lane_line("left", left_coeffs, left_conf, left_fit, width, height),
            self._to_lane_line("right", right_coeffs, right_conf, right_fit, width, height),
        ]

        # Lane centre, evaluated near the vehicle in bird's-eye space.
        #
        # The ego offset is computed in *warped* space on purpose. Both the
        # source and destination trapezoids are symmetric about the frame centre,
        # so the ego vehicle's forward axis maps to warp_width / 2 - and in that
        # space the lane width is not distorted by perspective, which makes the
        # offset/width ratio meaningful. The centre is projected back to image
        # space purely for rendering.
        y_eval = float(cfg.warp_height) * 0.95
        centre_warped = (
            float(np.polyval(left_coeffs, y_eval)) + float(np.polyval(right_coeffs, y_eval))
        ) / 2.0
        lane_width_warped = lane_separation(left_coeffs, right_coeffs, y_eval)
        offset_warped = centre_warped - cfg.warp_width / 2.0

        centre_image = self._unwarp_points([(centre_warped, y_eval)], width, height)
        lane_center_x = centre_image[0][0] if centre_image else None
        offset_image = None if lane_center_x is None else float(lane_center_x - width / 2.0)

        ego_lane = self._estimate_ego_lane(offset_warped, lane_width_warped, confidence)

        return LaneResult(
            lanes=lanes,
            lane_confidence=confidence,
            ego_lane=ego_lane,
            lane_center_x=lane_center_x,
            lane_offset_px=offset_image,
            degraded=False,
            reason="",
        )

    # ------------------------------------------------------------ helpers

    def _single_boundary_result(
        self,
        fit: PolyFit,
        confidence: float,
        side: str,
        width: int,
        height: int,
        reason: str,
    ) -> LaneResult:
        """One usable boundary: report it, but never infer the lane centre."""
        line = self._to_lane_line(side, fit.coefficients, confidence, fit, width, height)
        return LaneResult(
            lanes=[line],
            # Halve the confidence: one boundary is materially weaker evidence.
            lane_confidence=confidence * 0.5,
            ego_lane=EgoLane.UNKNOWN,
            lane_center_x=None,
            lane_offset_px=None,
            degraded=True,
            reason=reason,
        )

    def _degrade(self, reason: str) -> LaneResult:
        """Emit an explicitly degraded result and age out stale state."""
        self._state.stale_frames += 1
        if self._state.stale_frames > self.config.max_stale_frames:
            self._state.left_coeffs = None
            self._state.right_coeffs = None
        return LaneResult(
            lanes=[],
            lane_confidence=0.0,
            ego_lane=EgoLane.UNKNOWN,
            degraded=True,
            reason=reason,
        )

    def _to_lane_line(
        self,
        side: str,
        coefficients: list[float],
        confidence: float,
        fit: PolyFit,
        width: int,
        height: int,
    ) -> LaneLine:
        """Sample a fitted curve and project it back into image space."""
        warped_points = sample_curve(coefficients, float(self.config.warp_height), 0.0, 24)
        image_points = self._unwarp_points(warped_points, width, height)
        return LaneLine(
            side=side,
            points=image_points,
            coefficients=coefficients,
            confidence=confidence,
            support=fit.support,
        )

    def _unwarp_points(
        self, points: list[tuple[float, float]], width: int, height: int
    ) -> list[tuple[float, float]]:
        """Map bird's-eye points back to the original image."""
        if not points or self._unwarp_matrix is None:
            return []
        array = np.array([[p] for p in points], dtype=np.float32)
        transformed = cv2.perspectiveTransform(array, self._unwarp_matrix)
        result: list[tuple[float, float]] = []
        for point in transformed.reshape(-1, 2):
            x, y = float(point[0]), float(point[1])
            if np.isfinite(x) and np.isfinite(y) and -width <= x <= 2 * width and 0 <= y <= height:
                result.append((x, y))
        return result

    @staticmethod
    def _estimate_ego_lane(
        offset_px: float | None,
        lane_width_px: float | None,
        confidence: float,
    ) -> EgoLane:
        """Classify the ego vehicle's position within its lane.

        Both arguments must be in bird's-eye space, where the offset/width ratio
        is undistorted. Returns ``UNKNOWN`` unless the inputs are sound - a wrong
        lane call is worse than no lane call.
        """
        if offset_px is None or lane_width_px is None or lane_width_px <= 0:
            return EgoLane.UNKNOWN
        if confidence < 0.35:
            return EgoLane.UNKNOWN

        # Offset as a fraction of half the lane width:
        # 0.0 = centred, +/-1.0 = sitting on a boundary.
        normalised = offset_px / (lane_width_px / 2.0)
        if abs(normalised) > 2.5:      # implausible: geometry is probably wrong
            return EgoLane.UNKNOWN
        if normalised > 0.45:
            # Lane centre is right of the vehicle -> vehicle sits left of centre.
            return EgoLane.LEFT
        if normalised < -0.45:
            return EgoLane.RIGHT
        return EgoLane.CENTER
