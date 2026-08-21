"""Polynomial lane fitting utilities (pure NumPy).

Lane boundaries are fitted as ``x = f(y)`` - a polynomial in *row* space. Fitting
``y = f(x)`` would be ill-conditioned because lane markings are close to vertical
in image space, where a small change in x spans a huge change in y.

Everything here is deterministic and dependency-light so it can be unit-tested
without frames, models or OpenCV.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class PolyFit:
    """Result of a polynomial fit, with the diagnostics needed to judge it."""

    coefficients: list[float] = field(default_factory=list)
    #: Root-mean-square residual in pixels.
    rmse: float = float("inf")
    #: Number of points the fit used.
    support: int = 0
    #: Fraction of the image height the support points span, in [0, 1].
    coverage: float = 0.0
    ok: bool = True
    reason: str = ""

    def evaluate(self, y: float | np.ndarray) -> float | np.ndarray:
        return np.polyval(self.coefficients, y)

    def curvature_at(self, y: float) -> float | None:
        """Curvature 1/R of ``x = f(y)`` in pixel units, or ``None`` if undefined.

        Only meaningful for a degree >= 2 fit. Note this is *image-space*
        curvature: converting it to a road radius in metres requires camera
        calibration the platform does not assume it has.
        """
        if len(self.coefficients) < 3:
            return None
        # x = a y^2 + b y + c  ->  x' = 2ay + b,  x'' = 2a
        a = self.coefficients[-3]
        b = self.coefficients[-2]
        first = 2.0 * a * y + b
        second = 2.0 * a
        denom = (1.0 + first ** 2) ** 1.5
        if denom == 0 or not math.isfinite(denom):
            return None
        value = abs(second) / denom
        return float(value) if math.isfinite(value) else None


def fit_lane_polynomial(
    points: np.ndarray | list[tuple[float, float]],
    degree: int = 2,
    min_points: int = 12,
    image_height: float | None = None,
) -> PolyFit:
    """Fit ``x = f(y)`` through lane support points.

    Returns a :class:`PolyFit` with ``ok=False`` and a stated ``reason`` when the
    evidence is insufficient. Callers must not use the coefficients in that case
    - the platform does not fabricate lane geometry.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2) if len(points) else np.empty((0, 2))

    if pts.shape[0] < min_points:
        return PolyFit(support=int(pts.shape[0]), ok=False,
                       reason=f"insufficient support ({pts.shape[0]} < {min_points} points)")

    x, y = pts[:, 0], pts[:, 1]
    y_span = float(y.max() - y.min())
    if y_span < 1e-6:
        return PolyFit(support=int(pts.shape[0]), ok=False,
                       reason="degenerate support: all points share one image row")

    # Reduce the degree if the points cannot constrain it.
    effective_degree = min(degree, max(1, pts.shape[0] - 1))
    unique_rows = len(np.unique(np.round(y)))
    if unique_rows <= effective_degree:
        effective_degree = max(1, unique_rows - 1)

    try:
        coefficients = np.polyfit(y, x, effective_degree)
    except (np.linalg.LinAlgError, ValueError) as exc:
        return PolyFit(support=int(pts.shape[0]), ok=False, reason=f"fit failed: {exc}")

    if not np.all(np.isfinite(coefficients)):
        return PolyFit(support=int(pts.shape[0]), ok=False,
                       reason="fit produced non-finite coefficients")

    residuals = x - np.polyval(coefficients, y)
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    coverage = float(y_span / image_height) if image_height else 0.0

    return PolyFit(
        coefficients=[float(c) for c in coefficients],
        rmse=rmse,
        support=int(pts.shape[0]),
        coverage=min(1.0, coverage),
        ok=True,
    )


def fit_confidence(
    fit: PolyFit,
    *,
    rmse_tolerance_px: float = 22.0,
    ideal_support: int = 60,
) -> float:
    """Map fit diagnostics to a confidence in [0, 1].

    Three independent signals are combined multiplicatively so that any single
    weak signal caps the result - a tight fit through four points clustered in
    one image band should not score highly.
    """
    if not fit.ok:
        return 0.0

    fit_quality = 1.0 / (1.0 + (fit.rmse / max(rmse_tolerance_px, 1e-6)) ** 2)
    support_quality = min(1.0, fit.support / max(ideal_support, 1))
    coverage_quality = 0.35 + 0.65 * min(1.0, fit.coverage / 0.45)

    return float(np.clip(fit_quality * support_quality * coverage_quality, 0.0, 1.0))


def smooth_coefficients(
    previous: list[float] | None,
    current: list[float],
    alpha: float = 0.5,
) -> list[float]:
    """Exponentially smooth polynomial coefficients across frames.

    ``alpha`` is the weight of the *new* observation. Fits of differing degree
    are not blended - the new fit is taken as-is.
    """
    if not previous or len(previous) != len(current):
        return list(current)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return [alpha * c + (1.0 - alpha) * p for p, c in zip(previous, current, strict=True)]


def sample_curve(
    coefficients: list[float],
    y_start: float,
    y_end: float,
    num_points: int = 24,
) -> list[tuple[float, float]]:
    """Sample ``(x, y)`` points along a fitted curve for rendering."""
    if not coefficients or num_points < 2:
        return []
    ys = np.linspace(y_start, y_end, num_points)
    xs = np.polyval(coefficients, ys)
    return [(float(x), float(y)) for x, y in zip(xs, ys, strict=True) if math.isfinite(x)]


def lane_separation(left: list[float], right: list[float], y: float) -> float | None:
    """Horizontal gap between two fitted boundaries at row ``y``, in pixels."""
    if not left or not right:
        return None
    gap = float(np.polyval(right, y) - np.polyval(left, y))
    return gap if math.isfinite(gap) else None


def is_plausible_lane_pair(
    left: PolyFit,
    right: PolyFit,
    image_width: float,
    y_eval: float,
    *,
    min_width_ratio: float = 0.12,
    max_width_ratio: float = 1.10,
) -> tuple[bool, str]:
    """Sanity-check a left/right pair before trusting it.

    Rejects the classic classical-CV failure modes: both boundaries locking onto
    the same marking, a boundary crossing to the wrong side, or two lines
    diverging so fast they cannot describe one lane.
    """
    if not (left.ok and right.ok):
        return False, "one or both boundaries have no valid fit"

    width_near = lane_separation(left.coefficients, right.coefficients, y_eval)
    if width_near is None:
        return False, "lane width not computable"
    if width_near <= 0:
        return False, "boundaries are crossed (right is left of left)"

    ratio = width_near / max(image_width, 1.0)
    if ratio < min_width_ratio:
        return False, f"lane too narrow ({ratio:.2f} of frame width)"
    if ratio > max_width_ratio:
        return False, f"lane too wide ({ratio:.2f} of frame width)"

    # Compare near-field and far-field width: real lanes converge slightly with
    # distance in bird's-eye space, but not to nothing and not explosively.
    width_far = lane_separation(left.coefficients, right.coefficients, y_eval * 0.55)
    if width_far is not None and width_near > 0:
        convergence = width_far / width_near
        if convergence < 0.15:
            return False, "boundaries converge implausibly fast"
        if convergence > 3.0:
            return False, "boundaries diverge implausibly fast"

    return True, ""
