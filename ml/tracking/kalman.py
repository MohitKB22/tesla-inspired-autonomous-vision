"""Constant-velocity Kalman filter for bounding-box tracking.

State vector (7-dimensional), following the SORT formulation::

    x = [cx, cy, s, r, vx, vy, vs]

where ``cx, cy`` is the box centre, ``s`` its area, ``r`` its aspect ratio, and
``vx, vy, vs`` the corresponding velocities. Aspect ratio is modelled as constant
(no ``vr``) because it is dominated by detector jitter rather than real motion.

Area rather than width/height is tracked because area changes smoothly and
monotonically as an object approaches - which makes it a usable proxy for
longitudinal motion even without depth.

Implemented directly in NumPy: adding SciPy or FilterPy for 60 lines of linear
algebra would be a heavy dependency for a platform that must install cleanly on
a bare CPU machine.
"""

from __future__ import annotations

import numpy as np

from ml.types import BBox


def bbox_to_state(bbox: BBox) -> np.ndarray:
    """Convert a box to the ``[cx, cy, s, r]`` measurement vector."""
    width = max(bbox.width, 1e-6)
    height = max(bbox.height, 1e-6)
    cx, cy = bbox.center
    return np.array([cx, cy, width * height, width / height], dtype=np.float64)


def state_to_bbox(state: np.ndarray) -> BBox:
    """Convert ``[cx, cy, s, r, ...]`` back to a box, guarding degenerate values."""
    cx, cy, s, r = float(state[0]), float(state[1]), float(state[2]), float(state[3])
    s = max(s, 1e-6)
    r = max(r, 1e-6)
    width = float(np.sqrt(s * r))
    height = float(s / width) if width > 0 else 0.0
    return BBox(cx - width / 2.0, cy - height / 2.0, cx + width / 2.0, cy + height / 2.0)


class KalmanBoxFilter:
    """Linear Kalman filter over a single bounding box."""

    STATE_DIM = 7
    MEAS_DIM = 4

    def __init__(
        self,
        bbox: BBox,
        *,
        position_noise: float = 1.0,
        velocity_noise: float = 0.01,
        measurement_noise: float = 1.0,
    ) -> None:
        # State transition: constant velocity.
        self.F = np.eye(self.STATE_DIM)
        self.F[0, 4] = 1.0   # cx += vx
        self.F[1, 5] = 1.0   # cy += vy
        self.F[2, 6] = 1.0   # s  += vs

        # Measurement matrix: we observe cx, cy, s, r directly.
        self.H = np.zeros((self.MEAS_DIM, self.STATE_DIM))
        self.H[0, 0] = self.H[1, 1] = self.H[2, 2] = self.H[3, 3] = 1.0

        # Measurement noise: area and aspect are the noisiest observations.
        self.R = np.eye(self.MEAS_DIM) * measurement_noise
        self.R[2, 2] *= 10.0
        self.R[3, 3] *= 10.0

        # Process noise: velocities are far less certain than positions.
        self.Q = np.eye(self.STATE_DIM) * position_noise
        self.Q[4:, 4:] *= velocity_noise
        self.Q[-1, -1] *= 0.01

        # Initial covariance: velocities are entirely unknown at birth.
        self.P = np.eye(self.STATE_DIM) * 10.0
        self.P[4:, 4:] *= 1000.0

        self.x = np.zeros((self.STATE_DIM,), dtype=np.float64)
        self.x[:4] = bbox_to_state(bbox)

    # ------------------------------------------------------------------ steps

    def predict(self, dt: float = 1.0) -> BBox:
        """Advance the state by ``dt`` frames and return the predicted box."""
        if dt != 1.0:
            F = self.F.copy()
            F[0, 4] = F[1, 5] = F[2, 6] = dt
        else:
            F = self.F

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q

        # An object cannot have negative area; clamp before it poisons the state.
        if self.x[2] <= 0:
            self.x[2] = 1e-6
            self.x[6] = 0.0

        return state_to_bbox(self.x)

    def update(self, bbox: BBox) -> None:
        """Correct the state with a new measurement."""
        z = bbox_to_state(bbox)
        y = z - self.H @ self.x                      # innovation
        S = self.H @ self.P @ self.H.T + self.R      # innovation covariance

        try:
            K = self.P @ self.H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            # Singular covariance: skip the correction rather than crash the job.
            return

        self.x = self.x + K @ y
        identity = np.eye(self.STATE_DIM)
        self.P = (identity - K @ self.H) @ self.P
        self.P = 0.5 * (self.P + self.P.T)           # re-symmetrise for stability

    # ----------------------------------------------------------------- access

    @property
    def bbox(self) -> BBox:
        return state_to_bbox(self.x)

    @property
    def velocity(self) -> tuple[float, float]:
        """Centre velocity in pixels per frame."""
        return float(self.x[4]), float(self.x[5])

    @property
    def area_velocity(self) -> float:
        """Rate of change of box area, px^2/frame. Positive = approaching."""
        return float(self.x[6])

    @property
    def position_uncertainty(self) -> float:
        """Scalar summary of positional covariance, for track quality scoring."""
        return float(np.sqrt(max(self.P[0, 0] + self.P[1, 1], 0.0)))
