# Imports
import copy
import json
import math
import os
from datetime   import datetime, timedelta
from functools  import lru_cache
from typing     import Any, Dict, List, Optional, Tuple
from scipy.linalg import block_diag

import pandas as pd
import numpy as np

# Local Imports
from app.projects.vessel_prediction import constants
from app.projects.vessel_prediction.ml import helper_math
from app.projects.vessel_prediction.ml import helper_functions as helper

# Debug
import logging
logger = logging.getLogger(__name__)

"""
Kalman Filter:
    F - State Transition: Predicts next state from current state
    P - Covariance: Uncertainty of state estimate
    Q - Process Noise: Uncertainty in your motion model
    H - Measurement Matrix: Maps state to measurement space
    R - Measurement Noise: Uncertainty in sensor readings
"""

# Gating / frame / model-contract logic lives in gating.py, residual_frame.py and model_io.py (all pure
# numpy, shared with the trainer and evaluate_model.py).  Removed from this file in v6: the drift-risk
# skip-gate (_drift_risk_score*, traffic_trust_cap, reversal_trust_floor*, apply_hard_turn_sign_confidence_vec),
# per-bucket gating (BUCKET_GATING_KEYS, resolve_gating_params, _bucket_for_rot), PRODUCTION_GATING_PARAMS,
# apply_gating_mode, _clamp_residual_along_cross_vec and _apply_deadband_along_cross.
# grep your other modules (paired_eval.py, the service layer) for those names before merging.
from app.projects.vessel_prediction.ml.gating import (
    GATING_MODES, GatingParams, gate_along_cross_m, speed_ms_from_velocity,
    TRAIN_DEADBAND_ALONG_M, TRAIN_DEADBAND_CROSS_M,
)

from app.projects.vessel_prediction.ml.residual_frame import along_cross_m_to_latlon, to_frame_metres
from app.projects.vessel_prediction.ml.model_io import NULL_POLICY_NATIVE, apply_null_policy, get_model_contract

TRAIN_DEADBAND_ALONG_KM = TRAIN_DEADBAND_ALONG_M / 1000.0   # kept for callers that imported them from here
TRAIN_DEADBAND_CROSS_KM = TRAIN_DEADBAND_CROSS_M / 1000.0

# --------------------------------------------------------------------------
# 1. VesselEKF class
# --------------------------------------------------------------------------

class VesselEKF:
    """
    Extended Kalman Filter with Coordinated Turn Rate (CTRV) motion model.

    State: [lat (deg), lon (deg), v (m/s), psi (rad), omega (rad/s)]
    Measurement: [lat, lon, sog (knots), cog (rad or deg)]

    Motion model (CTRV), propagated in bounded sub-steps of at most
    `future_substep_s` seconds, with the turn rate `omega` decaying
    exponentially toward zero (time constant `omega_decay_tau`) across
    every sub-step -- both in the real-time `predict()` step and in
    `predict_future()`'s look-ahead:

        omega_avg, omega_end = decay-averaged / end-of-step omega
        if |omega_avg| > omega_eps:
            lat += (v/omega_avg) * (sin(psi + omega_avg*dt) - sin(psi)) / deg_per_m
            lon += (v/omega_avg) * (-cos(psi + omega_avg*dt) + cos(psi)) / deg_per_m
        else:
            lat += v * cos(psi) * dt / deg_per_m
            lon += v * sin(psi) * dt / deg_per_m
        psi   += omega_avg * dt
        v      = v
        omega  = omega_end

    Jacobians are computed analytically (see `_compute_ctrv_jacobian`)
    and chained through the omega-decay to stay consistent with the
    state update above.

    ----------------------------------------------------------------
    Bug-fix notes:
      1. `predict_future()` used to linearize the *entire* look-ahead
         horizon (up to 30 min) in a single Jacobian/Q step. CTRV's F
         and Q are only locally valid; a single big-dt step made the
         uncertainty ellipse explode. Fixed by sub-stepping through the
         horizon in `future_substep_s`-sized chunks (shared with
         `predict()` via `_propagate_step`).
      2. `_build_Q`'s turn-rate term scaled as `(turn_noise*dt)**2`
         (quadratic in dt) while every other Q term scales linearly in
         dt (proper diffusion/Brownian scaling). Fixed to
         `(turn_noise**2)*dt`.
      3. The straight-vs-curved branch threshold (`eps`) was `1e-6`,
         far below realistic turn rates, so the numerically unstable
         `v/omega**2` branch was used almost always -- including for
         effectively-straight tracks. Raised to `omega_eps = 1e-4`
         (a class attribute, `self.omega_eps`) and shared by
         `predict()`, `predict_future()`, and `_compute_ctrv_jacobian`.
      4. `omega` used to decay only in `predict_future()` (forecasts)
         but never in `predict()` (the real-time step held the last
         measured turn rate constant between updates). Now both paths
         share `_propagate_step`, so omega decays consistently
         everywhere.
      5. `get_uncertainty_ellipse()` / `get_covariance()` used
         `np.linalg.eig` on a matrix that should be symmetric but can
         drift slightly asymmetric from floating-point error, which
         can yield complex eigenvalues. Now defensively symmetrized
         and decomposed with `np.linalg.eigh`.
      6. The COG-difference turn-rate estimate in `update()` is now
         gated on SOG (`omega_measure_min_sog_kn`): AIS course-over-
         ground is unreliable/noisy at very low speed, so we no longer
         fold that noise into the turn-rate estimate near a standstill.
      7. Minor: named the turn-rate clamp bound
         (`max_turn_rate_rad_s`) instead of a magic literal, and added
         defensive `P` symmetrization after every predict/update.
    ----------------------------------------------------------------
    """

    def __init__(self, dt=60.0):
        self.dt = dt
        self.x = np.zeros(5)          # [lat, lon, v, psi, omega]
        self.P = np.eye(5) * 100.0    # high initial uncertainty

        # ---- process noise (Q) ----
        # Position noise: ~10 m (converted to deg)
        self.pos_noise_m = 10.0
        # Speed noise: small (m/s^2 * dt)
        self.accel_noise = 0.05
        # Heading noise: small (rad²)
        self.heading_noise = np.radians(0.2)
        # Turn rate noise: rad/s²
        self.turn_noise = np.radians(1.0 / 60.0)

        # Q is time‑varying (depends on dt) – we'll build it in predict()
        self.Q = np.eye(5) * 0.01   # placeholder, overwritten in predict

        # ---- measurement noise (R) ----
        # Position: 15 m (converted to deg)
        R_pos = (15.0 / 111320.0) ** 2
        # SOG noise: 0.1 knots²
        R_sog = 0.1
        # COG noise: 2 degrees (radians²)
        R_cog = np.radians(2.0) ** 2
        self.R = np.diag([R_pos, R_pos, R_sog, R_cog])

        # ---- measurement matrix (H) ----
        # We observe lat, lon, sog (knots), cog (rad)
        # sog = v * 1.94384  (m/s -> knots)
        # cog = psi (rad)
        self.H = np.zeros((4, 5))
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.94384   # m/s -> knots
        self.H[3, 3] = 1.0       # psi -> cog (rad)

        self.initialized = False
        self.prev_timestamp = None
        self.prev_cog = None

        # Time constant (s) for exponential decay of the turn rate `omega`
        # toward zero, applied every sub-step in both predict() and
        # predict_future() (fix #4).
        self.omega_decay_tau = 300.0

        # (fix #3) Threshold below which we treat omega as ~0 and use the
        # straight-line motion equations instead of the curved (v/omega)
        # ones. Realistic vessel turn rates are on the order of 1e-4 to a
        # few x 1e-3 rad/s, so 1e-6 essentially never triggered the
        # straight-line branch, even for tracks going dead straight.
        self.omega_eps = 1e-4

        # (fix #1) Cap on the size of any single CTRV linearization step,
        # in seconds. predict() and predict_future() both sub-step through
        # longer gaps/horizons in chunks no larger than this, since F/Q
        # are first-order approximations only valid for small dt.
        self.future_substep_s = 60.0

        # (fix #6) Minimum SOG (knots) required before we trust a COG-diff
        # based turn-rate measurement. Below this, course-over-ground from
        # AIS is dominated by GPS/positional noise rather than real
        # heading change, so we skip folding it into the omega estimate.
        self.omega_measure_min_sog_kn = 1.0

        # (fix #7) Named turn-rate clamp (was a magic literal in update()).
        self.max_turn_rate_rad_s = np.radians(12.0) / 60.0  # 12 deg/min
        
        # (fix #6) Measurement noise for omega pseudo-measurement
        # COG diff is numerical derivative of two noisy COG readings
        # Typical COG noise: ~2-3° per reading, over 60s interval:
        # var = (3° / 60s in rad/s)^2 = (0.0524/60)^2 ≈ 7.6e-7
        # Start with (3 deg/min converted to rad/s)^2
        self.omega_measurement_noise = (np.radians(3.0) / 60.0) ** 2  # rad²/s²

    # ------------------------------------------------------------------
    # Helper methods (unit conversions, normalization)
    # ------------------------------------------------------------------
    def _normalize_angle(self, angle_rad):
        # """Normalize angle to [0, 2π)."""
        # return angle_rad % (2 * np.pi)
        """Normalize angle to [-π, π]."""
        return np.arctan2(
            np.sin(angle_rad),
            np.cos(angle_rad)
        )

    def _sog_to_v(self, sog_knots):
        return sog_knots / 1.94384   # knots -> m/s

    def _v_to_sog(self, v_ms):
        return v_ms * 1.94384        # m/s -> knots

    def _symmetrize(self, M):
        """Defensively force a matrix symmetric (fix #5/#7): repeated
        F @ P @ F.T + Q multiplications can drift slightly asymmetric
        due to floating-point rounding, which later breaks eigen-
        decomposition (np.linalg.eig can return complex eigenvalues for
        a near-, but not exactly, symmetric matrix)."""
        return 0.5 * (M + M.T)

    def _decayed_omega_avg_and_end(self, omega0, dt, tau=None):
        """
        Treat `omega0` as the turn rate at the *start* of an interval of
        length `dt`, decaying exponentially toward zero with time
        constant `self.omega_decay_tau`. Returns:
          omega_avg -- the constant turn rate that produces the same
                       total heading change over `dt` as the decaying
                       omega does; used to drive the CTRV position and
                       heading equations for this step.
          omega_end -- the actual (decayed) turn rate at the end of
                       `dt`; becomes the new state omega (fix #4: this
                       is what makes omega decay during predict() too,
                       not just predict_future()).
        """
        if tau is None:
            tau = self.omega_decay_tau
        
        if tau is None or tau <= 0 or dt <= 0:
            return omega0, omega0
        
        decay = np.exp(-dt / tau)
        heading_change = omega0 * tau * (1.0 - decay)
        omega_avg = heading_change / dt
        omega_end = omega0 * decay
        return omega_avg, omega_end

    def _effective_omega_decay_tau(self, rot_consistency: float) -> float:
        """
        Sustained, sign-consistent turns (rot_consistency near 1) decay slowly --
        the vessel is actually committing to a course change (channel transit,
        rounding a point). Jittery/inconsistent turns (rot_consistency near 0)
        are almost certainly rudder noise and should decay fast, same as today.
        Tune the endpoints against your fleet's actual sustained-turn duration
        distribution (look at how long |ROT| stays above HARD_MIN_RAD_PER_MIN
        with consistent sign in your ground truth).
        """
        if rot_consistency is None or np.isnan(rot_consistency):
            return self.omega_decay_tau  # fall back to current default (300s)
        tau_min, tau_max = 150.0, 900.0   # tune against real sustained-turn durations
        return tau_min + (tau_max - tau_min) * max(0.0, min(1.0, rot_consistency))


    def _propagate_step(self, lat, lon, v, psi, omega, dt, rot_consistency=None):
        """
        Propagate [lat, lon, v, psi, omega] forward by one bounded
        interval `dt` (fix #1: caller is responsible for keeping `dt`
        small -- see `future_substep_s`), letting omega decay across the
        step (fix #4), using the eps threshold fix (#3).

        Returns (lat_new, lon_new, psi_new, omega_end, F, dpsi) where F
        is the 5x5 Jacobian of this step w.r.t. [lat, lon, v, psi,
        omega] (the *starting* omega, with the decay chain-ruled in),
        and `dpsi` is the actual heading change applied this step
        (exposed for diagnostics / accumulating expected heading change
        over a multi-step horizon).
        """
        if rot_consistency is not None and not np.isnan(rot_consistency):
            tau = self._effective_omega_decay_tau(rot_consistency)
        else:
            tau = self.omega_decay_tau

        omega_avg, omega_end = self._decayed_omega_avg_and_end(omega, dt, tau)

        meters_per_deg_lat = 111320.0
        meters_per_deg_lon = 111320.0 * np.cos(np.radians(lat))

        if abs(omega_avg) > self.omega_eps:
            dpsi = omega_avg * dt
            dlat = (v / omega_avg) * (np.sin(psi + dpsi) - np.sin(psi))
            dlon = (v / omega_avg) * (-np.cos(psi + dpsi) + np.cos(psi))
        else:
            dpsi = omega_avg * dt
            dlat = v * np.cos(psi) * dt
            dlon = v * np.sin(psi) * dt

        lat_new = lat + dlat / meters_per_deg_lat
        lon_new = lon + dlon / meters_per_deg_lon
        psi_new = self._normalize_angle(psi + dpsi)

        # Jacobian w.r.t. omega_avg (same analytic formulas as before)...
        F = self._compute_ctrv_jacobian(
            np.array([lat, lon, v, psi, omega_avg]), dt
        )

        # ...then chain-rule column 4 through d(omega_avg)/d(omega_start)
        # and set F[4,4] = d(omega_end)/d(omega_start), since the state
        # we actually carry forward is omega_end, not omega_avg (fix #4).
        if tau is not None and tau > 0:
            decay = np.exp(-dt / tau)
            davg_dstart = tau * (1.0 - decay) / dt
        else:
            decay = 1.0
            davg_dstart = 1.0

        F[0, 4] *= davg_dstart
        F[1, 4] *= davg_dstart
        F[3, 4] *= davg_dstart
        F[4, 4] = decay

        return lat_new, lon_new, psi_new, omega_end, F, dpsi

    # ------------------------------------------------------------------
    # Prediction step (CTRV)
    # ------------------------------------------------------------------
    def predict(self, dt_actual=None, rot_consistency=None):
        """
        `rot_consistency`: OPTIONAL. Previously this was never threaded
        through from the filtering loop (ekf_filter_vessel), so every
        predict() step during history-filtering always decayed omega with
        the static self.omega_decay_tau (300s), while predict_future()
        (the actual forecast, called with the SAME state right after)
        suddenly switched to the rot_consistency-scaled dynamic tau. The
        point estimate carries over fine either way (update() re-corrects
        omega from measurements every step), but P[4,4] -- and therefore
        uncertainty_km and every gating threshold that scales off of it --
        was built up under the wrong decay assumption for vessels in a
        long, consistent turn. Pass rot_consistency here (see
        ekf_filter_vessel for how to compute a rolling value per-step) to
        keep the filtering and forecasting decay assumptions consistent;
        omitting it preserves the old (static-tau) behaviour exactly.
        """
        if not self.initialized:
            return

        dt_total = dt_actual if dt_actual is not None else self.dt
        dt_total = max(0.1, min(dt_total, 600.0))  # clamp to avoid numerical issues

        lat, lon, v, psi, omega = self.x
        P = self.P

        # (fix #1) Sub-step through dt_total in chunks no larger than
        # future_substep_s. For a typical ~60s AIS cadence this loop
        # runs once, same as before; it only matters when there's a
        # gap larger than one sub-step.
        step = min(self.future_substep_s, dt_total)
        t = 0.0
        Q = self.Q
        while t < dt_total - 1e-9:
            dt = min(step, dt_total - t)
            lat, lon, psi, omega, F, _ = self._propagate_step(
                lat, lon, v, psi, omega, dt, rot_consistency=rot_consistency
            )
            Q = self._build_Q(dt)
            P = F @ P @ F.T + Q
            P = self._symmetrize(P)
            t += dt

        self.x = np.array([lat, lon, v, psi, omega])
        self.P = P
        self.Q = Q  # last sub-step's Q, kept for introspection/back-compat

    def _build_Q(self, dt):
        # Position noise in degrees² per second
        pos_noise_deg2_per_s = (self.pos_noise_m / 111320.0) ** 2
        
        # Speed noise: acceleration uncertainty (m/s²) → velocity uncertainty (m/s)²
        # Proper Brownian motion scaling: σ² * dt
        vel_noise = (self.accel_noise ** 2) * dt
        
        # Heading noise: rad² * dt
        heading_noise = (self.heading_noise ** 2) * dt
        
        # Turn rate noise: (rad/s)² * dt
        turn_noise = (self.turn_noise ** 2) * dt
        
        return np.diag([
            pos_noise_deg2_per_s * dt,   # lat variance (deg²)
            pos_noise_deg2_per_s * dt,   # lon variance (deg²)
            vel_noise,                   # velocity variance (m/s)²
            heading_noise,               # heading variance (rad²)
            turn_noise,                  # turn rate variance (rad/s)²
        ])

    # ------------------------------------------------------------------
    # Update step
    # ------------------------------------------------------------------
    def update(self, z, timestamp=None):
        """
        z = [lat, lon, sog_knots, cog]  (cog in radians if USE_COG_RADIANS else degrees)
        """
        if not self.initialized:
            # initialize state from first measurement
            self.x[0] = z[0]                        # lat
            self.x[1] = z[1]                        # lon
            self.x[2] = self._sog_to_v(z[2])        # v (m/s)
            self.x[3] = self._normalize_angle(z[3]) # psi (rad)
            self.x[4] = 0.0                         # initial omega = 0

            self.prev_cog = z[3]
            self.initialized = True
            self.prev_timestamp = timestamp
            return

        omega_measured = None
        sog_knots = float(z[2])
        # Estimate turn rate from COG change
        if self.prev_timestamp is not None and timestamp is not None:
            dt = (timestamp - self.prev_timestamp).total_seconds()

            # (fix #6) Only trust a COG-diff turn-rate estimate when the
            # vessel is actually moving fast enough for COG to be
            # meaningful -- near a standstill, AIS course-over-ground is
            # dominated by GPS jitter, not real heading change.
            if dt > 0 and self.prev_cog is not None and sog_knots >= self.omega_measure_min_sog_kn:
                cog_change = np.arctan2(
                    np.sin(z[3] - self.prev_cog),
                    np.cos(z[3] - self.prev_cog)
                )

                omega_measured = cog_change / dt

        self.prev_cog = z[3]

        # ---- Kalman gain ----
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # ---- innovation (measurement residual) ----
        # Convert measurement to state space: sog -> v, cog -> psi
        z_hat = np.array([
            z[0],
            z[1],
            z[2],   # sog (knots) – already in measurement units
            z[3]    # cog (rad)
        ])
        y = z_hat - self.H @ self.x

        # Normalize angle residual for cog (psi)
        y[3] = np.arctan2(np.sin(y[3]), np.cos(y[3]))

        # ---- state update ----
        self.x = self.x + K @ y
        # Normalize psi
        self.x[3] = self._normalize_angle(self.x[3])
        # Ensure v >= 0
        self.x[2] = max(0.0, self.x[2])
        if omega_measured is not None:
            H_omega = np.zeros((1, 5))
            H_omega[0, 4] = 1.0

            # R_omega should reflect how noisy your COG-diff turn-rate estimate is
            # (it's a numerical derivative of two noisy COG readings -- not tiny).
            # Tune this against the empirical scatter of omega_measured vs.
            # ekf.x[4] pre-update, rather than picking alpha=0.2 by feel.
            R_omega = np.array([[self.omega_measurement_noise]])  # new tunable, e.g. (radians(3)/60)**2

            S_omega = H_omega @ self.P @ H_omega.T + R_omega
            K_omega = self.P @ H_omega.T @ np.linalg.inv(S_omega)
            y_omega = np.array([omega_measured - self.x[4]])

            self.x = self.x + (K_omega @ y_omega.reshape(1, 1)).flatten()
            self.P = (np.eye(5) - K_omega @ H_omega) @ self.P
            self.P = self._symmetrize(self.P)

        # ---- covariance update ---- (Joseph Form)
        I = np.eye(5)
        self.P = (I-K@self.H) @ self.P @ (I-K@self.H).T + K @ self.R @ K.T
        self.P = self._symmetrize(self.P)  # fix #5/#7

        self.prev_timestamp = timestamp

        omega_before_clip = self.x[4]
        self.x[4] = np.clip(
            self.x[4],
            -self.max_turn_rate_rad_s,
            self.max_turn_rate_rad_s,
        )

        clip_delta = abs(omega_before_clip - self.x[4])
        if clip_delta > 0:
            self.P[4, 4] += clip_delta ** 2   # honest: we just admitted the state estimate was off by this much
            self.P = self._symmetrize(self.P)

    # ------------------------------------------------------------------
    # Future prediction (uses CTRV, with turn‑decay, sub-stepped)
    # ------------------------------------------------------------------
    def predict_future(self, minutes_ahead, reference_timestamp=None, omega_rad_s=None, rot_consistency=None):
        """
        Predict future state using the current EKF state and CTRV
        propagation, decaying omega and sub-stepping through the
        horizon (fixes #1, #3, #4) instead of linearizing the whole
        horizon in one big step.

        If `omega_rad_s` is given, it overrides the current omega as
        the *starting* turn rate for the decay (useful for a turning
        rate estimate from an external source). Otherwise uses the
        EKF's own state omega.
        """
        if not self.initialized:
            raise ValueError("EKF not initialized.")

        if reference_timestamp is None:
            if self.prev_timestamp is None:
                raise ValueError("No reference timestamp.")
            base_ts = self.prev_timestamp
        else:
            base_ts = reference_timestamp

        lat, lon, v, psi, omega = self.x
        if omega_rad_s is not None:
            omega = omega_rad_s
        P = self.P.copy()

        dt_total = minutes_ahead * 60.0

        step = min(self.future_substep_s, dt_total) if dt_total > 0 else dt_total
        t = 0.0
        total_dpsi = 0.0
        while t < dt_total - 1e-9:
            dt = min(step, dt_total - t)
            lat, lon, psi, omega, F, dpsi = self._propagate_step(lat, lon, v, psi, omega, dt, rot_consistency=rot_consistency)
            Q = self._build_Q(dt)
            P = F @ P @ F.T + Q
            P = self._symmetrize(P)
            total_dpsi += dpsi
            t += dt

        lat_pred = lat
        lon_pred = lon
        psi_pred = psi
        v_pred = v
        heading_change = total_dpsi
        omega_eff = heading_change / dt_total if dt_total > 0 else 0.0

        # Convert to output
        sog_pred = self._v_to_sog(v_pred)

        # Uncertainty (trace of position covariance)
        pos_cov = P[:2, :2]

        lat_sigma_m = np.sqrt(max(pos_cov[0, 0], 0.0)) * 111320.0

        lon_sigma_m = (
            np.sqrt(max(pos_cov[1, 1], 0.0))
            * 111320.0
            * np.cos(np.radians(lat_pred))
        )

        uncertainty_km = (
            np.sqrt(lat_sigma_m**2 + lon_sigma_m**2)
            / 1000.0
        )

        # Build result dict
        result = {
            constants.EKF.MINUTES: minutes_ahead,
            constants.EKF.LAT: lat_pred,
            constants.EKF.LON: lon_pred,
            constants.EKF.SOG: sog_pred,
            constants.EKF.COG: psi_pred,  # in radians
            constants.EKF.HOG: psi_pred,
            constants.EKF.UNCERTAINTY_DEG2: np.trace(pos_cov),
            constants.EKF.UNCERTAINTY_KM: uncertainty_km,
            constants.EKF.COVARIANCE: pos_cov,
            constants.EKF.BASE_TIMESTAMP: base_ts,
            constants.GROUND_TRUTH.OMEGA_EFF: omega_eff,
            constants.GROUND_TRUTH.EXPECTED_HEADING_CHANGE: heading_change,
        }
        return result

    def predict_trajectory(self, total_minutes=30, step_minutes=1, omega_rad_s=None, rot_consistency=None):
        """
        Predict full trajectory using CTRV model.
        """
        steps = np.arange(step_minutes, total_minutes + step_minutes, step_minutes)
        predictions = []
        for minutes in steps:
            pred = self.predict_future(minutes, omega_rad_s=omega_rad_s, rot_consistency=rot_consistency)
            predictions.append(pred)
        return pd.DataFrame(predictions)

    def _compute_ctrv_jacobian(self, state, dt):
        """Analytic Jacobian of CTRV model w.r.t. state for a given dt.
        `state[4]` is treated as the (already decay-averaged, if
        applicable) constant turn rate driving the position/heading
        equations over this step -- see `_propagate_step`, which
        chain-rules this into the true d/d(omega_start) Jacobian."""
        lat, lon, v, psi, omega = state
        eps = self.omega_eps  # fix #3
        lat_rad = np.radians(lat)
        meters_per_deg_lat = 111320.0
        meters_per_deg_lon = 111320.0 * np.cos(lat_rad)

        F = np.eye(5)

        F[1, 0] = 0.0

        if abs(omega) > eps:
            dpsi = omega * dt
            F[0, 2] = (np.sin(psi + dpsi) - np.sin(psi)) / (omega * meters_per_deg_lat)
            F[0, 3] = (v / omega) * (np.cos(psi + dpsi) - np.cos(psi)) / meters_per_deg_lat
            F[0, 4] = (v / (omega**2)) * (np.sin(psi) - np.sin(psi + dpsi) + dpsi * np.cos(psi + dpsi)) / meters_per_deg_lat
            F[1, 2] = (-np.cos(psi + dpsi) + np.cos(psi)) / (omega * meters_per_deg_lon)
            F[1, 3] = (v / omega) * (np.sin(psi + dpsi) - np.sin(psi)) / meters_per_deg_lon
            F[1, 4] = (v / (omega**2)) * (-np.cos(psi) + np.cos(psi + dpsi) + dpsi * np.sin(psi + dpsi)) / meters_per_deg_lon
        else:
            # Straight-line branch. The true limit of F[0,4]/F[1,4] as
            # omega->0 is finite (O(v*dt^2)) rather than exactly zero,
            # but with omega_eps raised to 1e-4 (fix #3) and dt bounded
            # to <= future_substep_s (fix #1), that residual term is
            # negligible for uncertainty-propagation purposes.
            F[0, 2] = np.cos(psi) * dt / meters_per_deg_lat
            F[0, 3] = -v * np.sin(psi) * dt / meters_per_deg_lat
            F[1, 2] = np.sin(psi) * dt / meters_per_deg_lon
            F[1, 3] = v * np.cos(psi) * dt / meters_per_deg_lon
            F[0, 4] = 0.0
            F[1, 4] = 0.0
        F[3, 4] = dt
        return F

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------
    def get_position(self):
        return self.x[0], self.x[1]

    def get_velocity(self):
        # Returns sog (knots), cog (degrees)
        v = self.x[2]
        psi = self.x[3]
        return self._v_to_sog(v), psi

    def get_covariance(self):
        self.P = self._symmetrize(self.P)  # fix #5/#7
        return self.P[:2, :2]

    def get_uncertainty_ellipse(self, sigma=2.447):
        cov_xy = self.P[:2, :2]
        cov_xy = self._symmetrize(cov_xy)  # fix #5

        # eigh (not eig): assumes/enforces a symmetric input and always
        # returns real eigenvalues/vectors sorted ascending, avoiding the
        # complex-eigenvalue results `eig` can produce from a
        # near-symmetric-but-not-quite matrix (see plots.py's
        # _fix_covariance_values, which was papering over exactly this).
        eig_vals, eig_vecs = np.linalg.eigh(cov_xy)
        eig_vals = np.clip(eig_vals, 0.0, None)  # guard tiny negative noise

        idx = np.argsort(eig_vals)[::-1]
        eig_vals = eig_vals[idx]
        eig_vecs = eig_vecs[:, idx]
        major = sigma * np.sqrt(eig_vals[0]) * 111320.0  # in metres
        minor = sigma * np.sqrt(eig_vals[1]) * 111320.0
        angle = np.arctan2(eig_vecs[1, 0], eig_vecs[0, 0])
        return major, minor, np.degrees(angle)

    def reset(self):
        self.x = np.zeros(5)
        self.P = np.eye(5) * 100
        self.Q = np.eye(5) * 0.01
        self.initialized = False
        self.prev_timestamp = None
        self.prev_cog = None

    def _cog_to_radians(self, cog):
        """Convert COG to radians regardless of input units."""
        if constants.USE_COG_RADIANS:
            return float(cog)
        else:
            return np.radians(float(cog))

    def _cog_to_degrees(self, cog):
        """Convert COG to degrees regardless of input units."""
        if constants.USE_COG_RADIANS:
            return np.degrees(float(cog))
        else:
            return float(cog)

# --------------------------------------------------------------------------
# 2. AIS Data Cleaning
# --------------------------------------------------------------------------

def _ensure_ais_motion_columns(
    df: pd.DataFrame,
    sog_col: str = constants.AIS.SOG_COL,
    cog_col: str = constants.AIS.COG_COL,
    lat_col: str = constants.AIS.LAT_COL,
    lon_col: str = constants.AIS.LON_COL,
) -> pd.DataFrame:
    """
    Ensure SOG/COG/lat/lon are present and non-null by DROPPING rows that
    aren't, rather than fabricating a fake ping. A NaN SOG/COG is not "the
    vessel didn't move" -- it's missing data (usually a gap-bridging row
    from preprocess_ais's `smoothed_df.loc[~valid_mask, col] = np.nan`, or
    a raw AIS dropout). Filling it with 0.0 hands the EKF a fabricated
    "stopped, heading 0 deg" measurement, which corrupts x/P for that
    step and every prediction/residual downstream of it until the filter
    recovers -- indistinguishable in the report from a genuine EKF error.
    """
    df = helper.ensure_pandas(df).copy()

    for col in (sog_col, cog_col, lat_col, lon_col):
        if col not in df.columns:
            raise ValueError(f"Required AIS column '{col}' is missing entirely.")

    before = len(df)
    df = df[df[sog_col].notna() & df[cog_col].notna() & df[lat_col].notna() & df[lon_col].notna()].copy()
    dropped = before - len(df)
    if dropped:
        logger.warning(f"_ensure_ais_motion_columns: dropped {dropped}/{before} rows with NaN SOG/COG/lat/lon")

    df[sog_col] = df[sog_col].astype(float)
    df[cog_col] = df[cog_col].astype(float)
    return df


def _direction_from_row(row: pd.Series) -> float:
    """
    Compute direction (heading or course) matching feature_engineering.py
    Uses HOG if valid (not 511° sentinel), otherwise falls back to COG.
    """
    hog = row.get(constants.AIS.HOG_COL)
    cog = row.get(constants.AIS.COG_COL)

    # Compute sentinel exactly as in feature_engineering.py
    heading_err_rad = math.radians(511)
    full_rot_rad = math.radians(360)
    heading_err_identifier = heading_err_rad % full_rot_rad

    precision = constants.AIS.ROUND_PRECISION.get(constants.AIS.HOG_COL, 5)
    hog_rounded = round(hog, precision)
    sentinel_rounded = round(heading_err_identifier, precision)

    # To align with feature_engineering.py,
    # return cog no matter what
    return float(cog)


def _split_time_ahead(minutes_ahead: int | float, timestamp) -> dict:
    """
    Convert a float minutes-ahead into a stable structure.
    Uses total_seconds as the canonical value, then derives minutes+seconds.
    """
    total_seconds = int(round(float(minutes_ahead) * 60.0))
    minutes = total_seconds // 60
    seconds = total_seconds % 60

    epoch_time = int(
        (timestamp + timedelta(seconds=total_seconds)).timestamp()
    )

    return {
        "total_seconds": total_seconds,
        "minutes": minutes,
        "seconds": seconds,
        "epoch_time": epoch_time
    }

def _build_prediction_minutes(
    predict_minutes: list[float],
    interval: int | float | None = None,
    interval_unit: str = "minutes",
) -> list[float]:
    if interval is None:
        return [float(m) for m in predict_minutes]

    start = float(min(predict_minutes))
    end = float(max(predict_minutes))

    if interval_unit == "seconds":
        step = float(interval) / 60.0
    elif interval_unit == "minutes":
        step = float(interval)
    else:
        raise ValueError("interval_unit must be 'minutes' or 'seconds'")

    out: list[float] = []
    current = start
    EPSILON = 1e-9
    while current <= end + EPSILON:
        out.append(round(current, 4))
        current += step
    return out

# --------------------------------------------------------------------------
# 3. Feature Computation (Raw, Training Aligned)
# --------------------------------------------------------------------------

def compute_raw_accel_from_df(df: pd.DataFrame) -> float:
    """
    Compute acceleration using raw SOG differences (matching feature_engineering.py).
    
    Returns:
        accel_m_s2: Acceleration in m/s²
    """
    # Ensure DataFrame is sorted by timestamp
    df = df.sort_values(constants.AIS.TIMESTAMP_COL)
    
    # Get the last 2 pings
    d = df.tail(2).copy()
    
    if len(d) < 2:
        return 0.0
    
    # Get SOG in knots, convert to m/s
    sog_knots = d[constants.AIS.SOG_COL].values.astype(float)
    sog_ms = sog_knots * 0.514444  # knots to m/s
    
    # Get timestamps
    ts = pd.to_datetime(d[constants.AIS.TIMESTAMP_COL])
    dt = (ts.iloc[-1] - ts.iloc[-2]).total_seconds()
    
    if dt <= 0:
        return 0.0
    
    # Raw finite difference: (v2 - v1) / dt
    accel = round((sog_ms[-1] - sog_ms[-2]) / dt, 5)
    
    return float(accel)


def compute_raw_rot_ang_accel_from_df(
    df: pd.DataFrame,
    window: int = 7,
    min_pings: int = 4
) -> Tuple[float, float]:
    """
    Compute rate of turn and angular acceleration using the SAME method as
    feature_engineering.py: raw finite differences from the last few pings.
    
    This matches what residual_error.py uses (_current_omega_rad_s) and what
    feature_engineering.py computes for training.
    
    Returns:
        rot_now_rad_per_min: Rate of turn in rad/min (matches feature_engineering.py)
        ang_accel_rad_per_min2: Angular acceleration in rad/min²
    """
    # Ensure DataFrame is sorted by timestamp
    df = df.sort_values(constants.AIS.TIMESTAMP_COL)
    

    d = df.tail(window).reset_index(drop=True)
    
    if len(d) < min_pings:
        return 0.0, 0.0
    
    # Get direction for each row (HOG if valid, else COG) — matching feature_engineering.py
    directions = np.array([_direction_from_row(d.iloc[i]) for i in range(len(d))])
    
    # Unwrap to handle wrap-around
    directions_unwrapped = np.unwrap(directions)
    
    # Get timestamps in seconds
    ts = pd.to_datetime(d[constants.AIS.TIMESTAMP_COL])
    t_sec = (ts - ts.iloc[0]).dt.total_seconds().values
    
    # Compute raw rate of turn (rad/min) matching feature_engineering.py:
    # ROT = (direction_diff) * 60 / dt_seconds
    # where direction_diff is wrapped to [-π, π]
    rot_values = []
    for i in range(1, len(d)):
        dt = t_sec[i] - t_sec[i-1]
        if dt <= 0:
            continue
        # Wrapped angular difference (same as ATAN2(SIN(diff), COS(diff)) in SQL)
        diff = directions_unwrapped[i] - directions_unwrapped[i-1]
        diff_wrapped = np.arctan2(np.sin(diff), np.cos(diff))
        rot = (diff_wrapped * 60.0) / dt  # rad/min
        rot_values.append(rot)
    
    if not rot_values:
        return 0.0, 0.0
    
    # Use the most recent ROT as the current one (matching feature_engineering.py)
    rot_now = round(rot_values[-1], 5)
    
    # Compute angular acceleration (matching feature_engineering.py):
    # ang_accel = (ROT - prev_ROT) / (dt * 60.0)
    # Using the last 3 points if available
    if len(rot_values) >= 2:
        # Find dt between the last two ROT calculations
        # This corresponds to the time between the last two pings
        dt_last = t_sec[-1] - t_sec[-2] if len(t_sec) >= 2 else 1.0
        if dt_last > 0:
            ang_accel = round(((rot_values[-1] - rot_values[-2]) / (dt_last * 60.0)), 5)  # rad/min²
        else:
            ang_accel = 0.0
    else:
        ang_accel = 0.0
    
    return float(rot_now), float(ang_accel)


def compute_rot_consistency(df: pd.DataFrame, window: int = 5) -> float:
    """
    Return a score [0,1] indicating how consistent the sign of the
    rate-of-turn has been over the last `window` pings, or None if
    there isn't enough history yet -- matches feature_engineering.py's
    SQL, which emits NULL (not 0) below 5 valid ROT observations.
    """
    df = df.sort_values(constants.AIS.TIMESTAMP_COL).tail(window + 1)
    if len(df) < window + 1:
        return None

    # Compute raw ROT for each consecutive pair
    directions = np.array([_direction_from_row(df.iloc[i]) for i in range(len(df))])
    directions_unwrapped = np.unwrap(directions)
    ts = pd.to_datetime(df[constants.AIS.TIMESTAMP_COL])
    t_sec = (ts - ts.iloc[0]).dt.total_seconds().values

    rots = []
    for i in range(1, len(df)):
        dt = t_sec[i] - t_sec[i-1]
        if dt <= 0:
            continue
        diff = directions_unwrapped[i] - directions_unwrapped[i-1]
        diff_wrapped = np.arctan2(np.sin(diff), np.cos(diff))

        rot = round(diff_wrapped * 60.0 / dt, 5)
        rots.append(rot)  # rad/min

    if len(rots) < window:
        return None

    current_sign = np.sign(rots[-1])
    if current_sign == 0:
        return 0.0

    # Count how many of the last N have the same sign
    # (you can also use a soft measure like (mean(rots) / (std(rots)+eps))
    last_n = rots[-window:]
    same_sign = sum(np.sign(r) == current_sign for r in last_n)
    return same_sign / len(last_n)


def compute_turn_duration_pings(df: pd.DataFrame, window: int = 20) -> int:
    """
    How many consecutive pings, ending at the LAST row of `df`, have had
    |ROT| >= constants.STRAIGHT_MAX_RAD_PER_MIN with a consistent sign.

    This is a streak that RESETS -- a jittery, sign-flipping wiggle drops
    the count back to 0/1, while a vessel actually committed to one
    direction (channel transit, rounding a point) keeps accumulating the
    longer the turn persists. That's different from compute_rot_consistency
    (a fixed-window fraction) and from a plain rolling count/average,
    neither of which resets on a sign flip or a straight-line gap -- see
    the turn_flags/turn_islands/turn_duration CTEs in feature_engineering.py
    for the equivalent SQL (gaps-and-islands over LAG/SIGN/ROW_NUMBER,
    since a plain window aggregate can't express "reset on break").

    Returns 0 if there isn't enough history, or if the last ping itself
    doesn't qualify as "turning" (matches the SQL's ELSE 0 branch).
    """
    d = df.sort_values(constants.AIS.TIMESTAMP_COL).tail(window + 1).reset_index(drop=True)
    if len(d) < 2:
        return 0

    directions = np.unwrap([_direction_from_row(d.iloc[i]) for i in range(len(d))])
    ts = pd.to_datetime(d[constants.AIS.TIMESTAMP_COL])
    t_sec = (ts - ts.iloc[0]).dt.total_seconds().values

    count = 0
    prev_sign = None
    for i in range(1, len(d)):
        dt = t_sec[i] - t_sec[i - 1]
        if dt <= 0:
            count = 0
            prev_sign = None
            continue

        diff = np.arctan2(
            np.sin(directions[i] - directions[i - 1]),
            np.cos(directions[i] - directions[i - 1]),
        )
        rot = diff * 60.0 / dt  # rad/min, same units as ROT_COL

        if abs(rot) < constants.STRAIGHT_MAX_RAD_PER_MIN:
            count = 0
            prev_sign = None
            continue

        sign = np.sign(rot)
        if prev_sign is not None and sign != prev_sign:
            count = 1  # sign flip: this ping starts a brand-new streak
        else:
            count += 1
        prev_sign = sign

    return int(count)


def compute_raw_rot_slope_from_df(df: pd.DataFrame, window: int = 5) -> float:
    """
    Compute slope of ROT (rad/min) over the last `window` pings.
    Uses a linear regression of ROT vs time (seconds).

    Returns NaN when there is not enough history (v5 returned 0.0, which the model cannot tell from
    "not turning at all"). Models trained with the legacy zero_fill_all policy get NaN->0 back in
    _rows_to_model_input, so v5 behaves exactly as before.
    """
    df = df.sort_values(constants.AIS.TIMESTAMP_COL).tail(window + 1)
    if len(df) < window + 1:
        return np.nan      # not enough history: NaN like the SQL feature's NULL (see model_io.NO_ZERO_FILL_FEATURES)

    # Compute ROT for each consecutive pair (same as feature_engineering)
    directions = np.array([_direction_from_row(df.iloc[i]) for i in range(len(df))])
    directions_unwrapped = np.unwrap(directions)
    ts = pd.to_datetime(df[constants.AIS.TIMESTAMP_COL])
    t_sec = (ts - ts.iloc[0]).dt.total_seconds().values

    rots = []
    times_sec  = []
    for i in range(1, len(df)):
        dt = t_sec[i] - t_sec[i-1]
        if dt <= 0:
            continue
        diff = directions_unwrapped[i] - directions_unwrapped[i-1]
        diff_wrapped = np.arctan2(np.sin(diff), np.cos(diff))
        rot = round(diff_wrapped * 60.0 / dt, 5)

        rots.append(rot)   # rad/min
        times_sec.append(t_sec[i])

    if len(rots) < window:
        return np.nan

    # Linear fit: slope = covariance(t, rot) / variance(t)
    t = np.array(times_sec, dtype=float) / 60.0
    r = np.array(rots, dtype=float)

    denominator = (
        len(t) * np.sum(t * t)
        - np.sum(t) ** 2
    )

    if denominator == 0:
        return 0.0

    slope = (
        len(t) * np.sum(t * r)
        - np.sum(t) * np.sum(r)
    ) / denominator

    return float(slope)  # rad/min²


def compute_engineered_features_form_payload(payload, sog: float, cog: float) -> Dict[str, float]:
    raw_ping_count  = payload.get(constants.POSTGRESQL.PING_COUNT) if payload else None
    # v6 FIX: fetch_fairway_and_traffic_features() turns a missing traffic-grid cell into ping_count = 0 (not None),
    # so `is not None` was True for EVERY row: has_traffic was always 1, skip_when_no_traffic never fired, and
    # heading_deviation / sog_anomaly were computed against a fake typical_heading of 0.0 and grid SOG of 0.0
    # (training has has_traffic=0 and NULL for those cells).  A cell that exists has ping_count >= 1.
    has_traffic     = 1                 if (raw_ping_count is not None and raw_ping_count > 0) else 0
    ping_count      = raw_ping_count    if raw_ping_count is not None else 0

    typical_heading     = payload.get(constants.POSTGRESQL.TYPICAL_HEADING)         if payload else None
    heading_consistency = payload.get(constants.POSTGRESQL.HEADING_CONSISTENCY_COL) if payload else None
    traffic_confidence  = payload.get(constants.POSTGRESQL.TRAFFIC_CONFIDENCE_COL)  if payload else None
    grid_typical_sog    = payload.get(constants.POSTGRESQL.GRID_TYPICAL_SOG)        if payload else None

    if has_traffic:
        heading_dev = np.arctan2(
            np.sin(cog - (typical_heading or 0.0)),
            np.cos(cog - (typical_heading or 0.0)),
        )
        sog_anomaly                 = sog - (grid_typical_sog or 0.0)
        log_traffic                 = round(np.log1p(ping_count), 5)
        heading_consistency         = heading_consistency if heading_consistency is not None else 0.0
        traffic_confidence          = traffic_confidence  if traffic_confidence  is not None else 0.0
        traffic_correction_signal   = heading_dev * heading_consistency * traffic_confidence
    else:
        heading_dev                 = np.nan
        sog_anomaly                 = np.nan
        log_traffic                 = 0.0
        heading_consistency         = 0.0
        traffic_confidence          = 0.0
        traffic_correction_signal   = np.nan

    return {
        constants.POSTGRESQL.HEADING_DEV_TRAFFIC_COL: heading_dev,
        constants.POSTGRESQL.SOG_ANOMALY_COL: sog_anomaly,
        constants.POSTGRESQL.LOG_TRAFFIC_COL: log_traffic,
        constants.POSTGRESQL.HAS_TRAFFIC_COL: has_traffic,
        constants.GROUND_TRUTH.TRAFFIC_CORRECTION_SIGNAL: traffic_correction_signal,
    }

def compute_raw_features_from_df(df: pd.DataFrame, target_timestamp: Optional[pd.Timestamp] = None) -> Dict[str, float]:
    """
    Compute ALL features using the SAME raw methods as feature_engineering.py
    and residual_error.py.
    
    This ensures apply_xgboost_residual_correction() matches training data
    feature definitions exactly.
    
    Returns:
        Dict with all feature values matching training feature names
    """
    # Get the latest ping for current state
    if target_timestamp is not None:
        # Find the row with the closest timestamp
        time_diffs = abs(df[constants.AIS.TIMESTAMP_COL] - target_timestamp)
        idx = time_diffs.idxmin()
        latest = df.loc[idx]
    else:
        latest = df.tail(1).iloc[0]
    
    # --- Velocity components (to matching feature_engineering.py) ---
    sog_ms  = latest[constants.AIS.SOG_COL] * 0.514444
    cog_rad = latest[constants.AIS.COG_COL] # COG is in radians if USE_COG_RADIANS

    vel_x = round(float(sog_ms * np.sin(cog_rad)), 5)
    vel_y = round(float(sog_ms * np.cos(cog_rad)), 5)
    
    # --- Acceleration (to matching feature_engineering.py) ---
    accel_now = compute_raw_accel_from_df(df)
    # --- Rate of turn and angular acceleration (to matching feature_engineering.py) ---
    rot_now, ang_accel_now = compute_raw_rot_ang_accel_from_df(df)

    rot_consistency = compute_rot_consistency(df)
    rot_slope       = compute_raw_rot_slope_from_df(df)
    turn_duration_pings = compute_turn_duration_pings(df)
    
    return {
        constants.POSTGRESQL.VEL_X_COL:         float(vel_x),
        constants.POSTGRESQL.VEL_Y_COL:         float(vel_y),
        constants.POSTGRESQL.ACCEL_COL:         float(accel_now),
        constants.POSTGRESQL.ANG_ACCEL_COL:     float(ang_accel_now),
        constants.POSTGRESQL.ROT_COL:           float(rot_now),
        constants.POSTGRESQL.ROT_CONSISTENCY:   float(rot_consistency) if rot_consistency is not None else np.nan,
        constants.POSTGRESQL.ROT_SLOPE:         float(rot_slope) if rot_slope is not None else np.nan,
        constants.POSTGRESQL.TURN_DURATION_PINGS_COL: float(turn_duration_pings),
    }

# --------------------------------------------------------------------------
# 4. EKF Filtering Loop + Batch
# --------------------------------------------------------------------------

def ekf_filter_vessel(df: pd.DataFrame, interval = 60, initial_dt = 60.0, return_all_states = False, return_ekf = False):
    """
    Apply Extended Kalman Filter to vessel AIS data.
    
    Parameters:
    -----------
    df : pandas DataFrame
        Vessel data with columns: timeStamp, latitudeDegrees, 
        longitudeDegrees, sog, cog
    interval : int
        Target interval in seconds between filter updates (default 60)
    initial_dt : float
        Initial time step in seconds (default 60)
    return_all_states : bool
        If True, return full state history
    return_ekf : bool
        If True, return ekf instance
    
    Returns:
    --------
    filtered_df : pandas DataFrame
        DataFrame with EKF filtered positions
    """
    from app.projects.vessel_prediction.ml import compare_shared_ekf

    df = helper.clean_ais_timestamps(df=df)
    df = _ensure_ais_motion_columns(df=df)

    # initialize EKF
    ekf = VesselEKF(dt=initial_dt)

    # storage for filtered results
    filtered_lats   = []
    filtered_lons   = []
    filtered_sogs   = []
    filtered_cogs   = []
    timestamps      = []
    uncertainties   = [] # position uncertainty (trace of cov)

    # prev_time = None

    # iterate through every row in df
    for pos, (idx, row) in enumerate(df.iterrows()):
        current_time = row[constants.AIS.TIMESTAMP_COL]

        # prepare measurement
        z = np.array([
            row[constants.AIS.LAT_COL],
            row[constants.AIS.LON_COL],
            float(row[constants.AIS.SOG_COL]),
            float(row[constants.AIS.COG_COL])
        ])

        # if prev_time is not None:
        #     dt_actual = (current_time - prev_time).total_seconds()
        #     dt_actual = max(1, min(dt_actual, 600))  # clamp between 1-600 seconds

        #     # FIX: previously always None here, so every predict() step
        #     # during filtering used the static omega_decay_tau (300s)
        #     # regardless of how consistent the vessel's turn has actually
        #     # been, while predict_future() (called right after, on the
        #     # same state) used the dynamic, rot_consistency-scaled tau.
        #     # Compute a rolling rot_consistency over the pings seen so
        #     # far (bounded window -- compute_rot_consistency only looks
        #     # at the last `window+1` rows anyway) so the filtering and
        #     # forecasting decay assumptions agree. Returns None until
        #     # there's enough history (same "not enough data yet" contract
        #     # as compute_rot_consistency itself), which predict()/
        #     # _propagate_step already handle by falling back to the
        #     # static tau -- so this is a strict improvement, never worse
        #     # than the old always-None behaviour.
        #     window_df = df.iloc[max(0, pos - 6):pos + 1]
        #     step_rot_consistency = compute_rot_consistency(window_df)
            
        #     # predict then update
        #     ekf.predict(dt_actual=dt_actual, rot_consistency=step_rot_consistency)
        #     ekf.update(z, timestamp=current_time)
        # else:
        #     # first measurement - just initialize
        #     ekf.update(z, timestamp=current_time)

        # predict + update (initialise on the first ping): same step as training and replay
        compare_shared_ekf.advance(ekf, z, current_time, df, pos)

        # Store filtered values
        lat, lon = ekf.get_position()
        sog_filt, cog_filt = ekf.get_velocity()
        
        filtered_lats.append(lat)
        filtered_lons.append(lon)
        filtered_sogs.append(sog_filt)
        filtered_cogs.append(cog_filt)
        timestamps.append(current_time)
        uncertainties.append(np.trace(ekf.get_covariance()))
        
        # prev_time = current_time
    
    # create output DataFrame
    filtered_df = pd.DataFrame({
        constants.AIS.TIMESTAMP_COL: timestamps,
        constants.AIS.LAT_COL: filtered_lats,
        constants.AIS.LON_COL: filtered_lons,
        constants.AIS.SOG_COL: filtered_sogs,
        constants.AIS.COG_COL: filtered_cogs,
        'uncertainty': uncertainties
    })

    # Print statistics
    logger.debug(f"EKF Filter Statistics:")
    logger.debug(f"  Original points: {len(df)}")
    logger.debug(f"  Filtered points: {len(filtered_df)}")
    logger.debug(f"  Mean position uncertainty: {np.mean(uncertainties):.6f} deg²")
    
    if return_ekf:
        return filtered_df, ekf
    
    return filtered_df


def process_all_vessels_with_ekf(
    df: pd.DataFrame,
    interval=60,
    min_points=5,
    predict_minutes=[5, 10, 15], # list of minutes for prediction
    verbose=True
) -> dict[str, Any]:
    """
    Process/group all vessels, run EKF filtering and produce future predictions.

    Returns:
    {vessel_key: {
        'filtered': filtered_df,
        'predictions': {minute: prediction_dict, ...}
     }, ...}
    """

    # ensure is pandas
    df = helper.ensure_pandas(df)
    
    grouped = helper.group_vessels(df)
    results = {}

    for vessel_key, vessel_df in grouped.items():
        if len(vessel_df) < min_points:
            if verbose:
                print(f"Skipping {vessel_key}: only {len(vessel_df)} points")
            continue

        if verbose:
            print(f"\nProcessing vessel {vessel_key}...")

        try:
            vessel_pdf = vessel_df.to_pandas()

            # Get EKF and filtered track
            filtered_df, ekf_instance = ekf_filter_vessel(
                vessel_pdf,
                interval=interval,
                return_all_states=False,
                return_ekf=True
            )

            # Same turn-rate estimate used in do_ekf/do_ekf_with_model --
            # without this, predict_future() silently defaults to
            # omega_rad_s=0.0 (straight line), same bug as apply_xgboost_
            # residual_correction() had before that fix.
            rot_consistency = compute_rot_consistency(vessel_pdf)

            # Prediction dict: {minutes: prediction_dict}
            predictions = {}
            for m in predict_minutes:
                try:
                    pred = ekf_instance.predict_future(m, rot_consistency=rot_consistency)
                    predictions[m] = pred
                except Exception as e:
                    print(f"  Prediction failed for +{m}min: {e}")
            
            results[vessel_key] = {
                'filtered': filtered_df,
                'predictions': predictions
            }

        except Exception as e:
            print(f"  Error processing {vessel_key}: {e}")

    print(f"\nProcessed {len(results)} vessels with EKF + prediction")
    return results

# --------------------------------------------------------------------------
# 5. Payload Builders
# --------------------------------------------------------------------------

def _ekf_prediction_payload(pred: dict, minutes_ahead: int | float) -> dict:
    """
    Canonical payload for exporting EKF predictions.
    Keeps only stable/public fields.
    """
    t = _split_time_ahead(minutes_ahead, timestamp=pred['base_timestamp'])

    return {
        "time_ahead": {
            "minutes": t["minutes"],
            "seconds": t["seconds"],
            # optionally keep canonical:
            # "total_seconds": t["total_seconds"],
        },
        constants.AIS.LAT_COL:  float(pred.get("lat")),
        constants.AIS.LON_COL:  float(pred.get("lon")),
        constants.AIS.SOG_COL:  float(pred.get("sog")),
        constants.AIS.COG_COL:  float(pred.get("cog")),
        constants.AIS.HOG_COL:  float(pred.get("hog")),
        "covariance":           pred["covariance"].tolist(),
        "uncertainty_km": float(pred.get("uncertainty_km")),
        "epoch_time": t['epoch_time']
    }

def GetVesselInitialInfo(df: pd.DataFrame) -> dict[str, Any]:
    df = df.copy()
    df[constants.AIS.TIMESTAMP_COL] = pd.to_datetime(df[constants.AIS.TIMESTAMP_COL])

    latest = df.loc[df["timeStamp"].idxmax()]

    time_ahead = {
        'minutes': 0,
        'seconds': 0
    }

    epoch = int(latest["timeStamp"].timestamp())

    return {
        'time_ahead': time_ahead,
        'latitudeDegrees': latest[constants.AIS.LAT_COL],
        'longitudeDegrees': latest[constants.AIS.LON_COL],
        'speed': latest[constants.AIS.SOG_COL],
        'course': latest[constants.AIS.COG_COL],
        'heading': latest[constants.AIS.HOG_COL],
        'covariance': [
            [
                0.0,
                0.0
            ],
            [
                0.0,
                0.0
            ]
        ],
        'uncertainty_km': 0.0,
        'epochTime': epoch
    }

def GetVesselPastInfo(df: pd.DataFrame, minutes_before: int) -> dict[str, Any]:
    # history = []

    df = df.copy()
    df[constants.AIS.TIMESTAMP_COL] = pd.to_datetime(df[constants.AIS.TIMESTAMP_COL])

    # Reference time (e.g. latest timestamp in the dataframe)
    ref_time = df[constants.AIS.TIMESTAMP_COL].max()

    # Filter the past 10 minutes
    past_min = df[
        (df[constants.AIS.TIMESTAMP_COL] >= ref_time - pd.Timedelta(minutes=minutes_before)) &
        (df[constants.AIS.TIMESTAMP_COL] <= ref_time)
    ]

    past_min["epochTime"] = df[constants.AIS.TIMESTAMP_COL].astype("int64") // 10**9
    past_min.drop(columns=constants.AIS.TIMESTAMP_COL, inplace=True)
    
    history = past_min.to_dict(orient="records")
    return history


class EKFPlotSettings:
    def __init__(self):
        self.show_original=True
        self.show_filtered=True
        self.show_predictions=True
        self.show_uncertainty=True
        self.plot_2d=True
        self.plot_3d=True


def do_ekf(df: pd.DataFrame, minutes_ahead: list[int], settings: EKFPlotSettings | None = None, plot: bool = False, save: bool = False) -> dict[str, Any]:
    df = helper.ensure_pandas(df=df)
    filtered_df, ekf_instance = ekf_filter_vessel(df=df, return_ekf=True)

    # Computed once -- it's the same value for every horizon since it only
    # depends on df's last few points, not on `minutes`. Recomputing it
    # inside the loop was redundant work, not a bug, but let's not do it
    # 3x.

    # rot_consistency = compute_rot_consistency(df)

    from app.projects.vessel_prediction.ml import compare_shared_ekf
    rot_consistency = compare_shared_ekf.latest_rot_consistency(df)

    predictions = {}
    vessel_preds = []
    for minutes in minutes_ahead:
        predictions[minutes] = ekf_instance.predict_future(minutes, rot_consistency=rot_consistency)
        vessel_preds.append(_ekf_prediction_payload(pred=predictions[minutes], minutes_ahead=minutes))
    
    vessel_meta = helper.get_vessel_info(df=df)
    all_results = []  # Or use dict for vessel_id->predictions
    all_results.append({
        "vessel": vessel_meta,
        "predictions": vessel_preds
    })
    
    pred_trajectory = ekf_instance.predict_trajectory(total_minutes=15)
    # if plot:
    #     from plots import plot_ekf_vessel_route # lazy import: matplotlib is slow to load and
    #                                             # is never needed on the Unity request path

    #     if settings is not None:
    #         plot_ekf_vessel_route(
    #             df=df,
    #             filtered_df=filtered_df,
    #             ekf_instance=ekf_instance,
    #             predictions=vessel_preds,
    #             pred_trajectory=pred_trajectory,
    #             show_original=settings.show_original,
    #             show_filtered=settings.show_filtered,
    #             show_predictions=settings.show_predictions,
    #             show_uncertainty=settings.show_uncertainty,
    #             plot_2d=settings.plot_2d,
    #             plot_3d=settings.plot_3d,
    #         )
    #     else:
    #         plot_ekf_vessel_route(
    #             df=df,
    #             filtered_df=filtered_df,
    #             ekf_instance=ekf_instance,
    #             predictions=vessel_preds,
    #             pred_trajectory=pred_trajectory
    #         )
    
    history = GetVesselPastInfo(df=filtered_df, minutes_before=15)
    
    prediction = []
    prediction.append(GetVesselInitialInfo(df=df))

    for point in vessel_preds:
        prediction.append({
            'time_ahead': point['time_ahead'],
            'latitudeDegrees': point[constants.AIS.LAT_COL],
            'longitudeDegrees': point[constants.AIS.LON_COL],
            'speed': point[constants.AIS.SOG_COL],
            'course': point[constants.AIS.COG_COL],
            'heading': point[constants.AIS.HOG_COL],
            'covariance': point['covariance'],
            'uncertainty_km': point['uncertainty_km'],
            'epochTime': point['epoch_time']
        })
    
    info = {}
    
    trajectory = {
        'vesselId': df[constants.VESSEL_KEY_COL].iloc[0],
        'vessel': info,
        'history': history,
        'prediction': prediction,
    }

    payload = {
        'trajectory': trajectory,
        'inRadians': constants.USE_COG_RADIANS
    }

    if save:
        outpath="test_files/all_vessel_predictions.json"
        with open(outpath, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"✅ Wrote all vessel predictions to {outpath}")

    return payload

def do_ekf_with_model(
    df: pd.DataFrame,
    minutes_ahead: list[int],
    settings: EKFPlotSettings | None = None,
    plot: bool = False,
    save: bool = False,
    xgb_model=None,
    xgb_feature_names: list | None = None,
    xgb_category_maps: dict | None = None,
    extra_payload: Dict[str, Any] | None = None,
    gating_kwargs: Dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    xgb_model / xgb_feature_names / xgb_category_maps are optional. When
    provided (e.g. via xgboost_residual_predict.load_trained_model), each
    per-horizon prediction's lat/lon is corrected with the trained residual
    model before the payload is built. Every other field -- and the overall
    payload shape -- is unchanged, whether or not a model is supplied.
    """

    df = helper.ensure_pandas(df=df)
    filtered_df, ekf_instance = ekf_filter_vessel(df=df, return_ekf=True)

    from app.projects.vessel_prediction.ml import compare_shared_ekf
    rot_consistency = compare_shared_ekf.latest_rot_consistency(df)

    predictions     = {}
    vessel_preds    = []
    for minutes in minutes_ahead:
        predictions[minutes] = ekf_instance.predict_future(minutes_ahead=minutes, reference_timestamp=ekf_instance.prev_timestamp, rot_consistency=rot_consistency)
        vessel_preds.append(_ekf_prediction_payload(pred=predictions[minutes], minutes_ahead=minutes))

    # Pure-EKF copy for comparison, taken *before* any XGBoost correction
    # below overwrites vessel_preds' lat/lon in place. _ekf_prediction_payload
    # already returns fresh dicts (not shared references back into
    # `predictions`), so a deepcopy here is equivalent to -- but far cheaper
    # than -- re-running predict_future a second time.
    vessel_preds_ekf = copy.deepcopy(vessel_preds)


    # --- Apply XGBoost correction (using RAW features) ---
    if xgb_model is not None:
        corrected, pipeline = apply_xgboost_residual_correction(
            df=df,
            ekf_instance=ekf_instance,
            model=xgb_model,
            feature_names=xgb_feature_names,
            category_maps=xgb_category_maps,
            minutes_ahead=minutes_ahead,
            prediction_timestamp=ekf_instance.prev_timestamp,
            extra_payload=extra_payload,
            ekf_predictions=predictions,  # <- Pass pre-computed to avoid duplicate
            gating_kwargs=gating_kwargs,
        )

        # Build final predictions with correction
        vessel_preds = []
        for m in minutes_ahead:
            corrected_pred = corrected[m]
            vessel_preds.append(_ekf_prediction_payload(
                pred=corrected_pred, 
                minutes_ahead=m
            ))
    else:
        raise ValueError(f"xgb_model is None")

    # Overwrite lat/lon only -- covariance, uncertainty, sog/cog/hog,
    # time_ahead, and epoch_time all stay exactly as the pure EKF
    # computed them, so the payload schema is untouched.
    for minutes, pred_payload in zip(minutes_ahead, vessel_preds):
        c = corrected[minutes]

        pred_payload[constants.AIS.LAT_COL] = float(c[constants.EKF.LAT])
        pred_payload[constants.AIS.LON_COL] = float(c[constants.EKF.LON])

    vessel_meta = helper.get_vessel_info(df=df)

    pred_trajectory = ekf_instance.predict_trajectory(total_minutes=15)

    all_results = []  # Or use dict for vessel_id->predictions
    all_results.append({
        "vessel": vessel_meta,
        "predictions": vessel_preds,
        "predictions_ekf": vessel_preds_ekf
    })

    # if plot:
    #     from plots import plot_ekf_vessel_route

    #     if settings is not None:
    #         plot_ekf_vessel_route(
    #             df=df,
    #             filtered_df=filtered_df,
    #             ekf_instance=ekf_instance,
    #             predictions=vessel_preds,
    #             pred_trajectory=pred_trajectory,
    #             show_original=settings.show_original,
    #             show_filtered=settings.show_filtered,
    #             show_predictions=settings.show_predictions,
    #             show_uncertainty=settings.show_uncertainty,
    #             plot_2d=settings.plot_2d,
    #             plot_3d=settings.plot_3d,
    #         )
    #     else:
    #         plot_ekf_vessel_route(
    #             df=df,
    #             filtered_df=filtered_df,
    #             ekf_instance=ekf_instance,
    #             predictions=vessel_preds,
    #             pred_trajectory=pred_trajectory
    #         )

    history = GetVesselPastInfo(df=filtered_df, minutes_before=15)
    initial = GetVesselInitialInfo(df=df)
    
    prediction = []
    prediction.append(initial)

    for point in vessel_preds:
        prediction.append({
            'time_ahead': point['time_ahead'],
            'latitudeDegrees': point[constants.AIS.LAT_COL],
            'longitudeDegrees': point[constants.AIS.LON_COL],
            'speed': point[constants.AIS.SOG_COL],
            'course': point[constants.AIS.COG_COL],
            'heading': point[constants.AIS.HOG_COL],
            'covariance': point['covariance'],
            'uncertainty_km': point['uncertainty_km'],
            'epochTime': point['epoch_time']
        })

    prediction_ekf = []

    prediction_ekf.append(initial)
    
    for point in vessel_preds_ekf:
        prediction_ekf.append({
            'time_ahead': point['time_ahead'],
            'latitudeDegrees': point[constants.AIS.LAT_COL],
            'longitudeDegrees': point[constants.AIS.LON_COL],
            'speed': point[constants.AIS.SOG_COL],
            'course': point[constants.AIS.COG_COL],
            'heading': point[constants.AIS.HOG_COL],
            'covariance': point['covariance'],
            'uncertainty_km': point['uncertainty_km'],
            'epochTime': point['epoch_time']
        })

    info = {
        
    }
    
    trajectory = {
        'vesselId': df[constants.VESSEL_KEY_COL].iloc[0],
        'vessel': info,
        'history': history,
        'prediction': prediction,
        'prediction_ekf': prediction_ekf,
    }

    payload = {
        'trajectory': trajectory,
        'inRadians': constants.USE_COG_RADIANS
    }

    if save:
        outpath="test_files/all_vessel_predictions.json"
        with open(outpath, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"✅ Wrote all vessel predictions to {outpath}")

    return payload

# --------------------------------------------------------------------------
# 6. JSON Exporters
# --------------------------------------------------------------------------

def ekf_predictions_to_json(
    df: pd.DataFrame,
    vessel_id_col=constants.VESSEL_KEY_COL,
    predict_minutes=[5, 10, 15],
    interval: int | float = None,
    interval_unit: str = "minutes",
    outdir="."
):
    """
    Runs EKF on a SINGLE vessel DataFrame and exports 5/10/15 min predictions to JSON.
    
    Args:
        df: pd.DataFrame for one vessel (must have AIS columns).
        vessel_id_col: column name for the vessel ID (default: constants.VESSEL_KEY_COL).
        predict_minutes: list of how many minutes ahead to predict.
        outdir: directory to write the JSON file to.
        
    Writes:
        <vessel_key>_predictions.json in outdir.
    """
    """
    interval_unit:
        "minutes" -> interval interpreted as minutes
        "seconds" -> interval interpreted as seconds
    """
    
    # ensure is pandas
    df = helper.ensure_pandas(df)

    if df.empty or vessel_id_col not in df.columns:
        print("❗ DataFrame is empty or missing vessel ID column.")
        return
    
    # The ekf_filter_vessel function returns both DataFrame & instance with return_ekf=True
    filtered_df, ekf_instance = ekf_filter_vessel(df, return_ekf=True)
    
    # Get vessel ID/key (first value in column)
    vessel_id = df[vessel_id_col].iloc[0]

    if interval is not None:
        predict_minutes = _build_prediction_minutes(
            predict_minutes=predict_minutes,
            interval=interval,
            interval_unit=interval_unit,
        )
    
    # Calculate future predictions
    rot_consistency = compute_rot_consistency(df)

    predictions = []
    for mins in predict_minutes:
        try:
            pred = ekf_instance.predict_future(mins, rot_consistency=rot_consistency)
            predictions.append(_ekf_prediction_payload(pred, mins))
        except Exception as e:
            print(f"⚠️ Prediction failed for +{mins}min: {e}")
    
    vessel_meta = helper.get_vessel_info(df=df)

    # Structure payload
    payload = {
        "vessel_id": str(vessel_id),
        "vessel": vessel_meta,
        "predictions": predictions
    }
    
    # Write to disk
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, f"{vessel_id}_predictions.json")
    with open(outpath, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"✅ Wrote predictions for {vessel_id} to {outpath}")

# Example usage:
# single_vessel_df = ... # a DataFrame with only one vessel's data
# ekf_predictions_to_json(single_vessel_df)

def ekf_all_vessel_predictions_to_json(
    df: pd.DataFrame, 
    predict_minutes=[5, 10, 15], 
    interval: int | float = None,
    interval_unit: str = "minutes",
    outpath="test_files/all_vessel_predictions.json"
):
    """
    Runs EKF for EVERY vessel in the DataFrame and writes one JSON file for all results.
    """
    # Group by vessel
    grouped = helper.group_vessels(df)
    all_results = []  # Or use dict for vessel_id->predictions

    if interval is not None:
        predict_minutes = _build_prediction_minutes(
            predict_minutes=predict_minutes,
            interval=interval,
            interval_unit=interval_unit,
        )

    for vessel_id, vessel_df in grouped.items():
        try:
            vessel_pdf = vessel_df.to_pandas()
            filtered_df, ekf_instance = ekf_filter_vessel(vessel_pdf, return_ekf=True)
            rot_consistency = compute_rot_consistency(vessel_pdf)

            vessel_preds = []
            for mins in predict_minutes:
                pred = ekf_instance.predict_future(mins, rot_consistency=rot_consistency)
                vessel_preds.append(_ekf_prediction_payload(pred, mins))

            vessel_meta = helper.get_vessel_info(df=vessel_df)
            all_results.append({
                "vessel_id": str(vessel_id),
                "vessel": vessel_meta,
                "predictions": vessel_preds
            })
        except Exception as e:
            print(f"Vessel {vessel_id}: prediction failed: {e}")

    # Write to a single JSON file
    with open(outpath, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"✅ Wrote all vessel predictions to {outpath}")

# --------------------------------------------------------------------------
# 7. Plotting
# --------------------------------------------------------------------------

# convenience function for quick single vessel analysis for full grouped dataset
def quick_vessel_ekf(df: pd.DataFrame, predict_minutes=[5, 10, 15], settings: EKFPlotSettings = None) -> dict[str, Any]:
    """
    Quick one-liner to run EKF on a single vessel and plot results.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with vesselKey column
    vessel_key : str
        Which vessel to analyze
    predict_minutes : list
        Minutes to predict ahead
    
    Returns:
    --------
    EKF results dictionary
    """

    # ensure is pandas
    df = helper.ensure_pandas(df)

    if constants.VESSEL_KEY_COL not in df.columns:
        print("No vessel key found!")
        return None

    if df.empty:
        print("Vessel does not have any entries...")
        return None

    if df[constants.VESSEL_KEY_COL].nunique(dropna=False) != 1:
        print("More than 1 vessel key found!")
        return None

    vessel_df = df.copy()
    vessel_key_value = df[constants.VESSEL_KEY_COL].iloc[0]

    print(f"Processing vessel: {vessel_key_value}")
    print(f"Data points: {len(vessel_df)}")
    print(f"Time range: {vessel_df[constants.AIS.TIMESTAMP_COL].min()} to {vessel_df[constants.AIS.TIMESTAMP_COL].max()}")

    # from plots import plot_vessel_ekf_old

    # if settings is None:
    #     # Run EKF with plotting
    #     results = plot_vessel_ekf_old(
    #         df                  = vessel_df,
    #         vessel_key          = vessel_key_value,
    #         predict_minutes     = predict_minutes,
    #         show_original       = True,
    #         show_filtered       = True,
    #         show_predictions    = True,
    #         show_uncertainty    = True,
    #         plot_2d             = True,
    #         plot_3d             = True
    #     )
    # else:
    #     results = plot_vessel_ekf_old(
    #         df                  = vessel_df,
    #         vessel_key          = vessel_key_value,
    #         predict_minutes     = predict_minutes,
    #         show_original       = settings.show_original,
    #         show_filtered       = settings.show_filtered,
    #         show_predictions    = settings.show_predictions,
    #         show_uncertainty    = settings.show_uncertainty,
    #         plot_2d             = settings.plot_2d,
    #         plot_3d             = settings.plot_3d
    #     )
    
    # return results

# --------------------------------------------------------------------------
# 10. Database Feature Lookup
# --------------------------------------------------------------------------

def fetch_fairway_and_traffic_features(cur, row_idx, lats, lons) -> dict:
    """
    Batched real-time lookup for vessels that have ONLY raw AIS pings --
    no ml.training_dataset_temp row to read fairway/traffic features from.
    Mirrors the `fairway` and `traffic` CTEs in feature_engineer() exactly,
    but against an arbitrary batch of (lat, lon) points instead of
    ais.vessel_pings, and issued ONCE per vessel instead of once per ping.

    Returns: dict[row_idx] -> {
        "nearest": str, "distance": float,
        "typical_heading": float | None, "heading_consistency": float | None,
        "grid_typical_sog": float | None, "grid_sog_spread": float | None,
        "ping_count": int | None, "vessel_count": int | None,
    }
    """
    if hasattr(cur, "lookup"):      # StaticLayers: no database
        return {i: cur.lookup(a, o) for i, a, o in zip(row_idx, lats, lons)}

    cur.execute(
        """
        WITH pts AS (
            SELECT * FROM UNNEST(%(row_idx)s::int[], %(lats)s::double precision[], %(lons)s::double precision[])
                AS t(row_idx, lat, lon)
        ),
        pts_geom AS (
            SELECT row_idx, ST_SetSRID(ST_MakePoint(lon, lat), 4326) AS geom
            FROM pts
        ),
        fairway AS (
            SELECT p.row_idx, f.name AS nearest_fairway,
                   ROUND(ST_Distance(p.geom::geography, f.geom::geography)::numeric, 5) AS distance_fairway
            FROM pts_geom p
            LEFT JOIN LATERAL (
                SELECT fw.name, fw.geom FROM gis_data.fairways fw
                -- fetch_fairway_and_traffic_features (batched)
                ORDER BY fw.geom::geography <-> p.geom::geography LIMIT 1
            ) f ON TRUE
        ),
        traffic AS (
            SELECT p.row_idx,
                CASE WHEN ATAN2(t.sin_hdg, t.cos_hdg) < 0
                     THEN ATAN2(t.sin_hdg, t.cos_hdg) + 2 * PI()
                     ELSE ATAN2(t.sin_hdg, t.cos_hdg) END AS typical_heading,
                t.heading_consistency, t.typical_sog AS grid_typical_sog,
                t.sog_spread AS grid_sog_spread, t.ping_count, t.vessel_count,
                LEAST(
                    1.0,
                    COALESCE(t.ping_count, 0) / 50.0
                )::numeric(5,4) AS traffic_confidence
            FROM pts_geom p
            LEFT JOIN LATERAL (
                SELECT * FROM gis_data.traffic_grid tg
                WHERE ST_Contains(tg.cell_geom, ST_Transform(p.geom, 32647))
                LIMIT 1
            ) t ON TRUE
        )
        SELECT fairway.row_idx, nearest_fairway, distance_fairway,
               typical_heading, heading_consistency,
               grid_typical_sog, grid_sog_spread, ping_count, vessel_count, traffic_confidence
        FROM fairway JOIN traffic USING (row_idx)
        """,
        {"row_idx": row_idx, "lats": lats, "lons": lons},
    )

    result = {}
    for row in cur.fetchall():
        # Safely convert values, handling None
        result[row["row_idx"]] = {
            constants.POSTGRESQL.NEAREST_FAIRWAY_COL: row[constants.POSTGRESQL.NEAREST_FAIRWAY_COL] or "UNKNOWN",
            constants.POSTGRESQL.DIST_FAIRWAY_COL: float(row[constants.POSTGRESQL.DIST_FAIRWAY_COL]) if row[constants.POSTGRESQL.DIST_FAIRWAY_COL] is not None else 0.0,
            constants.POSTGRESQL.TYPICAL_HEADING: float(row[constants.POSTGRESQL.TYPICAL_HEADING]) if row[constants.POSTGRESQL.TYPICAL_HEADING] is not None else None,
            constants.POSTGRESQL.HEADING_CONSISTENCY_COL: float(row[constants.POSTGRESQL.HEADING_CONSISTENCY_COL]) if row[constants.POSTGRESQL.HEADING_CONSISTENCY_COL] is not None else 0.0,
            constants.POSTGRESQL.GRID_TYPICAL_SOG: float(row[constants.POSTGRESQL.GRID_TYPICAL_SOG]) if row[constants.POSTGRESQL.GRID_TYPICAL_SOG] is not None else None,
            constants.POSTGRESQL.GRID_SOG_SPREAD: float(row[constants.POSTGRESQL.GRID_SOG_SPREAD]) if row[constants.POSTGRESQL.GRID_SOG_SPREAD] is not None else None,
            constants.POSTGRESQL.PING_COUNT: row[constants.POSTGRESQL.PING_COUNT] if row[constants.POSTGRESQL.PING_COUNT] is not None else 0,
            constants.POSTGRESQL.VESSEL_COUNT: row[constants.POSTGRESQL.VESSEL_COUNT] if row[constants.POSTGRESQL.VESSEL_COUNT] is not None else 0,
            constants.POSTGRESQL.TRAFFIC_CONFIDENCE_COL: float(row[constants.POSTGRESQL.TRAFFIC_CONFIDENCE_COL]) if row[constants.POSTGRESQL.TRAFFIC_CONFIDENCE_COL] is not None else 0.0,
        }
    
    return result


def fetch_fairway_and_traffic_features_single(cur, lat, lon) -> dict:
    """
    Lookup fairway and traffic features for a single (lat, lon) point.
    """

    lat = float(lat)
    lon = float(lon)

    if hasattr(cur, "lookup"):      # StaticLayers: no database
        return cur.lookup(lat, lon)

    cur.execute(
        """
        WITH pt AS (
            SELECT ST_SetSRID(
                ST_MakePoint(%(lon)s, %(lat)s),
                4326
            ) AS geom
        ),
        fairway AS (
            SELECT
                f.name AS nearest_fairway,
                ROUND(
                    ST_Distance(
                        pt.geom::geography,
                        f.geom::geography
                    )::numeric,
                    5
                ) AS distance_fairway
            FROM pt
            LEFT JOIN LATERAL (
                SELECT fw.name, fw.geom
                FROM gis_data.fairways fw
                -- fetch_fairway_and_traffic_features_single
                ORDER BY fw.geom::geography <-> pt.geom::geography
                LIMIT 1
            ) f ON TRUE
        ),
        traffic AS (
            SELECT
                CASE
                    WHEN ATAN2(t.sin_hdg, t.cos_hdg) < 0
                    THEN ATAN2(t.sin_hdg, t.cos_hdg) + 2 * PI()
                    ELSE ATAN2(t.sin_hdg, t.cos_hdg)
                END AS typical_heading,
                t.heading_consistency,
                t.typical_sog AS grid_typical_sog,
                t.sog_spread AS grid_sog_spread,
                t.ping_count,
                t.vessel_count,
                LEAST(
                    1.0,
                    COALESCE(t.ping_count, 0) / 50.0
                )::numeric(5,4) AS traffic_confidence
            FROM pt
            LEFT JOIN LATERAL (
                SELECT *
                FROM gis_data.traffic_grid tg
                WHERE ST_Contains(
                    tg.cell_geom,
                    ST_Transform(pt.geom, 32647)
                )
                LIMIT 1
            ) t ON TRUE
        )
        SELECT
            nearest_fairway,
            distance_fairway,
            typical_heading,
            heading_consistency,
            grid_typical_sog,
            grid_sog_spread,
            ping_count,
            vessel_count,
            traffic_confidence
        FROM fairway
        CROSS JOIN traffic
        """,
        {
            "lat": lat,
            "lon": lon,
        },
    )

    row = cur.fetchone()

    return {
        constants.POSTGRESQL.NEAREST_FAIRWAY_COL: row[constants.POSTGRESQL.NEAREST_FAIRWAY_COL] or "UNKNOWN",
        constants.POSTGRESQL.DIST_FAIRWAY_COL: float(row[constants.POSTGRESQL.DIST_FAIRWAY_COL]) if row[constants.POSTGRESQL.DIST_FAIRWAY_COL] is not None else 0.0,
        constants.POSTGRESQL.TYPICAL_HEADING: float(row[constants.POSTGRESQL.TYPICAL_HEADING]) if row[constants.POSTGRESQL.TYPICAL_HEADING] is not None else None,
        constants.POSTGRESQL.HEADING_CONSISTENCY_COL: float(row[constants.POSTGRESQL.HEADING_CONSISTENCY_COL]) if row[constants.POSTGRESQL.HEADING_CONSISTENCY_COL] is not None else 0.0,
        constants.POSTGRESQL.GRID_TYPICAL_SOG: float(row[constants.POSTGRESQL.GRID_TYPICAL_SOG]) if row[constants.POSTGRESQL.GRID_TYPICAL_SOG] is not None else None,
        constants.POSTGRESQL.GRID_SOG_SPREAD: float(row[constants.POSTGRESQL.GRID_SOG_SPREAD]) if row[constants.POSTGRESQL.GRID_SOG_SPREAD] is not None else None,
        constants.POSTGRESQL.PING_COUNT: row[constants.POSTGRESQL.PING_COUNT] if row[constants.POSTGRESQL.PING_COUNT] is not None else 0,
        constants.POSTGRESQL.VESSEL_COUNT: row[constants.POSTGRESQL.VESSEL_COUNT] if row[constants.POSTGRESQL.VESSEL_COUNT] is not None else 0,
        constants.POSTGRESQL.TRAFFIC_CONFIDENCE_COL: float(row[constants.POSTGRESQL.TRAFFIC_CONFIDENCE_COL]) if row[constants.POSTGRESQL.TRAFFIC_CONFIDENCE_COL] is not None else 0.0,
    }

# --------------------------------------------------------------------------
# 11. XGBoost - Residual Correction
# --------------------------------------------------------------------------

def _rows_to_model_input(
        rows: List[dict], columns: list, category_maps: dict,
        model=None, null_policy: Optional[str] = None
) -> pd.DataFrame:
    """
    Shared reindex + categorical-cast + NULL-POLICY step, run ONCE over a batch of feature dicts.

    The null policy MUST match how the model was trained (model_io.apply_null_policy is the same
    function the trainer uses).  Pass `model=` (the policy is then read off the model file) or
    `null_policy=` explicitly.  Models trained by the v6 trainer keep NaN for
    model_io.NO_ZERO_FILL_FEATURES; v5 and earlier were trained with every NaN zero-filled.
    With neither argument the v6 policy is assumed.
    """
    if null_policy is None:
        null_policy = get_model_contract(model)[2] if model is not None else NULL_POLICY_NATIVE
    
    X = pd.DataFrame(rows).reindex(columns=columns)
    for col in category_maps:
        if col in X.columns:
            categories = category_maps[col]
            X[col] = X[col].fillna("UNKNOWN").astype(str)
            X[col] = X[col].where(X[col].isin(categories), "UNKNOWN")
            if "UNKNOWN" not in categories:
                categories = list(categories) + ["UNKNOWN"]
            X[col] = pd.Categorical(X[col], categories=categories)

    apply_null_policy(X, [c for c in X.columns if c not in category_maps], null_policy)
    return X


def _empty_correction_diagnostics() -> Dict[str, Any]:
    return {
        "n_predictions":                    0,
        "n_no_traffic_skipped":             0,
        "n_deadbanded":                     0,     # deadband shrank the correction (v5 called this "n_clamped": it never clamped anything)
        "n_capped":                         0,     # magnitude cap bound
        "n_zeroed":                         0,     # nothing left after gating
        "max_raw_residual_km":              0.0,   # largest raw model correction seen -- watch this one
        "hard_turn_n":                      0,
        "hard_turn_n_valid":                0,
        "hard_turn_ekf_nan_n":              0,
        "hard_turn_n_deadbanded":           0,
        "hard_turn_n_capped":               0,
        "hard_turn_raw_residual_km_sum":    0.0,
        "hard_turn_gated_residual_km_sum":  0.0,
        "hard_turn_max_raw_residual_km":    0.0,
    }


def build_xgb_correction_context(
    df: pd.DataFrame,           # Raw AIS data (history)
    ekf_instance: VesselEKF,    # Your initialized EKF instance
    feature_names: list,
    minutes_ahead: list = [5, 10, 15],
    prediction_timestamp=None,
    extra_payload: Dict[str, Any] | None = None,
    ekf_predictions: Dict[int, Dict[str, Any]] = None,
    gating_params: Optional[Any] = None,           # GatingParams | dict from the model bundle | None -> GatingParams() defaults
    bucket_gating_params: Optional[dict] = None,   # REMOVED (accepted and ignored so old callers don't break)
    gating_mode: str = "production",               # see gating.GATING_MODES
    skip_when_no_traffic: Optional[bool] = None,   # None -> take it from the gating params
) -> Dict[str, Any]:
    """
    Feature-building half of `apply_xgboost_residual_correction`, split out so the caller can collect
    these across MANY origins and issue ONE batched `model.predict()` call.

    Does NOT call the model.  Returns {"diagnostics", "per_horizon", "gating", "gating_mode"} where
    per_horizon[minutes] = {"ekf_pred", "is_hard_turn", "skip", "feature_row"}.

    v6: the drift-risk skip-gate is gone (the v5 sweep found it worth ~0.002 km).  What remains is the
    no-traffic skip and, in finalize_xgb_correction, a deadband and a physical magnitude cap taken from
    `gating_params` -- normally `bundle.gating` from model_io.load_model_bundle().
    """
    # df's timestamp column may arrive as ISO strings (e.g. straight from
    # query_vessel_ping_history, which does row[...].isoformat()) rather
    # than real datetimes.
    df = df.copy()
    df[constants.AIS.TIMESTAMP_COL] = pd.to_datetime(df[constants.AIS.TIMESTAMP_COL])

    # no timestamp, just use the latest timestamp
    if prediction_timestamp is None:
        prediction_timestamp = df[constants.AIS.TIMESTAMP_COL].max()
    else:
        prediction_timestamp = pd.to_datetime(prediction_timestamp)

    # Compute EKF predictions once
    if ekf_predictions is None:
        # Compute ROT using the SAME raw method as residual_error.py
        rot_consistency = compute_rot_consistency(df)

        ekf_predictions = {}
        for minutes in minutes_ahead:
            ekf_predictions[minutes] = ekf_instance.predict_future(
                minutes, reference_timestamp=prediction_timestamp, rot_consistency=rot_consistency,
            )
    # else:
        # use the provided predictions

    target_ts = prediction_timestamp

    # Compute RAW features (matching feature_engineering.py)
    raw_features        = compute_raw_features_from_df(df=df, target_timestamp=target_ts)
    # Compute engineered features (matching training xgboost_residual_model.py)
    engineered_features = compute_engineered_features_form_payload(
        payload=extra_payload, sog=df[constants.AIS.SOG_COL].iloc[-1], cog=df[constants.AIS.COG_COL].iloc[-1]
    )

    if bucket_gating_params:
        logger.warning("bucket_gating_params is no longer used (per-bucket gating was removed) and is ignored.")
    gp = GatingParams.coerce(gating_params).with_mode(gating_mode)
    skip_no_traffic = gp.skip_when_no_traffic if skip_when_no_traffic is None else bool(skip_when_no_traffic)
    logger.debug(f"gating_mode={gating_mode} gp={gp} skip_when_no_traffic={skip_no_traffic}")

    diagnostics = {str(h): _empty_correction_diagnostics() for h in minutes_ahead}

    per_horizon: Dict[int, Dict[str, Any]] = {}
    for minutes in minutes_ahead:
        ekf_pred = ekf_predictions[minutes]
        diag = diagnostics[str(minutes)]
        diag["n_predictions"] += 1

        # Drift-risk gate, computed from the vessel's ACTUAL current turn
        # dynamics (raw_features, already computed above) rather than
        # uncertainty_km. See _drift_risk_score docstring for why.
        is_hard_turn = abs(raw_features[constants.POSTGRESQL.ROT_COL]) >= constants.HARD_MIN_RAD_PER_MIN

        if is_hard_turn:
            diag["hard_turn_n"] += 1

        # ekf_only mode: no correction at all (baseline for A/B runs)
        if gating_mode == "ekf_only":
            per_horizon[minutes] = {"ekf_pred": ekf_pred, "is_hard_turn": is_hard_turn, "skip": True, "feature_row": None}
            continue

        # No traffic context -> EKF only.  The model leans on traffic features and rows without traffic
        # data are ~0.4% of training data, so its behaviour there is essentially untrained
        # (held-out: -929% on v3, -139% on v5).
        if skip_no_traffic and not engineered_features[constants.POSTGRESQL.HAS_TRAFFIC_COL]:
            diag["n_no_traffic_skipped"] += 1
            per_horizon[minutes] = {"ekf_pred": ekf_pred, "is_hard_turn": is_hard_turn, "skip": True, "feature_row": None}
            continue

        # Build feature vector
        features = {}

        features[constants.GROUND_TRUTH.MINUTES_AHEAD]  = minutes
        features[constants.GROUND_TRUTH.UNCERTAINTY]    = ekf_pred.get(constants.EKF.UNCERTAINTY_KM, 0.0)

        dt = pd.to_datetime(prediction_timestamp)
        # Extract the hour and minute from timestamp
        features['hour']    = dt.hour
        features['minute']  = dt.minute

        features[constants.GROUND_TRUTH.OMEGA_EFF]                  = ekf_pred.get(constants.GROUND_TRUTH.OMEGA_EFF, 0.0)
        features[constants.GROUND_TRUTH.PRED_COG]                   = ekf_pred[constants.EKF.COG]
        features[constants.GROUND_TRUTH.EXPECTED_HEADING_CHANGE]    = ekf_pred.get(constants.GROUND_TRUTH.EXPECTED_HEADING_CHANGE, 0.0)

        features[constants.POSTGRESQL.VEL_X_COL]                = raw_features[constants.POSTGRESQL.VEL_X_COL]
        features[constants.POSTGRESQL.VEL_Y_COL]                = raw_features[constants.POSTGRESQL.VEL_Y_COL]
        features[constants.POSTGRESQL.ROT_COL]                  = raw_features[constants.POSTGRESQL.ROT_COL]
        features[constants.POSTGRESQL.ANG_ACCEL_COL]            = raw_features[constants.POSTGRESQL.ANG_ACCEL_COL]
        features[constants.POSTGRESQL.ACCEL_COL]                = raw_features[constants.POSTGRESQL.ACCEL_COL]
        features[constants.POSTGRESQL.ROT_CONSISTENCY]          = raw_features[constants.POSTGRESQL.ROT_CONSISTENCY]
        features[constants.POSTGRESQL.ROT_SLOPE]                = raw_features[constants.POSTGRESQL.ROT_SLOPE]
        features[constants.POSTGRESQL.TURN_DURATION_PINGS_COL]  = raw_features[constants.POSTGRESQL.TURN_DURATION_PINGS_COL]

        features[constants.POSTGRESQL.HEADING_DEV_TRAFFIC_COL]      = engineered_features[constants.POSTGRESQL.HEADING_DEV_TRAFFIC_COL]
        features[constants.POSTGRESQL.SOG_ANOMALY_COL]              = engineered_features[constants.POSTGRESQL.SOG_ANOMALY_COL]
        features[constants.POSTGRESQL.LOG_TRAFFIC_COL]              = engineered_features[constants.POSTGRESQL.LOG_TRAFFIC_COL]
        features[constants.POSTGRESQL.HAS_TRAFFIC_COL]              = engineered_features[constants.POSTGRESQL.HAS_TRAFFIC_COL]
        features[constants.GROUND_TRUTH.TRAFFIC_CORRECTION_SIGNAL]  = engineered_features[constants.GROUND_TRUTH.TRAFFIC_CORRECTION_SIGNAL]

        if extra_payload is not None:
            features[constants.POSTGRESQL.NEAREST_FAIRWAY_COL]      = extra_payload.get(constants.POSTGRESQL.NEAREST_FAIRWAY_COL, "UNKNOWN")
            features[constants.POSTGRESQL.DIST_FAIRWAY_COL]         = extra_payload.get(constants.POSTGRESQL.DIST_FAIRWAY_COL, 0.0)
            features[constants.POSTGRESQL.HEADING_CONSISTENCY_COL]  = extra_payload[constants.POSTGRESQL.HEADING_CONSISTENCY_COL]
            features[constants.POSTGRESQL.TRAFFIC_CONFIDENCE_COL]   = extra_payload[constants.POSTGRESQL.TRAFFIC_CONFIDENCE_COL]
        else:
            raise ValueError("extra_payload doesn't exist...")

        missing = [c for c in feature_names if c not in features]
        if missing:
            raise RuntimeError("XGBoost inference feature mismatch:\n" + "\n".join(f"  - {c}" for c in missing))

        per_horizon[minutes] = {"ekf_pred": ekf_pred, "is_hard_turn": is_hard_turn, "skip": False, "feature_row": features}

    return {"diagnostics": diagnostics, "per_horizon": per_horizon, "gating": gp, "gating_mode": gating_mode}


def finalize_xgb_correction(
    context: Dict[str, Any],
    model,
    feature_names: list,
    category_maps: dict,
    residual_by_minutes: Optional[Dict[int, np.ndarray]] = None,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
    """
    Finalization half of `apply_xgboost_residual_correction` (one origin).

    `residual_by_minutes` = raw model output rows the caller already computed in ONE batched
    `model.predict()`.  Whatever coordinate frame the model was trained in (lat/lon for <= v5,
    along/cross-track for v6) is read off the model itself, so it cannot be mismatched:

        raw output -> (along_m, cross_m) -> deadband -> magnitude cap -> (d_lat, d_lon) -> EKF + d

    Returns (corrected_predictions, diagnostics).
    """
    diagnostics = context["diagnostics"]
    per_horizon = context["per_horizon"]
    gp: GatingParams = context.get("gating") or GatingParams()
    frame, scale_m, _ = get_model_contract(model)

    corrected_predictions: Dict[int, Dict[str, Any]] = {}

    for minutes, ctx in per_horizon.items():
        ekf_pred = ctx["ekf_pred"]
        diag     = diagnostics[str(minutes)]

        if ctx["skip"]:
            corrected_predictions[minutes] = ekf_pred
            continue

        is_hard_turn = ctx["is_hard_turn"]
        features     = ctx["feature_row"]

        # Regressor prediction: batched value if supplied, else compute it now
        if residual_by_minutes is not None and minutes in residual_by_minutes:
            residual_pred = residual_by_minutes[minutes]
        else:
            X = _rows_to_model_input([features], feature_names, category_maps, model=model)
            residual_pred = model.predict(X)[0]

        # res_lat     = float(residual_pred[0])
        # res_lon     = float(residual_pred[1])
        heading_rad = float(ekf_pred[constants.EKF.COG])
        lat_deg     = float(ekf_pred[constants.EKF.LAT])

        a_m, c_m = to_frame_metres(np.asarray(residual_pred, dtype=np.float64).reshape(1, -1), frame,
                                   lat_deg=lat_deg, heading_rad=heading_rad, scale_m=scale_m)
        a_m, c_m = float(a_m[0]), float(c_m[0])
        raw_km   = float(np.hypot(a_m, c_m)) / 1000.0

        speed_ms = float(speed_ms_from_velocity(features[constants.POSTGRESQL.VEL_X_COL], features[constants.POSTGRESQL.VEL_Y_COL]))
        a_g, c_g, flags = gate_along_cross_m(a_m, c_m, gp, speed_ms, minutes, return_flags=True)
        a_g, c_g = float(a_g), float(c_g)
        gated_km = float(np.hypot(a_g, c_g)) / 1000.0
        res_lat, res_lon = along_cross_m_to_latlon(a_g, c_g, lat_deg, heading_rad)
        res_lat, res_lon = float(res_lat), float(res_lon)

        deadbanded, capped, zeroed = bool(flags["deadbanded"]), bool(flags["capped"]), bool(flags["zeroed"])
        diag["n_deadbanded"] += deadbanded
        diag["n_capped"]     += capped
        diag["n_zeroed"]     += zeroed
        if not np.isnan(raw_km):
            diag["max_raw_residual_km"] = max(diag["max_raw_residual_km"], raw_km)

        if is_hard_turn:
            if np.isnan(raw_km) or np.isnan(gated_km):
                diag["hard_turn_ekf_nan_n"] += 1
            else:
                diag["hard_turn_raw_residual_km_sum"]   += raw_km
                diag["hard_turn_gated_residual_km_sum"] += gated_km
                diag["hard_turn_n_valid"]               += 1
                diag["hard_turn_max_raw_residual_km"]    = max(diag["hard_turn_max_raw_residual_km"], raw_km)
                diag["hard_turn_n_deadbanded"]          += deadbanded
                diag["hard_turn_n_capped"]              += capped

        corrected_pred                                      = ekf_pred.copy()
        corrected_pred[constants.EKF.LAT]                   = float(ekf_pred[constants.EKF.LAT]) + res_lat
        corrected_pred[constants.EKF.LON]                   = float(ekf_pred[constants.EKF.LON]) + res_lon
        corrected_pred[constants.GROUND_TRUTH.RESIDUAL_LAT] = res_lat
        corrected_pred[constants.GROUND_TRUTH.RESIDUAL_LON] = res_lon

        corrected_predictions[minutes] = corrected_pred

    return corrected_predictions, diagnostics


def apply_xgboost_residual_correction(
    df: pd.DataFrame,
    ekf_instance: VesselEKF,
    model,
    feature_names: list,
    category_maps: dict,
    minutes_ahead: list = [5, 10, 15],
    prediction_timestamp=None,
    extra_payload: Dict[str, Any] | None = None,
    ekf_predictions: Dict[int, Dict[str, Any]] = None,
    gating_kwargs: Optional[dict] = None,   # gating_params / bucket_gating_params / gating_mode / skip_when_no_traffic
) -> Dict[int, Dict[str, Any]]:
    """
    Backward-compatible single-origin entry point: builds the context for
    ONE origin and immediately finalizes it (one model.predict() call per
    non-skipped horizon, one predict_proba() call per hard-turn horizon --
    the original, unbatched behaviour).

    For processing many origins, prefer calling `build_xgb_correction_context`
    per origin (cheap, no model calls) and `finalize_xgb_correction` with a
    pre-computed `residual_by_minutes` / `p_sign_by_minutes` from ONE batched
    call across all of them -- see `generate_ekf_prediction_report`.
    """
    context = build_xgb_correction_context(
        df=df,
        ekf_instance=ekf_instance,
        feature_names=feature_names,
        minutes_ahead=minutes_ahead,
        prediction_timestamp=prediction_timestamp,
        extra_payload=extra_payload,
        ekf_predictions=ekf_predictions,
        **(gating_kwargs or {}),
    )
    return finalize_xgb_correction(
        context=context,
        model=model,
        feature_names=feature_names,
        category_maps=category_maps,
    )
