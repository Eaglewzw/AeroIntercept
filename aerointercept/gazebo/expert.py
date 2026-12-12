"""Privileged analytical expert used only to label Gazebo camera frames."""

from __future__ import annotations

import numpy as np

from aerointercept.end_to_end.actions import encode_velocity_command
from aerointercept.gazebo.task_logic import camera_target_yaw_geometry


class GazeboExpertController:
    """Privileged analytical expert used only to label Gazebo camera frames.

    Single-phase full-speed pursuit: every command aims at the velocity- and
    acceleration-led prediction of the target position and saturates the
    velocity protocol at ``velocity_max``, so the labels teach charging
    through the target at the airframe's physical top speed.  The retired
    cooperative-formation docking law (fixed offset, relative-velocity
    damping, ``maximum_relative_speed`` cap) had the interceptor slow down to
    match the leader and is gone entirely.

    The controller consumes simulator truth and therefore must never be used
    as an Actor input or deployment fallback.  Its output follows the exact
    same normalized body-velocity/yaw-rate action protocol as the learned
    Actor.
    """

    def __init__(self, expert_cfg, action_cfg, camera_cfg):
        self.cfg = expert_cfg
        self.action_cfg = action_cfg
        self.camera_cfg = camera_cfg
        if not 0.0 < float(self.cfg.get("lead_seconds", 0.0)):
            raise ValueError("expert configuration requires a positive lead_seconds")
        accel_lead_max = float(self.cfg.get("accel_lead_max_seconds", 0.4))
        if not np.isfinite(accel_lead_max) or accel_lead_max < 0.0:
            raise ValueError("expert accel_lead_max_seconds must be finite and nonnegative")
        self._previous_action = np.zeros(4, dtype=np.float32)
        self._previous_target_velocity = None
        self._previous_timestamp = None
        self._target_acceleration = np.zeros(3)

    def _compute_lead_time(
        self,
        relative_position: np.ndarray,
        target_velocity: np.ndarray,
    ) -> float:
        """Compute lead time for the intercept aim point.

        When ``adaptive_lead`` is enabled, solve the collision-triangle time-to-go
        ``||r + v_t * t|| = v_max * t`` clamped by ``lead_seconds`` so far-field
        pursuit leads maneuvering targets while close-range (< 1 m) pursuit
        converges smoothly to zero lead without overshooting.
        """
        max_lead = float(self.cfg.lead_seconds)
        if not bool(self.cfg.get("adaptive_lead", False)):
            return max_lead
        distance = float(np.linalg.norm(relative_position))
        if distance <= 1e-6:
            return 0.0
        speed_max = float(self.action_cfg.velocity_max)
        target_speed_sq = float(np.dot(target_velocity, target_velocity))
        denom = speed_max * speed_max - target_speed_sq
        if denom > 1e-6:
            radial_proj = float(np.dot(relative_position, target_velocity))
            discriminant = radial_proj * radial_proj + denom * distance * distance
            t_go = (radial_proj + float(np.sqrt(max(0.0, discriminant)))) / denom
        else:
            t_go = distance / max(speed_max, 1e-6)
        return float(np.clip(t_go, 0.0, max_lead))

    def reset(self) -> None:
        self._previous_action.fill(0.0)
        self._previous_target_velocity = None
        self._previous_timestamp = None
        self._target_acceleration.fill(0.0)

    def action(self, state: dict) -> np.ndarray:
        interceptor_position = np.asarray(
            state["interceptor_position"], dtype=np.float64,
        )
        target_position = np.asarray(
            state["target_position"], dtype=np.float64,
        )
        target_velocity = np.asarray(state["target_velocity"], dtype=np.float64)
        yaw = float(state["interceptor_yaw"])
        values = np.concatenate((
            interceptor_position, target_position, target_velocity,
            np.array([yaw]),
        ))
        if not np.isfinite(values).all():
            raise ValueError("Gazebo expert state contains NaN or Inf")

        if self.cfg.get("controller") != "full_speed_pursuit_v1":
            raise ValueError("the Gazebo expert requires the full-speed pursuit configuration")

        # EMA estimate of the target acceleration, folded into the lead-point
        # prediction so the chase aims where a maneuvering target will be.
        timestamp = state.get("timestamp_seconds")
        if timestamp is not None and self._previous_timestamp is not None:
            dt = float(timestamp) - self._previous_timestamp
            if .01 <= dt <= 1.:
                acceleration = np.clip(
                    (target_velocity - self._previous_target_velocity) / dt, -2., 2.)
                self._target_acceleration = (
                    .7 * self._target_acceleration + .3 * acceleration)
        self._previous_target_velocity = target_velocity.copy()
        self._previous_timestamp = None if timestamp is None else float(timestamp)

        # Full-speed pursuit of the lead point: no docking offset and no
        # relative-speed cap — only the airframe's velocity_max applies.
        relative = target_position - interceptor_position
        lead_seconds = self._compute_lead_time(relative, target_velocity)
        accel_horizon = (
            min(lead_seconds, float(self.cfg.get("accel_lead_max_seconds", 0.4)))
            if bool(self.cfg.get("adaptive_lead", False))
            else lead_seconds
        )
        lead_point = (
            target_position
            + target_velocity * lead_seconds
            + 0.5 * self._target_acceleration * accel_horizon ** 2
        )
        chase = lead_point - interceptor_position
        chase_norm = float(np.linalg.norm(chase))
        if chase_norm > 1e-6:
            velocity_ned = (
                float(self.action_cfg.velocity_max) * chase / chase_norm
            )
        else:
            velocity_ned = np.zeros(3)

        _, _, yaw_error = camera_target_yaw_geometry(
            interceptor_position, target_position, yaw,
            float(self.camera_cfg.mount_yaw_offset_rad),
        )
        yaw_rate = float(np.clip(
            float(self.cfg.yaw_gain) * yaw_error,
            -float(self.action_cfg.yaw_rate_max),
            float(self.action_cfg.yaw_rate_max),
        ))
        action = encode_velocity_command(
            velocity_ned, yaw_rate, yaw,
            velocity_max=float(self.action_cfg.velocity_max),
            yaw_rate_max=float(self.action_cfg.yaw_rate_max),
        )
        smoothing = float(self.cfg.action_smoothing)
        if not 0.0 <= smoothing < 1.0:
            raise ValueError("expert action_smoothing must be in [0,1)")
        action = smoothing * self._previous_action + (1.0 - smoothing) * action
        action = np.clip(action, -1.0, 1.0).astype(np.float32)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise RuntimeError("Gazebo expert produced an invalid action")
        self._previous_action = action.copy()
        return action


def expert_name() -> str:
    return "gazebo_full_speed_pursuit_v1"
