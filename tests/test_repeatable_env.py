import numpy as np
import pytest

from aerointercept.gazebo.config import load_gazebo_config
from aerointercept.gazebo.environment import GazeboInterceptEnv
from aerointercept.gazebo.protocol import BridgeProtocolError
from test_gazebo_env import FakeBridgeClient


class SteppedBridge(FakeBridgeClient):
    invalid_sequence = None

    def connect(self, wait):
        return {**super().connect(wait), "scenario_control": "bounded_cooperative_v1"}

    def reset(self, position_ned, yaw=0., *, look_at_target=True, scenario=None):
        super().reset(position_ned, yaw, look_at_target=look_at_target)
        self.target = scenario["start_ned"]
        self.yaw = np.arctan2(self.target[1], self.target[0])

    def snapshot(self, after_sequence=-1, timeout=None):
        result = super().snapshot(after_sequence, timeout)
        result["target_position"] = self.target
        result["target_velocity"] = [0., 0., 0.]
        if self.sequence == self.invalid_sequence:
            result["interceptor_velocity"] = [1., 0., 0.]
        return result

    def end_stepping(self):
        self.resumed = True

    def begin_stepping(self):
        self.sequence_at_pause = self.sequence
        first, second = self.snapshot(), self.snapshot()
        self.time_ns = ((second["image_timestamp_ns"] + 99_999_999) // 100_000_000) * 100_000_000
        second["image_timestamp_ns"] = self.time_ns
        first["image_timestamp_ns"] = self.time_ns - 32_000_000
        return first, second

    def advance(self, action):
        self.executed_action = action.copy()
        self.time_ns += 100_000_000
        snapshot = self.snapshot()
        snapshot["image_timestamp_ns"] = self.time_ns
        return {"command": {"mode": "velocity"}, "snapshot": snapshot}


@pytest.mark.parametrize("invalid_sequence,expected_pause", [(None, 21), (6, 27)])
def test_repeatable_reset_requires_continuous_settling_and_uses_adjacent_frames(invalid_sequence, expected_pause):
    cfg = load_gazebo_config()
    cfg["gazebo"]["evaluation"] = {"repeatable": True}
    environment = GazeboInterceptEnv(cfg, "/fake", client_factory=SteppedBridge)
    environment.client.invalid_sequence = invalid_sequence
    frames, _, reset = environment.reset()
    assert environment.client.resumed
    assert environment.client.sequence_at_pause == expected_pause
    assert frames[:, 0, 0, 0].tolist() == [expected_pause + 1, expected_pause + 2]
    assert reset["image_timestamp_ns"] - reset["previous_image_timestamp_ns"] == 32_000_000
    assert reset["stable_duration_seconds"] == 1.
    start = reset["image_timestamp_ns"]
    action = np.zeros(4, dtype=np.float32)
    environment.step(action)
    assert environment._last_snapshot["image_timestamp_ns"] - start == 100_000_000
    np.testing.assert_array_equal(environment.client.executed_action, action)


def test_new_paused_measurement_must_still_satisfy_reset_limits():
    class DriftingAtPause(SteppedBridge):
        def begin_stepping(self):
            first, second = super().begin_stepping()
            second["interceptor_velocity"] = [1., 0., 0.]
            return first, second

    cfg = load_gazebo_config()
    cfg["gazebo"]["evaluation"] = {"repeatable": True}
    environment = GazeboInterceptEnv(cfg, "/fake", client_factory=DriftingAtPause)
    with pytest.raises(BridgeProtocolError, match="paused reset observations"):
        environment.reset()
