"""Run with system Python: stepping must be acknowledged once and clock-verified."""
import threading
from unittest.mock import MagicMock

import pytest

pytest.importorskip("gz.transport13")
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.world_stats_pb2 import WorldStatistics
from aerointercept.gazebo.simulator_truth import SimulatorTruth


def truth():
    result = object.__new__(SimulatorTruth)
    result.condition = threading.Condition()
    result.world = "test"
    result.simulation_time_ns = 1_000_000_000
    result.poses = {name: {"timestamp_ns": result.simulation_time_ns} for name in ("a", "b")}
    result.node = MagicMock()
    result._stats_sequence = 0
    result._stats = None
    result._physics_step_ns = None
    return result


def test_paused_zero_dt_does_not_replace_observed_physics_step():
    state = truth()
    running = WorldStatistics(paused=False)
    running.step_size.nsec = 4_000_000
    state.on_stats(running)

    def pause(*args):
        state.on_stats(WorldStatistics(paused=True))
        return True, Boolean(data=True)

    state.node.request.side_effect = pause
    assert state.pause_for_stepping() == 1_000_000_000
    assert state._physics_step_ns == 4_000_000


def test_advance_requires_observed_exact_clock_and_both_poses():
    state = truth()

    def step(service, message, *args):
        assert message.pause and message.multi_step == 25
        state.simulation_time_ns += 100_000_000
        for pose in state.poses.values():
            pose["timestamp_ns"] = state.simulation_time_ns
        return True, Boolean(data=True)

    state.node.request.side_effect = step
    assert state.advance(25) == 1_100_000_000
    state.node.request.assert_called_once()


@pytest.mark.parametrize("acknowledged", [False, True])
def test_failed_step_is_never_retried(acknowledged):
    state = truth()
    state.node.request.return_value = acknowledged, Boolean(data=False)
    with pytest.raises(RuntimeError, match="non-idempotent"):
        state.advance(25)
    state.node.request.assert_called_once()


def test_unrequested_simulation_progress_is_fatal():
    state = truth()

    def overshoot(*args):
        state.simulation_time_ns += 104_000_000
        for pose in state.poses.values():
            pose["timestamp_ns"] = state.simulation_time_ns
        return True, Boolean(data=True)

    state.node.request.side_effect = overshoot
    with pytest.raises(RuntimeError, match="beyond"):
        state.advance(25)
