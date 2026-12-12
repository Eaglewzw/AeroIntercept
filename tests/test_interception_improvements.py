"""Unit tests for BC augmentation, near-target weighting config, and adaptive expert lead."""

from pathlib import Path
import json

import numpy as np
import pytest
import torch

from aerointercept.config import DotDict
from aerointercept.end_to_end.actions import decode_action
from aerointercept.end_to_end.data import EpisodeSequenceDataset, apply_horizontal_flip
from aerointercept.gazebo.checkpoint import validate_task_checkpoint
from aerointercept.gazebo.config import load_gazebo_config
from aerointercept.gazebo.expert import GazeboExpertController


def _write_synthetic_episode(directory: Path, name: str = "episode_000000.npz", length: int = 4) -> Path:
    episodes_dir = directory / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)
    frames = np.arange(length * 3 * 8 * 10, dtype=np.uint8).reshape(length, 3, 8, 10)
    actions = np.array(
        [[0.8, 0.25, -0.1, 0.4] for _ in range(length)], dtype=np.float32,
    )
    future_position = np.array(
        [[0.3, -0.2, 0.05] for _ in range(length)], dtype=np.float32,
    )
    self_state = np.array(
        [[4.0, 1.5, -0.3, 0.2, -0.15, 0.35] for _ in range(length)], dtype=np.float32,
    )
    camera_target_xy = np.array(
        [[0.35, -0.12] for _ in range(length)], dtype=np.float32,
    )
    timestamps = np.arange(length, dtype=np.int64) * 100_000_000 + 1_000_000_000
    path = episodes_dir / name
    np.savez_compressed(
        path,
        frames=frames,
        actions=actions,
        future_position=future_position,
        collision_risk=np.array([0.0, 0.0, 1.0, 1.0][:length], dtype=np.float32),
        confidence=np.ones(length, dtype=np.float32),
        self_state=self_state,
        self_state_timestamp_ns=timestamps,
        image_timestamp_ns=timestamps,
        camera_target_xy=camera_target_xy,
        center_distance_m=np.linspace(5.0, 0.8, length, dtype=np.float32),
        supervision_valid=np.ones(length, dtype=np.uint8),
    )
    return path


def test_apply_horizontal_flip_is_physically_consistent_and_involutive():
    sample = {
        "frames": np.arange(2 * 2 * 3 * 4 * 6, dtype=np.uint8).reshape(2, 2, 3, 4, 6),
        "actions": np.array([[0.9, 0.3, -0.1, 0.5], [0.8, -0.4, 0.2, -0.2]], dtype=np.float32),
        "future_position": np.array([[0.4, 0.2, -0.05], [0.2, -0.1, 0.03]], dtype=np.float32),
        "self_state": np.array(
            [[5.0, 1.2, -0.4, 0.3, -0.2, 0.6], [4.0, -0.5, 0.1, -0.1, 0.25, -0.3]],
            dtype=np.float32,
        ),
        "camera_target_xy": np.array([[0.4, -0.2], [-0.3, 0.1]], dtype=np.float32),
        "collision_risk": np.array([0.0, 1.0], dtype=np.float32),
        "confidence": np.array([1.0, 1.0], dtype=np.float32),
        "center_distance_m": np.array([3.5, 1.2], dtype=np.float32),
        "mask": np.array([1.0, 1.0], dtype=np.float32),
    }
    flipped = apply_horizontal_flip(sample)

    # Image width axis mirrored; contiguous for PyTorch DataLoader collation.
    assert flipped["frames"].flags["C_CONTIGUOUS"]
    assert np.array_equal(flipped["frames"], sample["frames"][..., ::-1])
    # Actions: [forward, right, down, yaw_rate] -> negate right & yaw_rate.
    assert np.allclose(flipped["actions"], [[0.9, -0.3, -0.1, -0.5], [0.8, 0.4, 0.2, 0.2]])
    # Future relative position in FRD -> negate right.
    assert np.allclose(flipped["future_position"], [[0.4, -0.2, -0.05], [0.2, 0.1, 0.03]])
    # Self state [vx, vy, vz, roll_rate, pitch_rate, yaw_rate] -> negate vy, roll_rate, yaw_rate.
    assert np.allclose(
        flipped["self_state"],
        [[5.0, -1.2, -0.4, -0.3, -0.2, -0.6], [4.0, 0.5, 0.1, 0.1, 0.25, 0.3]],
    )
    # Camera target projection [x, y] -> negate x only.
    assert np.allclose(flipped["camera_target_xy"], [[-0.4, -0.2], [0.3, 0.1]])
    # Scalar invariants unchanged.
    for key in ("collision_risk", "confidence", "center_distance_m", "mask"):
        assert np.array_equal(flipped[key], sample[key])

    # Applying twice restores the exact original sample.
    restored = apply_horizontal_flip(flipped)
    for key in sample:
        assert np.array_equal(restored[key], sample[key])


def test_dataset_horizontal_flip_never_mutates_cached_arrays(tmp_path):
    episode_path = _write_synthetic_episode(tmp_path)
    dataset = EpisodeSequenceDataset(
        [episode_path], sequence_length=4, history_frames=2,
        self_state_dim=6, camera_supervision=True,
        horizontal_flip_prob=1.0, flip_seed=0,
    )
    first = dataset[0]
    second = dataset[0]
    assert np.array_equal(first["actions"], second["actions"])
    assert np.allclose(first["actions"][:, 1], -0.25)
    assert np.allclose(first["actions"][:, 3], -0.4)
    assert np.allclose(first["self_state"][:, [1, 3, 5]], [-1.5, -0.2, -0.35])
    assert np.allclose(first["camera_target_xy"][:, 0], -0.35)
    # Cached raw arrays must remain unflipped.
    cached = dataset._load(episode_path)
    assert np.allclose(cached["actions"][:, 1], 0.25)


@pytest.mark.parametrize("prob", [-0.1, 1.1, float("nan"), float("inf")])
def test_dataset_rejects_invalid_horizontal_flip_prob(tmp_path, prob):
    episode_path = _write_synthetic_episode(tmp_path)
    with pytest.raises(ValueError, match="horizontal_flip_prob"):
        EpisodeSequenceDataset([episode_path], sequence_length=4, horizontal_flip_prob=prob)


def test_adaptive_expert_leads_more_at_far_range_and_shrinks_at_close_range():
    cfg = load_gazebo_config("configs/gazebo_feedback.yaml")
    adaptive = GazeboExpertController(cfg.gazebo.expert, cfg.gazebo.action, cfg.gazebo.camera)
    fixed_cfg = DotDict({**cfg.gazebo.expert, "adaptive_lead": False, "lead_seconds": 0.3})
    fixed = GazeboExpertController(fixed_cfg, cfg.gazebo.action, cfg.gazebo.camera)

    # Far-field (10 m): target moving laterally at 2 m/s.
    # Adaptive t_go ~ 10 / sqrt(64 - 4) ~ 1.29 s, clamped to lead_seconds=1.0 s > 0.3 s.
    far_state = {
        "interceptor_position": [0.0, 0.0, -6.0],
        "interceptor_velocity": [0.0, 0.0, 0.0],
        "target_position": [10.0, 0.0, -6.0],
        "target_velocity": [0.0, 2.0, 0.0],
        "interceptor_yaw": 0.0,
    }
    for _ in range(10):
        far_adaptive = adaptive.action(far_state)
        far_fixed = fixed.action(far_state)
    cmd_far_adaptive = decode_action(
        far_adaptive, 0.0,
        velocity_max=cfg.gazebo.action.velocity_max,
        yaw_rate_max=cfg.gazebo.action.yaw_rate_max,
    )
    cmd_far_fixed = decode_action(
        far_fixed, 0.0,
        velocity_max=cfg.gazebo.action.velocity_max,
        yaw_rate_max=cfg.gazebo.action.yaw_rate_max,
    )
    assert cmd_far_adaptive.east > cmd_far_fixed.east * 2.0
    assert np.linalg.norm(cmd_far_adaptive.ned_velocity) == pytest.approx(
        float(cfg.gazebo.action.velocity_max), rel=1e-3,
    )

    # Close-range (0.4 m): target moving laterally at 2 m/s.
    # Fixed 0.3 s aims 0.6 m east (more sideways than forward!).
    # Adaptive t_go ~ 0.05 s aims only ~0.1 m east, keeping chase aligned with target.
    adaptive.reset()
    fixed.reset()
    close_state = {
        "interceptor_position": [0.0, 0.0, -6.0],
        "interceptor_velocity": [0.0, 0.0, 0.0],
        "target_position": [0.4, 0.0, -6.0],
        "target_velocity": [0.0, 2.0, 0.0],
        "interceptor_yaw": 0.0,
    }
    for _ in range(10):
        close_adaptive = adaptive.action(close_state)
        close_fixed = fixed.action(close_state)
    cmd_close_adaptive = decode_action(
        close_adaptive, 0.0,
        velocity_max=cfg.gazebo.action.velocity_max,
        yaw_rate_max=cfg.gazebo.action.yaw_rate_max,
    )
    cmd_close_fixed = decode_action(
        close_fixed, 0.0,
        velocity_max=cfg.gazebo.action.velocity_max,
        yaw_rate_max=cfg.gazebo.action.yaw_rate_max,
    )
    assert cmd_close_adaptive.east < cmd_close_fixed.east * 0.4
    assert cmd_close_adaptive.north > cmd_close_fixed.north


def test_adaptive_lead_time_accounts_for_closing_vs_receding_target():
    cfg = load_gazebo_config("configs/gazebo_feedback.yaml")
    expert = GazeboExpertController(cfg.gazebo.expert, cfg.gazebo.action, cfg.gazebo.camera)
    relative = np.array([4.0, 0.0, 0.0])
    t_receding = expert._compute_lead_time(relative, np.array([2.0, 0.0, 0.0]))
    t_stationary = expert._compute_lead_time(relative, np.array([0.0, 0.0, 0.0]))
    t_approaching = expert._compute_lead_time(relative, np.array([-2.0, 0.0, 0.0]))
    assert t_receding > t_stationary > t_approaching > 0.0
    # Stationary exact check: d / v_max = 4 / 8 = 0.5 s.
    assert t_stationary == pytest.approx(0.5, rel=1e-6)
    # Receding exact check: 4 / (8 - 2) = 2/3 s.
    assert t_receding == pytest.approx(4.0 / 6.0, rel=1e-6)
    # Approaching exact check: 4 / (8 + 2) = 0.4 s.
    assert t_approaching == pytest.approx(0.4, rel=1e-6)


def test_feedback_config_training_improvements_and_checkpoint_compatibility():
    cfg = load_gazebo_config("configs/gazebo_feedback.yaml")
    assert cfg.gazebo.expert.adaptive_lead is True
    assert cfg.gazebo.expert.lead_seconds == pytest.approx(1.0)
    assert cfg.end_to_end.bc.keep_all_batch_norm_eval is True
    assert cfg.end_to_end.bc.horizontal_flip_prob == pytest.approx(0.5)
    assert cfg.end_to_end.auxiliary.near_action_weight == pytest.approx(4.0)
    assert cfg.end_to_end.auxiliary.near_action_radius_m == pytest.approx(2.5)
    assert list(cfg.end_to_end.auxiliary.action_axis_weights) == [1.0, 4.0, 12.0, 4.0]

    # Shipped checkpoint task contract must remain valid with the updated config.
    recorded = json.loads(Path("assets/models/best.pt.config.json").read_text(encoding="utf-8"))
    validate_task_checkpoint(recorded, cfg)
