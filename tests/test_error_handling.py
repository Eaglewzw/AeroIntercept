"""External input failures must remain observable at their owning boundary."""
import json
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from aerointercept.config import load_config
from aerointercept.end_to_end.data import EpisodeSequenceDataset, load_manifest
from aerointercept.end_to_end.renderer import FullFrameRenderer
from aerointercept.end_to_end.runtime import EndToEndRuntime
from aerointercept.gazebo import checkpoint, process
from aerointercept.gazebo.config import load_gazebo_config
from aerointercept.gazebo.scripts.train_e2e_ppo import _restore_rng


@pytest.mark.parametrize("loader", [load_config, load_gazebo_config])
@pytest.mark.parametrize("content", ["", "null", "[]", "- [camera, {}]", "42"])
def test_config_rejects_non_mapping_yaml(tmp_path, loader, content):
    path = tmp_path / "invalid.yaml"
    path.write_text(content)
    with pytest.raises(ValueError, match="invalid.yaml.*YAML mapping"):
        loader(path)


def test_empty_config_path_is_not_a_request_for_defaults():
    with pytest.raises(FileNotFoundError):
        load_config("")


@pytest.mark.parametrize("distance", [0., -1., float("nan"), float("inf")])
def test_invalid_launch_distance_is_not_replaced_by_default(monkeypatch, distance):
    launch = MagicMock()
    monkeypatch.setattr(process.subprocess, "Popen", launch)
    args = SimpleNamespace(launch=True, headless=True, mode="circle", seed=0,
                           initial_distance=distance)
    with pytest.raises(ValueError, match="initial_distance"):
        process.maybe_launch(args, "test.sock")
    launch.assert_not_called()


def test_missing_launch_distance_still_uses_business_default(monkeypatch):
    launch = MagicMock()
    monkeypatch.setattr(process, "GazeboStack", launch)
    args = SimpleNamespace(launch=True, headless=True, mode="circle", seed=0)
    process.maybe_launch(args, "test.sock")
    assert launch.call_args.kwargs["initial_distance"] == 10.
    args.initial_distance = None
    process.maybe_launch(args, "test.sock")
    assert launch.call_args.kwargs["initial_distance"] == 10.


@pytest.mark.parametrize("version", [1.9, "1", True, None, 2])
def test_manifest_schema_is_not_silently_coerced(tmp_path, version):
    (tmp_path / "manifest.json").write_text(json.dumps({"schema_version": version}))
    with pytest.raises(ValueError, match="unsupported dataset schema"):
        load_manifest(tmp_path)


def test_manifest_missing_file_and_missing_schema_are_distinct(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path)
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(KeyError, match="schema_version"):
        load_manifest(tmp_path)


@pytest.mark.parametrize("cache_size", [0, -1])
def test_dataset_rejects_invalid_cache_size(cache_size):
    with pytest.raises(ValueError, match="cache_size"):
        EpisodeSequenceDataset([], sequence_length=2, cache_size=cache_size)


def test_scalar_image_shard_reports_shape_contract(tmp_path):
    path = tmp_path / "episode.npz"
    np.savez(path, frames=np.array(0, dtype=np.uint8), actions=np.zeros((1, 4)),
             future_position=np.zeros((1, 3)), collision_risk=np.zeros(1), confidence=np.ones(1))
    with pytest.raises(ValueError, match=r"frames must have shape \[T,3,H,W\]"):
        EpisodeSequenceDataset([path], sequence_length=1)


def test_corrupt_sprite_is_distinct_from_optional_missing_sprite(tmp_path):
    cfg = load_config()
    path = tmp_path / "sprite.png"
    render_cfg = cfg.end_to_end.render
    render_cfg["sprite_path"] = str(path)
    renderer = FullFrameRenderer(cfg.camera, render_cfg, np.random.default_rng(0))
    assert renderer._sprite is None
    path.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="cannot decode configured sprite"):
        FullFrameRenderer(cfg.camera, render_cfg, np.random.default_rng(0))


def test_model_restore_requires_recorded_architecture_and_strict_weights():
    model = torch.nn.Linear(2, 1)
    with pytest.raises(KeyError, match="model_config"):
        checkpoint.load_model_weights(model, {"model": model.state_dict()}, {})
    with pytest.raises(RuntimeError, match="Missing key"):
        checkpoint.load_model_weights(model, {"model": {}, "model_config": {}}, {})


@pytest.mark.parametrize("error", [
    FileNotFoundError("gz missing"), subprocess.TimeoutExpired(["gz"], 5),
    subprocess.CalledProcessError(1, ["gz"], stderr="version query failed"),
])
def test_version_query_failures_preserve_original_error(monkeypatch, error):
    monkeypatch.setattr(checkpoint.subprocess, "run", MagicMock(side_effect=error))
    with pytest.raises(type(error)) as caught:
        checkpoint._command_version(["gz"])
    assert caught.value is error


def test_empty_version_output_is_not_unknown(monkeypatch):
    monkeypatch.setattr(checkpoint.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="\n"))
    with pytest.raises(ValueError, match="returned no version"):
        checkpoint._command_version(["gz"])


@pytest.mark.parametrize("missing", ["rng_state", "torch", "cuda", "numpy"])
def test_resume_requires_complete_rng_state(monkeypatch, missing):
    monkeypatch.setattr(torch, "set_rng_state", MagicMock())
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", MagicMock())
    monkeypatch.setattr(np.random, "set_state", MagicMock())
    state = {"torch": torch.get_rng_state(), "cuda": [], "numpy": np.random.get_state()}
    source = {"rng_state": state}
    del (source if missing == "rng_state" else state)[missing]
    with pytest.raises(KeyError, match=missing):
        _restore_rng(source)
    torch.set_rng_state.assert_not_called()
    torch.cuda.set_rng_state_all.assert_not_called()
    np.random.set_state.assert_not_called()


def test_resume_restores_random_sequences(monkeypatch):
    cuda_restore = MagicMock()
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", cuda_restore)
    state = {"torch": torch.get_rng_state(), "cuda": [], "numpy": np.random.get_state()}
    try:
        expected_torch = torch.rand(4)
        expected_numpy = np.random.random(4)
        _restore_rng({"rng_state": state})
        assert torch.equal(torch.rand(4), expected_torch)
        np.testing.assert_array_equal(np.random.random(4), expected_numpy)
        cuda_restore.assert_called_once_with([])
    finally:
        torch.set_rng_state(state["torch"])
        np.random.set_state(state["numpy"])


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    metadata = {
        "phase": 3,
        "input": {"image_width": 6, "image_height": 4, "history_frames": 2},
        "action_protocol": {"velocity_max": 8., "yaw_rate_max": 1.},
        "safety": {"confidence_threshold": .5},
    }
    path = tmp_path / "policy_meta.json"
    path.write_text(json.dumps(metadata))
    monkeypatch.setattr(torch.jit, "load", MagicMock())
    return EndToEndRuntime(tmp_path / "policy.pt"), path, metadata


@pytest.mark.parametrize("value", [0.5, float("nan"), -1., 256.])
def test_runtime_rejects_non_uint8_images_before_inference(runtime, value):
    instance, _, _ = runtime
    with pytest.raises(ValueError, match="uint8"):
        instance.step(np.full((4, 6, 3), value), yaw=0.)
    assert not instance._history
    instance.model.assert_not_called()


def test_runtime_rejects_unknown_preprocessing(runtime, tmp_path):
    _, path, metadata = runtime
    metadata["input"]["preprocessing"] = "misspelled_transform"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="unsupported image preprocessing"):
        EndToEndRuntime(tmp_path / "policy.pt")


def test_runtime_retains_uint8_bgr_conversion(runtime):
    instance, _, _ = runtime
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    image[..., 0] = 255
    prepared = instance._prepare_frame(image, "BGR")
    assert prepared.shape == (3, 4, 6)
    assert np.all(prepared[2] == 255)
    assert np.all(prepared[:2] == 0)
