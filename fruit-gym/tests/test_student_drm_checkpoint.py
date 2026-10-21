"""Checkpoint format v2 and the evaluator plug-in for DrMMultiViewAgent (CPU, no MuJoCo)."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from student_rl import checkpointing  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    # keep these tests off the GPU (and working where CUDA is hidden)
    monkeypatch.setenv("STUDENT_RL_DEVICE", "cpu")

SMALL = dict(
    lr=1e-4, feature_dim=8, hidden_dim=16, critic_target_tau=0.01, dormant_threshold=0.025,
    target_dormant_ratio=0.2, dormant_temp=10.0, target_lambda=0.6, lambda_temp=50.0,
    dormant_perturb_interval=100_000, min_perturb_factor=0.2, max_perturb_factor=0.9, perturb_rate=2.0,
    num_expl_steps=10, stddev_type="awake", stddev_schedule="linear(1.0,0.1,1000)", stddev_clip=0.3,
    expectile=0.9, use_tb=True, state_dim=18, use_bf16=False, dormant_log_every=10,
)


def _agent(cams):
    kwargs = dict(SMALL, obs_shape=[3 * len(cams), 84, 84], action_shape=[5], n_cams=len(cams))
    return checkpointing.build_agent(kwargs, "cpu")


def _spaces(cams, single_image=False):
    state = gym.spaces.Box(-np.inf, np.inf, (18,), np.float32)
    img = gym.spaces.Box(0, 255, (84, 84, 3), np.uint8)
    if single_image:
        obs_space = gym.spaces.Dict({"image": img, "state": state})
    else:
        obs_space = gym.spaces.Dict({"images": gym.spaces.Dict({c: img for c in cams}), "state": state})
    return obs_space, gym.spaces.Box(-1.0, 1.0, (5,), np.float32)


def _save(tmp_path, agent, cams, step=1234):
    path = tmp_path / "ckpt.pt"
    meta = {"cameras": list(cams), "cfg": {"seed": 1}, "env_kwargs": {"cameras": list(cams)}}
    checkpointing.save_checkpoint(path, step=step, episode=7, agent=agent, meta=meta,
                                  extra={"best_score": [-float("inf"), 0.0, -1.0]})
    return path


def test_round_trip_rebuilds_identical_policy(tmp_path):
    cams = ("wrist1", "wrist2")
    agent = _agent(cams)
    agent.awaken_step, agent.dormant_ratio = 321, 0.37
    path = _save(tmp_path, agent, cams)
    assert not path.with_name(path.name + ".tmp").exists()

    raw = torch.load(path, map_location="cpu", weights_only=True)  # plain types only
    assert raw["format"] == 2 and raw["step"] == 1234 and raw["meta"]["cameras"] == list(cams)

    loaded, ckpt = checkpointing.load_for_inference(path, "cpu")
    assert loaded.awaken_step == 321 and loaded.dormant_ratio == pytest.approx(0.37)
    obs = np.random.default_rng(0).integers(0, 255, (6, 84, 84), dtype=np.uint8)
    state = np.linspace(-1, 1, 18).astype(np.float32)
    a1 = agent.act(obs, 5000, eval_mode=True, obs_sensor=state)
    a2 = loaded.act(obs, 5000, eval_mode=True, obs_sensor=state)
    np.testing.assert_allclose(a1, a2, atol=1e-6)


def test_resume_load_restores_optimizer_and_rejects_architecture_change(tmp_path):
    cams = ("wrist1", "wrist2")
    agent = _agent(cams)
    path = _save(tmp_path, agent, cams)
    fresh = _agent(cams)
    ckpt = checkpointing.load_checkpoint(path, fresh, "cpu")
    assert ckpt["episode"] == 7
    for name in checkpointing.NETS:
        for (k, v), (_, w) in zip(getattr(agent, name).state_dict().items(), getattr(fresh, name).state_dict().items()):
            assert torch.equal(v, w), (name, k)
    with pytest.raises(ValueError, match="architecture"):
        checkpointing.load_checkpoint(path, _agent(("wrist1",)), "cpu")


def test_old_format_is_rejected_with_a_clear_message(tmp_path):
    path = tmp_path / "old.pt"
    torch.save({"step": 1, "episode": 1}, path)
    with pytest.raises(ValueError, match="format-2"):
        checkpointing.load_for_inference(path, "cpu")


def test_plugin_two_camera_checkpoint(tmp_path):
    from student_rl.algorithms import drm_agent

    cams = ("wrist1", "wrist2")
    path = _save(tmp_path, _agent(cams), cams, step=3)  # step < num_expl_steps
    obs_space, act_space = _spaces(cams)
    policy = drm_agent.create_agent(obs_space, act_space, seed=0, checkpoint=str(path))
    assert policy.step >= 10  # never in the uniform-exploration branch
    policy.reset()
    obs = {"images": {c: np.zeros((84, 84, 3), np.uint8)[::-1] for c in cams}, "state": np.zeros(18, np.float32)}
    for deterministic in (True, False):
        action = policy.act(obs, deterministic=deterministic)
        assert action.shape == (5,) and action.dtype == np.float32 and np.all(np.abs(action) <= 1)

    # the official one-camera evaluator cannot feed a two-camera checkpoint
    single_space, _ = _spaces(cams, single_image=True)
    with pytest.raises(ValueError, match="evaluate_multicam"):
        drm_agent.create_agent(single_space, act_space, seed=0, checkpoint=str(path))
    with pytest.raises(ValueError, match="cameras"):
        drm_agent.create_agent(_spaces(("wrist1",))[0], act_space, seed=0, checkpoint=str(path))


def test_plugin_single_camera_checkpoint_works_with_official_observation(tmp_path):
    from student_rl.algorithms import drm_agent

    cams = ("wrist1",)
    path = _save(tmp_path, _agent(cams), cams)
    obs_space, act_space = _spaces(cams, single_image=True)
    policy = drm_agent.create_agent(obs_space, act_space, seed=0, checkpoint=str(path))
    action = policy.act({"image": np.zeros((84, 84, 3), np.uint8), "state": np.zeros(18, np.float32)}, True)
    assert action.shape == (5,)
    with pytest.raises(ValueError):
        drm_agent.create_agent(obs_space, act_space, seed=0, checkpoint=None)


def test_best_checkpoint_without_optimizer_state_loads_for_inference(tmp_path):
    cams = ("wrist1", "wrist2")
    agent = _agent(cams)
    path = tmp_path / "best.pt"
    checkpointing.save_checkpoint(path, step=5, episode=1, agent=agent, meta={"cameras": list(cams)},
                                  optimizers=False)
    raw = torch.load(path, map_location="cpu", weights_only=True)
    assert not any(k in raw for k in checkpointing.OPTS)
    loaded, _ = checkpointing.load_for_inference(path, "cpu")
    assert not loaded.training


def test_plugin_rejects_what_the_official_evaluator_cannot_reproduce(tmp_path, monkeypatch):
    from student_rl.algorithms import drm_agent

    obs_space, act_space = _spaces(("wrist1",), single_image=True)
    # a wrist2 checkpoint: the official evaluator's single image does not say which camera it is
    agent = _agent(("wrist2",))
    path = tmp_path / "w2.pt"
    checkpointing.save_checkpoint(path, step=50, episode=1, agent=agent,
                                  meta={"cameras": ["wrist2"], "env_kwargs": {"physics_dt": 0.001}})
    with pytest.raises(ValueError, match="DRM_AGENT_CAMERA"):
        drm_agent.create_agent(obs_space, act_space, seed=0, checkpoint=str(path))
    monkeypatch.setenv("DRM_AGENT_CAMERA", "wrist2")
    drm_agent.create_agent(obs_space, act_space, seed=0, checkpoint=str(path))
    # a different physics step than student_rl.evaluate uses
    path2 = tmp_path / "dt.pt"
    checkpointing.save_checkpoint(path2, step=50, episode=1, agent=_agent(("wrist1",)),
                                  meta={"cameras": ["wrist1"], "env_kwargs": {"physics_dt": 0.002}})
    with pytest.raises(ValueError, match="physics_dt"):
        drm_agent.create_agent(obs_space, act_space, seed=0, checkpoint=str(path2))
