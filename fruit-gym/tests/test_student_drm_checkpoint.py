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


def _agent(cams, separate_encoders=False):
    kwargs = dict(SMALL, obs_shape=[3 * len(cams), 84, 84], action_shape=[5], n_cams=len(cams),
                  separate_encoders=separate_encoders)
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


def _same_actions(a, b, n_cams=2):
    obs = np.random.default_rng(0).integers(0, 255, (3 * n_cams, 84, 84), dtype=np.uint8)
    state = np.linspace(-1, 1, 18).astype(np.float32)
    np.testing.assert_allclose(a.act(obs, 5000, eval_mode=True, obs_sensor=state),
                               b.act(obs, 5000, eval_mode=True, obs_sensor=state), atol=1e-6)


def test_separate_encoders_round_trip(tmp_path):
    cams = ("wrist1", "wrist2")
    agent = _agent(cams, separate_encoders=True)
    path = _save(tmp_path, agent, cams)
    assert torch.load(path, map_location="cpu", weights_only=True)["agent_kwargs"]["separate_encoders"] is True

    loaded, ckpt = checkpointing.load_for_inference(path, "cpu")
    assert ckpt["agent_kwargs"]["separate_encoders"] is True
    assert isinstance(loaded.encoder.convnets, torch.nn.ModuleList) and len(loaded.encoder.convnets) == 2
    assert not hasattr(loaded.encoder, "convnet")
    _same_actions(agent, loaded)
    checkpointing.load_checkpoint(path, _agent(cams, separate_encoders=True), "cpu")  # resume: same architecture


def test_resume_rejects_a_change_of_separate_encoders(tmp_path):
    cams = ("wrist1", "wrist2")
    shared = _save(tmp_path / "shared", _agent(cams), cams)
    separate = _save(tmp_path / "separate", _agent(cams, separate_encoders=True), cams)
    with pytest.raises(ValueError, match="architecture.*separate_encoders"):
        checkpointing.load_checkpoint(shared, _agent(cams, separate_encoders=True), "cpu")
    with pytest.raises(ValueError, match="architecture.*separate_encoders"):
        checkpointing.load_checkpoint(separate, _agent(cams), "cpu")


def test_checkpoint_from_before_separate_encoders_loads_as_shared(tmp_path, capsys):
    cams = ("wrist1", "wrist2")
    agent = _agent(cams)
    path = _save(tmp_path, agent, cams)
    raw = torch.load(path, map_location="cpu", weights_only=True)
    del raw["agent_kwargs"]["separate_encoders"]  # as written before the option existed
    torch.save(raw, path)

    capsys.readouterr()
    checkpointing.load_checkpoint(path, _agent(cams), "cpu")  # resume into a shared agent: no mismatch
    assert "separate_encoders" not in capsys.readouterr().out

    loaded, ckpt = checkpointing.load_for_inference(path, "cpu")
    assert ckpt["agent_kwargs"]["separate_encoders"] is False
    assert loaded.init_kwargs["separate_encoders"] is False
    assert hasattr(loaded.encoder, "convnet") and not hasattr(loaded.encoder, "convnets")
    _same_actions(agent, loaded)


def _add_saved_kwargs(path, drop=(), **kwargs):
    raw = torch.load(path, map_location="cpu", weights_only=True)
    raw["agent_kwargs"].update(kwargs)
    for key in drop:
        del raw["agent_kwargs"][key]
    torch.save(raw, path)


REMOVED = r"encoder_views=1 \(one encoder over all 2 cameras' channels\), a mode that was removed"


def test_normalise_agent_kwargs():
    norm = checkpointing.normalise_agent_kwargs
    legacy = {"n_cams": 2, "encoder_views": 2, "lr": 1e-4}
    assert norm(legacy) == {"n_cams": 2, "lr": 1e-4, "separate_encoders": False}
    assert legacy == {"n_cams": 2, "encoder_views": 2, "lr": 1e-4}  # a new dict; the input is unchanged
    assert norm({"n_cams": 2, "encoder_views": None}) == {"n_cams": 2, "separate_encoders": False}
    assert norm({"n_cams": 1, "encoder_views": 1}) == {"n_cams": 1, "separate_encoders": False}  # one camera
    assert norm({"n_cams": 2, "separate_encoders": True}) == {"n_cams": 2, "separate_encoders": True}
    with pytest.raises(ValueError, match=REMOVED):
        norm({"n_cams": 2, "encoder_views": 1})


# runs started on 15 Dec 2026 stored both encoder_views and separate_encoders; older runs only encoder_views
@pytest.mark.parametrize("drop", [(), ("separate_encoders",)])
@pytest.mark.parametrize("cams, views", [(("wrist1", "wrist2"), 2), (("wrist1",), 1)])
def test_checkpoint_with_one_encoder_view_per_camera_still_loads(tmp_path, capsys, cams, views, drop):
    # what every run stored before encoder_views was removed: one view per camera (== n_cams)
    agent = _agent(cams)
    path = _save(tmp_path, agent, cams)
    _add_saved_kwargs(path, drop=drop, encoder_views=views)

    capsys.readouterr()
    checkpointing.load_checkpoint(path, _agent(cams), "cpu")  # resume: no architecture error
    out = capsys.readouterr().out
    assert "encoder_views" not in out and "[checkpoint] note" not in out

    loaded, ckpt = checkpointing.load_for_inference(path, "cpu")
    assert "encoder_views" not in ckpt["agent_kwargs"] and "encoder_views" not in loaded.init_kwargs
    _same_actions(agent, loaded, n_cams=len(cams))


def test_checkpoint_of_the_removed_six_channel_encoder_is_refused(tmp_path):
    cams = ("wrist1", "wrist2")
    path = _save(tmp_path, _agent(cams), cams)
    _add_saved_kwargs(path, encoder_views=1)  # one encoder over both cameras' stacked channels
    with pytest.raises(ValueError, match=REMOVED):
        checkpointing.load_for_inference(path, "cpu")
    with pytest.raises(ValueError, match=REMOVED):
        checkpointing.load_checkpoint(path, _agent(cams), "cpu")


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


def test_plugin_warns_when_the_checkpoint_used_a_fixed_scene_the_official_evaluator_cannot_build(tmp_path):
    """student_rl.evaluate builds the original fixed scene (or randomised ones): a run trained on another
    stage-1 scene (env kwarg fixed_scene, e.g. x02_bush) still loads, with a warning pointing to evaluate_multicam."""
    from student_rl.algorithms import drm_agent

    obs_space, act_space = _spaces(("wrist1",), single_image=True)
    path = tmp_path / "x02.pt"
    meta = {"cameras": ["wrist1"], "env_config": {"scene": "x02_bush"},
            "env_kwargs": {"physics_dt": 0.001, "fixed_scene": {"position_deviation_std": [0.02, 0.06, 0.06]}}}
    checkpointing.save_checkpoint(path, step=50, episode=1, agent=_agent(("wrist1",)), meta=meta)
    with pytest.warns(UserWarning, match="x02_bush.*evaluate_multicam"):
        drm_agent.create_agent(obs_space, act_space, seed=0, checkpoint=str(path))
    path2 = tmp_path / "orig.pt"  # the original scene (or a randomised run): no fixed_scene, no warning
    checkpointing.save_checkpoint(path2, step=50, episode=1, agent=_agent(("wrist1",)),
                                  meta={"cameras": ["wrist1"], "env_kwargs": {"physics_dt": 0.001}})
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("error")
        drm_agent.create_agent(obs_space, act_space, seed=0, checkpoint=str(path2))
