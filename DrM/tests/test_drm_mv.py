"""CPU tests for DrM/agents/drm_mv.py (multi-camera + state DrM agent).

Run:  .venv311/Scripts/python.exe -m pytest DrM/tests -q -p no:cacheprovider
  or: .venv311/Scripts/python.exe DrM/tests/test_drm_mv.py   (no pytest needed)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]  # f_2
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from DrM.agents import drm_mv  # noqa: E402
from DrM.agents.drm_mv import (DrMMultiViewAgent, MultiViewEncoder,  # noqa: E402
                               stack_frames)

torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

A = 5  # action dim
S = 18  # state dim
B = 8  # batch size
PER_VIEW = 32 * 35 * 35  # 39200

EXPECTED_KEYS = {
    'batch_reward', 'actor_dormant_ratio', 'critic_dormant_ratio',
    'predictor_dormant_ratio', 'predictor_loss', 'critic_target_q',
    'critic_q1', 'critic_q2', 'critic_loss', 'actor_loss', 'actor_logprob',
    'actor_ent', 'actor_std', 'lambda', 'awaken_step'
}


def _seed(s=0):
    torch.manual_seed(s)
    np.random.seed(s)


def make_agent(n_cams=2, frame_stack=1, **overrides):
    kw = dict(
        obs_shape=(3 * n_cams * frame_stack, 84, 84), action_shape=(A,),
        device='cpu', lr=1e-4, feature_dim=16, hidden_dim=32,
        critic_target_tau=0.01, dormant_threshold=0.025,
        target_dormant_ratio=0.2, dormant_temp=10, target_lambda=0.6,
        lambda_temp=50, dormant_perturb_interval=10**9,
        min_perturb_factor=0.2, max_perturb_factor=0.9, perturb_rate=2,
        num_expl_steps=0, stddev_type='awake',
        stddev_schedule='linear(1.0,0.1,100000)', stddev_clip=0.3,
        expectile=0.9, use_tb=True, n_cams=n_cams, state_dim=S)
    kw.update(overrides)
    return DrMMultiViewAgent(**kw)


def fake_batch(c, batch=B, numpy_out=False):
    obs = torch.randint(0, 256, (batch, c, 84, 84), dtype=torch.uint8)
    next_obs = torch.randint(0, 256, (batch, c, 84, 84), dtype=torch.uint8)
    action = torch.rand(batch, A) * 2 - 1
    reward = torch.rand(batch, 1)
    discount = torch.full((batch, 1), 0.99)
    s = torch.randn(batch, S)
    ns = torch.randn(batch, S)
    out = (obs, action, reward, discount, next_obs, s, ns)
    if numpy_out:
        out = tuple(x.numpy() for x in out)
    return out


def fake_iter(c, batch=B, numpy_out=False):
    while True:
        yield fake_batch(c, batch, numpy_out)


def _check_metrics(m):
    assert set(m) == EXPECTED_KEYS, set(m) ^ EXPECTED_KEYS
    for k, v in m.items():
        assert type(v) is float, (k, type(v))
        assert math.isfinite(v), (k, v)


# 1 -------------------------------------------------------------------------
def test_view_independence():
    _seed(0)
    enc = MultiViewEncoder((6, 84, 84), 2)
    assert enc.repr_dim == 2 * PER_VIEW
    x = torch.randint(0, 256, (2, 6, 84, 84)).float()
    x2 = x.clone()
    x2[:, 3:] = torch.randint(0, 256, (2, 3, 84, 84)).float()  # second camera only
    with torch.no_grad():
        f1, f2 = enc(x), enc(x2)
    assert f1.shape == (2, 2 * PER_VIEW)
    assert torch.allclose(f1[:, :PER_VIEW], f2[:, :PER_VIEW], atol=1e-6, rtol=0)
    assert not torch.allclose(f1[:, PER_VIEW:], f2[:, PER_VIEW:])

    # changing the first camera changes only the first block
    x3 = x.clone()
    x3[:, :3] = 255 - x3[:, :3]
    with torch.no_grad():
        f3 = enc(x3)
    assert not torch.allclose(f1[:, :PER_VIEW], f3[:, :PER_VIEW])
    assert torch.allclose(f1[:, PER_VIEW:], f3[:, PER_VIEW:], atol=1e-6, rtol=0)


# 2 -------------------------------------------------------------------------
def test_single_view_matches_drm_encoder():
    from DrM.agents.drm import Encoder
    ref = Encoder((3, 84, 84))
    enc = MultiViewEncoder((3, 84, 84), 1)
    a = {k: tuple(v.shape) for k, v in ref.state_dict().items()}
    b = {k: tuple(v.shape) for k, v in enc.state_dict().items()}
    assert a == b
    assert enc.repr_dim == ref.repr_dim
    # same weights -> same output
    enc.load_state_dict(ref.state_dict())
    x = torch.randint(0, 256, (2, 3, 84, 84)).float()
    with torch.no_grad():
        assert torch.allclose(enc(x), ref(x), atol=1e-6)

    # agent with encoder_views=1 on a single camera builds the same encoder
    agent = make_agent(n_cams=1, encoder_views=1)
    c = {k: tuple(v.shape) for k, v in agent.encoder.state_dict().items()}
    assert c == a


# 3 -------------------------------------------------------------------------
def test_act_shapes_strides_and_random_exploration():
    _seed(1)
    agent = make_agent(num_expl_steps=1000, stddev_type='dormant',
                       dormant_temp=100.0)
    agent.dormant_ratio = 0.0  # -> dormant_stddev ~ 2e-9: sampling ~= the mean
    base = np.random.randint(0, 256, (6, 84, 84), dtype=np.uint8)
    obs = base[:, ::-1, :]  # negative-stride view
    assert any(s < 0 for s in obs.strides)
    state = np.random.randn(S).astype(np.float32)

    outs = {}
    for eval_mode in (True, False):
        for step in (0, 5000):
            a = agent.act(obs, step, eval_mode, state)
            assert isinstance(a, np.ndarray)
            assert a.dtype == np.float32 and a.shape == (A,)
            assert np.all(a >= -1.0) and np.all(a <= 1.0)
            outs[(eval_mode, step)] = a

    # non-contiguous float state is accepted too
    agent.act(obs, 0, True, np.random.randn(2 * S).astype(np.float32)[::2])

    mean = agent.act(obs, 5000, True, state)
    # after the exploration phase, sampling with a ~0 std stays at the mean
    samples = np.stack([agent.act(obs, 5000, False, state) for _ in range(20)])
    assert np.allclose(samples, mean, atol=1e-4)
    # during the exploration phase actions are uniform in [-1, 1]
    rnd = np.stack([agent.act(obs, 10, False, state) for _ in range(400)])
    assert rnd.min() < -0.9 and rnd.max() > 0.9
    assert abs(rnd.mean()) < 0.1
    assert abs(rnd.std() - 1 / math.sqrt(3)) < 0.05
    assert np.abs(rnd - mean).mean() > 0.3
    # eval mode ignores num_expl_steps
    assert np.allclose(agent.act(obs, 10, True, state), mean)


# 4 -------------------------------------------------------------------------
def test_update_metrics_stable_keys_and_cached_dormant():
    _seed(2)
    agent = make_agent(dormant_log_every=2, num_expl_steps=1)
    calls = []
    real = drm_mv.utils.cal_dormant_ratio

    def spy(model, *inputs, **kw):
        calls.append(type(model).__name__)
        return real(model, *inputs, **kw)

    drm_mv.utils.cal_dormant_ratio = spy
    try:
        it = fake_iter(6)
        keysets = []
        all_metrics = []
        for step in range(1, 6):  # 5 updates: logging ratios at updates 0, 2, 4
            m = agent.update(it, step)
            _check_metrics(m)
            keysets.append(tuple(m))
            all_metrics.append(m)
    finally:
        drm_mv.utils.cal_dormant_ratio = real

    assert len(set(keysets)) == 1  # same keys, same order
    assert calls.count('Actor') == 5
    assert calls.count('Critic') == 3
    assert calls.count('VNetwork') == 3
    assert 'MultiViewEncoder' not in calls
    # cached values repeated on the updates in between
    assert all_metrics[1]['critic_dormant_ratio'] == all_metrics[0]['critic_dormant_ratio']
    assert all_metrics[3]['predictor_dormant_ratio'] == all_metrics[2]['predictor_dormant_ratio']
    for m in all_metrics:
        assert 0.0 <= m['actor_dormant_ratio'] <= 1.0
        assert m['awaken_step'] == -1.0 or m['awaken_step'] >= 2

    # numpy batches work as well
    m = agent.update(fake_iter(6, numpy_out=True), 6)
    _check_metrics(m)


def test_update_changes_weights_and_target_lerp():
    _seed(3)
    agent = make_agent()
    before = {n: {k: v.clone() for k, v in getattr(agent, n).state_dict().items()}
              for n in ('encoder', 'actor', 'critic', 'critic_target', 'value_predictor')}
    agent.update(fake_iter(6), 1)
    for n, sd in before.items():
        now = getattr(agent, n).state_dict()
        assert any(not torch.equal(sd[k], now[k]) for k in sd), n
    # the critic target moved by tau towards the updated critic
    tau = agent.critic_target_tau
    for k, v in agent.critic_target.state_dict().items():
        exp = before['critic_target'][k] + tau * (agent.critic.state_dict()[k] -
                                                  before['critic_target'][k])
        assert torch.allclose(v, exp, atol=1e-6), k
    # critic weights are trainable again after update_actor
    assert all(p.requires_grad for p in agent.critic.parameters())


def test_gradient_isolation():
    """Each loss writes gradients only into the networks it should:
    predictor loss -> value_predictor only (critic Q under no_grad, detached
    features); critic loss -> encoder + critic; actor loss -> actor only
    (critic weights frozen, detached features)."""
    _seed(10)
    agent = make_agent()
    nets = ('encoder', 'critic', 'actor', 'value_predictor')

    def snap(m):
        return [None if p.grad is None else p.grad.clone() for p in m.parameters()]

    def changed(a, b):
        return any((x is None) != (y is None) or (x is not None and not torch.equal(x, y))
                   for x, y in zip(a, b))

    seen = {}
    for name in ('update_predictor', 'update_critic', 'update_actor'):
        fn = getattr(agent, name)

        def wrapped(*args, _fn=fn, _name=name, **kwargs):
            before = {n: snap(getattr(agent, n)) for n in nets}
            out = _fn(*args, **kwargs)
            seen[_name] = {n: changed(before[n], snap(getattr(agent, n))) for n in nets}
            return out

        setattr(agent, name, wrapped)

    for step in (1, 2):  # second update: every grad starts non-None
        agent.update(fake_iter(6), step)
        assert seen['update_predictor'] == dict(
            encoder=False, critic=False, actor=False, value_predictor=True), seen
        assert seen['update_critic'] == dict(
            encoder=True, critic=True, actor=False, value_predictor=False), seen
        assert seen['update_actor'] == dict(
            encoder=False, critic=False, actor=True, value_predictor=False), seen


def test_encoder_views_must_respect_camera_boundaries():
    for bad in (3, 6):  # would split a camera's RGB channels across views
        try:
            make_agent(n_cams=2, encoder_views=bad)
        except AssertionError:
            continue
        raise AssertionError(f'encoder_views={bad} with n_cams=2 must raise')
    assert make_agent(n_cams=2, encoder_views=None).encoder.views == 2
    assert make_agent(n_cams=2, encoder_views=1).encoder.views == 1


# 5 -------------------------------------------------------------------------
def test_perturb_stop_step():
    _seed(4)
    agent = make_agent(dormant_perturb_interval=2)
    agent.perturb_stop_step = 3
    seen = []
    real = agent.perturb

    def spy(step):
        seen.append(step)
        return real(step)

    agent.perturb = spy
    it = fake_iter(6, batch=4)
    for step in range(0, 5):
        agent.update(it, step)
    assert seen == [2]

    # without a stop step it perturbs at every positive multiple
    agent.perturb_stop_step = None
    seen.clear()
    for step in (4, 5, 6):
        agent.update(it, step)
    assert seen == [4, 6]


# 6 -------------------------------------------------------------------------
def test_per_camera_augmentation():
    _seed(5)
    agent = make_agent()
    img = torch.randint(0, 256, (B, 3, 84, 84)).float()
    x = torch.cat([img, img], dim=1)  # both camera slots identical
    y = agent._aug(x)
    assert y.shape == x.shape
    differ = [not torch.equal(y[i, :3], y[i, 3:]) for i in range(B)]
    assert any(differ)

    # frames of the same camera share one shift (frame_stack=2)
    agent2 = make_agent(n_cams=2, frame_stack=2)
    x2 = torch.cat([img, img, img, img], dim=1)  # (B, 12, 84, 84)
    y2 = agent2._aug(x2)
    for i in range(B):
        assert torch.equal(y2[i, 0:3], y2[i, 3:6])  # cam0 frames
        assert torch.equal(y2[i, 6:9], y2[i, 9:12])  # cam1 frames
    assert any(not torch.equal(y2[i, 0:3], y2[i, 6:9]) for i in range(B))


# 7 -------------------------------------------------------------------------
def test_init_kwargs_roundtrip():
    _seed(6)
    agent = make_agent(obs_shape=np.array([6, 84, 84]), action_shape=[np.int64(A)],
                       lr=np.float32(1e-4), encoder_views=None)
    s = json.dumps(agent.init_kwargs)
    kw = json.loads(s)
    assert 'device' not in kw
    assert kw['obs_shape'] == [6, 84, 84] and kw['action_shape'] == [A]
    assert kw['encoder_views'] == 2 and kw['n_cams'] == 2 and kw['state_dim'] == S
    expected_args = {
        'obs_shape', 'action_shape', 'lr', 'feature_dim', 'hidden_dim',
        'critic_target_tau', 'dormant_threshold', 'target_dormant_ratio',
        'dormant_temp', 'target_lambda', 'lambda_temp',
        'dormant_perturb_interval', 'min_perturb_factor',
        'max_perturb_factor', 'perturb_rate', 'num_expl_steps', 'stddev_type',
        'stddev_schedule', 'stddev_clip', 'expectile', 'use_tb', 'n_cams',
        'state_dim', 'encoder_views', 'use_bf16', 'dormant_log_every'
    }
    assert set(kw) == expected_args

    agent.update(fake_iter(6), 1)  # move the weights away from init

    rebuilt = DrMMultiViewAgent(device='cpu', **{
        k: (tuple(v) if k in ('obs_shape', 'action_shape') else v)
        for k, v in kw.items()
    })
    assert json.dumps(rebuilt.init_kwargs) == s
    nets = ('encoder', 'actor', 'critic', 'critic_target', 'value_predictor')
    for n in nets:
        a = {k: tuple(v.shape) for k, v in getattr(agent, n).state_dict().items()}
        b = {k: tuple(v.shape) for k, v in getattr(rebuilt, n).state_dict().items()}
        assert a == b, n
        getattr(rebuilt, n).load_state_dict(getattr(agent, n).state_dict())

    obs = np.random.randint(0, 256, (6, 84, 84), dtype=np.uint8)
    state = np.random.randn(S).astype(np.float32)
    agent.train(False)
    rebuilt.train(False)
    a1 = agent.act(obs, 10**6, True, state)
    a2 = rebuilt.act(obs, 10**6, True, state)
    assert np.allclose(a1, a2, atol=1e-6)


# 8 -------------------------------------------------------------------------
def test_stddev_max():
    agent = make_agent(stddev_type='max', stddev_schedule='linear(1.0,0.1,1000)')
    agent.dormant_ratio = 0.0  # dormant_stddev = 1/(1+e^2) ~ 0.119
    assert agent.stddev(0) == 1.0
    assert abs(agent.stddev(10**6) - agent.dormant_stddev) < 1e-12
    assert isinstance(agent.stddev(500), float)
    obs = np.zeros((6, 84, 84), np.uint8)
    a = agent.act(obs, 10, False, np.zeros(S, np.float32))
    assert a.shape == (A,)
    _check_metrics(agent.update(fake_iter(6, batch=4), 1))


def test_stddev_awake_and_unknown():
    agent = make_agent(stddev_type='awake', stddev_schedule='linear(1.0,0.1,1000)')
    agent.dormant_ratio = 0.0
    assert agent.stddev(10**6) == agent.dormant_stddev  # not awake yet
    agent.awaken_step = 100
    assert agent.stddev(100) == 1.0
    agent.stddev_type = 'bogus'
    try:
        agent.stddev(0)
    except NotImplementedError:
        pass
    else:
        raise AssertionError('unknown stddev_type must raise')


# 9 -------------------------------------------------------------------------
def test_single_camera_end_to_end():
    _seed(7)
    agent = make_agent(n_cams=1)
    assert agent.encoder.repr_dim == PER_VIEW
    obs = np.random.randint(0, 256, (3, 84, 84), dtype=np.uint8)
    a = agent.act(obs, 0, False, np.random.randn(S).astype(np.float32))
    assert a.dtype == np.float32 and a.shape == (A,)
    _check_metrics(agent.update(fake_iter(3), 1))


def test_two_cameras_single_encoder_view():
    _seed(8)
    agent = make_agent(n_cams=2, encoder_views=1)
    assert agent.encoder.repr_dim == PER_VIEW
    assert agent.encoder.convnet[0].in_channels == 6
    obs = np.random.randint(0, 256, (6, 84, 84), dtype=np.uint8)
    assert agent.act(obs, 0, True, np.zeros(S, np.float32)).shape == (A,)
    _check_metrics(agent.update(fake_iter(6), 1))


def test_bf16_flag_is_noop_on_cpu():
    _seed(9)
    a = make_agent(use_bf16=False)
    b = make_agent(use_bf16=True)
    assert not b._bf16
    for n in ('encoder', 'actor'):
        getattr(b, n).load_state_dict(getattr(a, n).state_dict())
    obs = np.random.randint(0, 256, (6, 84, 84), dtype=np.uint8)
    s = np.random.randn(S).astype(np.float32)
    assert np.array_equal(a.act(obs, 0, True, s), b.act(obs, 0, True, s))


def test_stack_frames_layout():
    n_cams, k = 2, 3
    frames = [np.full((3 * n_cams, 4, 4), 10 * t, np.uint8) for t in range(k)]
    for t, f in enumerate(frames):
        f[3:] += 1  # camera 1 = 10*t + 1, camera 0 = 10*t
    out = stack_frames(frames, n_cams)
    assert out.shape == (3 * n_cams * k, 4, 4) and out.flags['C_CONTIGUOUS']
    got = [int(out[3 * i, 0, 0]) for i in range(n_cams * k)]
    assert got == [0, 10, 20, 1, 11, 21]  # camera-major, oldest -> newest
    single = stack_frames([frames[0][:, ::-1]], n_cams)
    assert single.flags['C_CONTIGUOUS']


if __name__ == '__main__':  # minimal runner for environments without pytest
    import time
    import traceback
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith('test_') and callable(f)]
    failed = 0
    t0 = time.time()
    for name, fn in tests:
        try:
            fn()
            print(f'PASS {name}')
        except Exception:  # noqa: BLE001
            failed += 1
            print(f'FAIL {name}')
            traceback.print_exc()
    print(f'{len(tests) - failed} passed, {failed} failed in {time.time() - t0:.2f}s')
    sys.exit(1 if failed else 0)
