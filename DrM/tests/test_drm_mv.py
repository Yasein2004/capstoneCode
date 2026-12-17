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

    # an agent with a single camera builds the same encoder
    agent = make_agent(n_cams=1)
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


def test_encoder_always_one_view_per_camera():
    for n_cams in (1, 2, 3):
        agent = make_agent(n_cams=n_cams)
        enc = agent.encoder
        assert enc.views == n_cams and enc.view_c == 3, n_cams
        assert enc.repr_dim == n_cams * PER_VIEW
        assert enc.convnet[0].in_channels == 3  # one camera's RGB, never more
        assert not hasattr(agent, 'encoder_views')
        assert 'encoder_views' not in agent.init_kwargs
    # the removed option is no longer a parameter at all
    for value in (None, 1, 2):
        try:
            make_agent(n_cams=2, encoder_views=value)
        except TypeError:
            continue
        raise AssertionError(f'encoder_views={value!r} must raise TypeError')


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
                       lr=np.float32(1e-4))
    s = json.dumps(agent.init_kwargs)
    kw = json.loads(s)
    assert 'device' not in kw
    assert kw['obs_shape'] == [6, 84, 84] and kw['action_shape'] == [A]
    assert kw['n_cams'] == 2 and kw['state_dim'] == S
    expected_args = {
        'obs_shape', 'action_shape', 'lr', 'feature_dim', 'hidden_dim',
        'critic_target_tau', 'dormant_threshold', 'target_dormant_ratio',
        'dormant_temp', 'target_lambda', 'lambda_temp',
        'dormant_perturb_interval', 'min_perturb_factor',
        'max_perturb_factor', 'perturb_rate', 'num_expl_steps', 'stddev_type',
        'stddev_schedule', 'stddev_clip', 'expectile', 'use_tb', 'n_cams',
        'state_dim', 'use_bf16', 'dormant_log_every', 'separate_encoders'
    }
    assert set(kw) == expected_args
    assert kw['separate_encoders'] is False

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


# 10 ------------------------------------------------------------------------
# one conv stack per camera (separate_encoders=True / shared=False)
def _n_params(m):
    return sum(p.numel() for p in m.parameters())


def _reference_conv_stack(view_c):
    """Frozen copy of the shared conv stack as built before shared=False was
    added: Sequential construction, then weight_init (as self.apply did)."""
    nn = torch.nn
    net = nn.Sequential(nn.Conv2d(view_c, 32, 3, stride=2),
                        nn.ReLU(), nn.Conv2d(32, 32, 3, stride=1),
                        nn.ReLU(), nn.Conv2d(32, 32, 3, stride=1),
                        nn.ReLU(), nn.Conv2d(32, 32, 3, stride=1),
                        nn.ReLU())
    net.apply(drm_mv.utils.weight_init)
    return net


def test_shared_encoder_init_unchanged():
    """shared=True (the default) builds the same module with the same RNG
    consumption as before: seeded construction gives bit-identical weights."""
    # (obs channels, cameras): 2 cams; 1 cam with frame_stack=2; 1 cam;
    # 2 cams with frame_stack=2
    for obs_shape, views in (((6, 84, 84), 2), ((6, 84, 84), 1),
                             ((3, 84, 84), 1), ((12, 84, 84), 2)):
        _seed(20)
        enc = MultiViewEncoder(obs_shape, views)
        after_enc = torch.rand(3)
        _seed(20)
        ref = _reference_conv_stack(obs_shape[0] // views)
        after_ref = torch.rand(3)
        assert enc.shared is True and not hasattr(enc, 'convnets')
        sd, ref_sd = enc.state_dict(), ref.state_dict()
        assert list(sd) == ['convnet.' + k for k in ref_sd]
        for k, v in ref_sd.items():
            assert torch.equal(sd['convnet.' + k], v), (obs_shape, views, k)
        assert torch.equal(after_enc, after_ref)  # same RNG consumption
        _seed(20)
        assert all(torch.equal(a, b) for a, b in zip(
            MultiViewEncoder(obs_shape, views, shared=True).state_dict().values(),
            sd.values()))

    # and drm.py's (unchanged) Encoder, seeded the same way
    from DrM.agents.drm import Encoder
    _seed(21)
    ref = Encoder((3, 84, 84))
    _seed(21)
    enc = MultiViewEncoder((3, 84, 84), 1)
    for k, v in ref.state_dict().items():
        assert torch.equal(enc.state_dict()[k], v), k


def test_separate_encoder_structure():
    _seed(22)
    enc = MultiViewEncoder((6, 84, 84), 2, shared=False)
    shared = MultiViewEncoder((6, 84, 84), 2)
    assert enc.shared is False and not hasattr(enc, 'convnet')
    assert isinstance(enc.convnets, torch.nn.ModuleList) and len(enc.convnets) == 2
    assert enc.views == 2 and enc.view_c == 3 and enc.repr_dim == 2 * PER_VIEW

    ref_shapes = {k: tuple(v.shape) for k, v in shared.convnet.state_dict().items()}
    for net in enc.convnets:
        assert net[0].in_channels == 3
        assert {k: tuple(v.shape) for k, v in net.state_dict().items()} == ref_shapes
    assert list(enc.state_dict()) == [f'convnets.{v}.{k}' for v in range(2)
                                      for k in shared.convnet.state_dict()]
    # independently initialised stacks (biases start at 0 in both)
    sd0, sd1 = enc.convnets[0].state_dict(), enc.convnets[1].state_dict()
    for k in sd0:
        if k.endswith('weight'):
            assert not torch.equal(sd0[k], sd1[k]), k
    # same initialisation scheme as the shared stack (utils.weight_init):
    # orthogonal conv weights with the ReLU gain, zero biases
    gain2 = torch.nn.init.calculate_gain('relu') ** 2
    for net in enc.convnets:
        for m in net:
            if isinstance(m, torch.nn.Conv2d):
                w = m.weight.detach().reshape(m.out_channels, -1)
                g = w @ w.t() if w.shape[0] <= w.shape[1] else w.t() @ w
                assert torch.allclose(g, gain2 * torch.eye(g.shape[0]), atol=1e-4)
                assert torch.count_nonzero(m.bias) == 0
    assert _n_params(enc) == 2 * _n_params(shared)

    # the agent's encoder and its optimizer cover both stacks
    agent = make_agent(separate_encoders=True)
    assert agent.separate_encoders is True and agent.encoder.shared is False
    assert _n_params(agent.encoder) == 2 * _n_params(make_agent().encoder)
    opt_ids = {id(p) for g in agent.encoder_opt.param_groups for p in g['params']}
    assert opt_ids == {id(p) for p in agent.encoder.parameters()}
    assert len(opt_ids) == 2 * len(list(shared.parameters()))


def test_separate_encoders_camera_independence_and_layout():
    _seed(23)
    enc = MultiViewEncoder((6, 84, 84), 2, shared=False)
    x = torch.randint(0, 256, (2, 6, 84, 84)).float()
    with torch.no_grad():
        f = enc(x)
        assert f.shape == (2, 2 * PER_VIEW)
        # camera v's block = stack v on camera v's scaled channels (NCHW flatten)
        for v in range(2):
            exp = enc.convnets[v](x[:, 3 * v:3 * (v + 1)] / 255.0 - 0.5).reshape(2, -1)
            assert torch.allclose(f[:, v * PER_VIEW:(v + 1) * PER_VIEW], exp,
                                  atol=1e-6, rtol=0), v

        # changing camera 1 changes only block 1, and vice versa
        x1 = x.clone()
        x1[:, 3:] = torch.randint(0, 256, (2, 3, 84, 84)).float()
        f1 = enc(x1)
        assert torch.equal(f[:, :PER_VIEW], f1[:, :PER_VIEW])
        assert not torch.allclose(f[:, PER_VIEW:], f1[:, PER_VIEW:])
        x0 = x.clone()
        x0[:, :3] = 255 - x0[:, :3]
        f0 = enc(x0)
        assert not torch.allclose(f[:, :PER_VIEW], f0[:, :PER_VIEW])
        assert torch.equal(f[:, PER_VIEW:], f0[:, PER_VIEW:])

        # swapping the cameras does NOT swap the blocks (different stacks) ...
        xs = torch.cat([x[:, 3:], x[:, :3]], dim=1)
        fs = enc(xs)
        assert not torch.allclose(fs[:, :PER_VIEW], f[:, PER_VIEW:], atol=1e-3)
        assert not torch.allclose(fs[:, PER_VIEW:], f[:, :PER_VIEW], atol=1e-3)
        # ... whereas with the shared encoder it does
        shared = MultiViewEncoder((6, 84, 84), 2)
        g, gs = shared(x), shared(xs)
        assert torch.allclose(gs[:, :PER_VIEW], g[:, PER_VIEW:], atol=1e-6, rtol=0)
        assert torch.allclose(gs[:, PER_VIEW:], g[:, :PER_VIEW], atol=1e-6, rtol=0)


def test_separate_encoders_match_shared_with_same_weights():
    _seed(24)
    for obs_shape, views in (((6, 84, 84), 2), ((12, 84, 84), 2), ((9, 84, 84), 3)):
        # float64: the summed float32 gradients differ by up to ~1e-4 depending
        # on the CPU thread count, which made a float32 comparison flaky
        shared = MultiViewEncoder(obs_shape, views).double()
        sep = MultiViewEncoder(obs_shape, views, shared=False).double()
        for net in sep.convnets:
            net.load_state_dict(shared.convnet.state_dict())
        x = torch.randint(0, 256, (3,) + obs_shape).double()
        fa, fb = shared(x), sep(x)
        assert fa.shape == fb.shape == (3, views * PER_VIEW)
        assert torch.allclose(fa, fb, atol=1e-5, rtol=0), obs_shape
        # backward: the shared stack's gradient is the sum of the per-view ones
        w = torch.randn_like(fa)
        (fa * w).sum().backward()
        (fb * w).sum().backward()
        for k, p in shared.convnet.named_parameters():
            g = sum(dict(net.named_parameters())[k].grad for net in sep.convnets)
            assert torch.allclose(p.grad, g, atol=1e-4, rtol=1e-4), (obs_shape, k)

    # same at the agent level: same actions once the weights are copied over
    _seed(25)
    a = make_agent()
    b = make_agent(separate_encoders=True)
    for net in b.encoder.convnets:
        net.load_state_dict(a.encoder.convnet.state_dict())
    b.actor.load_state_dict(a.actor.state_dict())
    obs = np.random.randint(0, 256, (6, 84, 84), dtype=np.uint8)
    s = np.random.randn(S).astype(np.float32)
    assert np.allclose(a.act(obs, 0, True, s), b.act(obs, 0, True, s), atol=1e-5)


def test_separate_encoders_default_unchanged():
    nets = ('encoder', 'actor', 'critic', 'critic_target', 'value_predictor')
    _seed(26)
    a = make_agent()
    _seed(26)
    b = make_agent(separate_encoders=False)
    assert a.separate_encoders is False and b.separate_encoders is False
    assert a.encoder.shared is True and hasattr(a.encoder, 'convnet')
    assert set(a.encoder.state_dict()) == {
        f'convnet.{i}.{p}' for i in (0, 2, 4, 6) for p in ('weight', 'bias')}
    for n in nets:
        sa, sb = getattr(a, n).state_dict(), getattr(b, n).state_dict()
        assert list(sa) == list(sb), n
        assert all(torch.equal(sa[k], sb[k]) for k in sa), n
    assert a.init_kwargs == b.init_kwargs
    assert a.init_kwargs['separate_encoders'] is False


def test_separate_encoders_validation():
    try:
        make_agent(n_cams=1, separate_encoders=True)
    except AssertionError:
        pass
    else:
        raise AssertionError('separate_encoders=True with n_cams=1 must raise')
    for obs_shape in ((6, 84, 84), (3, 84, 84)):
        try:
            MultiViewEncoder(obs_shape, 1, shared=False)
        except AssertionError:
            continue
        raise AssertionError('shared=False with views=1 must raise')

    # flags are stored as plain bools
    a = make_agent(n_cams=2, separate_encoders=np.bool_(True))
    assert a.separate_encoders is True and a.init_kwargs['separate_encoders'] is True
    assert json.loads(json.dumps(a.init_kwargs))['separate_encoders'] is True
    assert make_agent(separate_encoders=0).separate_encoders is False
    # three cameras -> three stacks
    c = make_agent(n_cams=3, separate_encoders=True)
    assert len(c.encoder.convnets) == 3 and c.encoder.repr_dim == 3 * PER_VIEW
    obs = np.random.randint(0, 256, (9, 84, 84), dtype=np.uint8)
    assert c.act(obs, 0, True, np.zeros(S, np.float32)).shape == (A,)


def test_separate_encoders_end_to_end():
    _seed(27)
    agent = make_agent(separate_encoders=True, dormant_log_every=1)
    obs = np.random.randint(0, 256, (6, 84, 84), dtype=np.uint8)
    state = np.random.randn(S).astype(np.float32)
    for eval_mode in (True, False):
        a = agent.act(obs, 0, eval_mode, state)
        assert a.dtype == np.float32 and a.shape == (A,)
        assert np.all(a >= -1.0) and np.all(a <= 1.0)

    before = {k: v.clone() for k, v in agent.encoder.state_dict().items()}
    it = fake_iter(6)
    for step in (1, 2):
        _check_metrics(agent.update(it, step))
    _check_metrics(agent.update(fake_iter(6, numpy_out=True), 3))
    now = agent.encoder.state_dict()
    for v in range(2):  # both stacks are trained
        assert any(not torch.equal(before[k], now[k])
                   for k in before if k.startswith(f'convnets.{v}.')), v


def test_gradient_isolation_separate_encoders():
    """As test_gradient_isolation, with one conv stack per camera: the critic
    loss writes gradients into both stacks, the predictor and actor losses
    into neither."""
    _seed(28)
    agent = make_agent(separate_encoders=True)
    nets = {'convnets.0': agent.encoder.convnets[0],
            'convnets.1': agent.encoder.convnets[1],
            'critic': agent.critic, 'actor': agent.actor,
            'value_predictor': agent.value_predictor}

    def snap(m):
        return [None if p.grad is None else p.grad.clone() for p in m.parameters()]

    def changed(a, b):
        return any((x is None) != (y is None) or (x is not None and not torch.equal(x, y))
                   for x, y in zip(a, b))

    seen = {}
    for name in ('update_predictor', 'update_critic', 'update_actor'):
        fn = getattr(agent, name)

        def wrapped(*args, _fn=fn, _name=name, **kwargs):
            before = {n: snap(m) for n, m in nets.items()}
            out = _fn(*args, **kwargs)
            seen[_name] = {n: changed(before[n], snap(m)) for n, m in nets.items()}
            return out

        setattr(agent, name, wrapped)

    for step in (1, 2):  # second update: every grad starts non-None
        agent.update(fake_iter(6), step)
        assert seen['update_predictor'] == {
            'convnets.0': False, 'convnets.1': False, 'critic': False,
            'actor': False, 'value_predictor': True}, seen
        assert seen['update_critic'] == {
            'convnets.0': True, 'convnets.1': True, 'critic': True,
            'actor': False, 'value_predictor': False}, seen
        assert seen['update_actor'] == {
            'convnets.0': False, 'convnets.1': False, 'critic': False,
            'actor': True, 'value_predictor': False}, seen
        # every parameter of both stacks received a gradient
        assert all(p.grad is not None for p in agent.encoder.parameters())


def test_separate_encoders_perturb_keeps_conv_weights():
    """utils.perturb only perturbs nn.Linear layers: both conv stacks keep
    their weights, only the encoder's Adam state is reset."""
    _seed(29)
    agent = make_agent(separate_encoders=True)
    agent.update(fake_iter(6), 1)  # non-init weights + Adam state
    assert len(agent.encoder_opt.state) == len(list(agent.encoder.parameters()))
    enc_before = {k: v.clone() for k, v in agent.encoder.state_dict().items()}
    actor_before = {k: v.clone() for k, v in agent.actor.state_dict().items()}

    agent.perturb(10)
    enc_now = agent.encoder.state_dict()
    assert list(enc_now) == list(enc_before)
    for k, v in enc_before.items():
        assert torch.equal(enc_now[k], v), k
    assert len(agent.encoder_opt.state) == 0
    actor_now = agent.actor.state_dict()
    assert any(not torch.equal(actor_before[k], actor_now[k]) for k in actor_before)
    # optimizer still bound to the (same) encoder parameters; training goes on
    opt_ids = {id(p) for g in agent.encoder_opt.param_groups for p in g['params']}
    assert opt_ids == {id(p) for p in agent.encoder.parameters()}
    _check_metrics(agent.update(fake_iter(6), 2))
    assert any(not torch.equal(enc_before[k], agent.encoder.state_dict()[k])
               for k in enc_before)


def test_separate_encoders_init_kwargs_roundtrip():
    _seed(30)
    agent = make_agent(separate_encoders=True)
    s = json.dumps(agent.init_kwargs)
    kw = json.loads(s)
    assert kw['separate_encoders'] is True and kw['n_cams'] == 2
    assert 'encoder_views' not in kw

    agent.update(fake_iter(6), 1)  # move the weights away from init

    rebuilt = DrMMultiViewAgent(device='cpu', **{
        k: (tuple(v) if k in ('obs_shape', 'action_shape') else v)
        for k, v in kw.items()
    })
    assert rebuilt.separate_encoders is True and rebuilt.encoder.shared is False
    assert json.dumps(rebuilt.init_kwargs) == s
    nets = ('encoder', 'actor', 'critic', 'critic_target', 'value_predictor')
    for n in nets:
        getattr(rebuilt, n).load_state_dict(getattr(agent, n).state_dict())  # strict

    obs = np.random.randint(0, 256, (6, 84, 84), dtype=np.uint8)
    state = np.random.randn(S).astype(np.float32)
    agent.train(False)
    rebuilt.train(False)
    assert np.allclose(agent.act(obs, 10**6, True, state),
                       rebuilt.act(obs, 10**6, True, state), atol=1e-6)

    # kwargs saved before this option existed rebuild a shared encoder, which
    # refuses the separate encoder's weights
    old = {k: v for k, v in kw.items() if k != 'separate_encoders'}
    shared = DrMMultiViewAgent(device='cpu', **old)
    assert shared.separate_encoders is False and shared.encoder.shared is True
    try:
        shared.encoder.load_state_dict(agent.encoder.state_dict())
    except RuntimeError:
        pass
    else:
        raise AssertionError('loading separate stacks into a shared encoder must fail')


def test_separate_encoders_frame_stack():
    _seed(31)
    agent = make_agent(n_cams=2, frame_stack=2, separate_encoders=True)
    enc = agent.encoder
    assert enc.view_c == 6 and len(enc.convnets) == 2
    assert all(net[0].in_channels == 6 for net in enc.convnets)
    assert enc.repr_dim == 2 * PER_VIEW

    x = torch.randint(0, 256, (2, 12, 84, 84)).float()
    x1 = x.clone()
    x1[:, 6:] = torch.randint(0, 256, (2, 6, 84, 84)).float()  # camera 1 frames
    with torch.no_grad():
        f, f1 = enc(x), enc(x1)
        for v in range(2):
            exp = enc.convnets[v](x[:, 6 * v:6 * (v + 1)] / 255.0 - 0.5).reshape(2, -1)
            assert torch.allclose(f[:, v * PER_VIEW:(v + 1) * PER_VIEW], exp,
                                  atol=1e-6, rtol=0), v
    assert torch.equal(f[:, :PER_VIEW], f1[:, :PER_VIEW])
    assert not torch.allclose(f[:, PER_VIEW:], f1[:, PER_VIEW:])

    obs = np.random.randint(0, 256, (12, 84, 84), dtype=np.uint8)
    assert agent.act(obs, 0, False, np.zeros(S, np.float32)).shape == (A,)
    _check_metrics(agent.update(fake_iter(12), 1))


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
