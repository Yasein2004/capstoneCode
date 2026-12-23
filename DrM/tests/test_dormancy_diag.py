"""CPU tests for DrM/agents/dormancy_diag.py and the diagnostics hooks of drm_mv.py.

Run:  .venv311/Scripts/python.exe -m pytest DrM/tests -q -p no:cacheprovider
  or: .venv311/Scripts/python.exe DrM/tests/test_dormancy_diag.py   (no pytest needed)
"""
import copy
import functools
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]  # f_2
for _p in (str(_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import test_drm_mv as base  # noqa: E402  (its helpers only: no test_* name is imported)
from DrM import utils  # noqa: E402
from DrM.agents import dormancy_diag as dd  # noqa: E402

# at most 2 threads (a training run may share this machine); 1 stays 1 (single-thread runner)
torch.set_num_threads(max(1, min(2, torch.get_num_threads())))

make_agent, fake_iter, _seed = base.make_agent, base.fake_iter, base._seed
A, S = base.A, base.S
TAUS = (0.01, 0.025, 0.05, 0.1)
CONV = ('conv1', 'conv2', 'conv3', 'conv4')
NETS = ('encoder', 'actor', 'critic', 'critic_target', 'value_predictor')
OPTS = ('encoder_opt', 'actor_opt', 'critic_opt', 'predictor_opt')
ROW_KEYS = {'network', 'part', 'layer', 'tau', 'dormant_ratio', 'n_units'}


# ------------------------------------------------------------------------- helpers
def _probe(n=8, n_cams=2, seed=0):
    """A synthetic probe from its own generator (never the global RNG)."""
    rng = np.random.default_rng(seed)
    return {'observation': rng.integers(0, 256, (n, 3 * n_cams, 84, 84), dtype=np.uint8),
            'observation_sensor': rng.standard_normal((n, S), dtype=np.float32),
            'action': rng.uniform(-1, 1, (n, A)).astype(np.float32)}


def _batch(agent, n=8, seed=0):
    """Training-source inputs (obs_img, feats, action, obs_sensor), from their own generator."""
    p = _probe(n, agent.n_cams, seed)
    obs_img = torch.as_tensor(p['observation']).float()
    with torch.no_grad():
        feats = agent._encode(obs_img)
    return obs_img, feats, torch.as_tensor(p['action']), torch.as_tensor(p['observation_sensor'])


def _index(rows):
    """(network, part, layer, tau) -> row; every key exactly once."""
    out = {}
    for r in rows:
        key = (r['network'], r['part'], r['layer'], r['tau'])
        assert key not in out, key
        out[key] = r
    return out


def _ratio(rows, network, part, layer, tau):
    return _index(rows)[(network, part, layer, tau)]['dormant_ratio']


def _expected_units(n_cams=2, shared=True, f=16, h=32):
    """(network, part, layer) -> n_units of every row the design lists (make_agent: f=16, h=32)."""
    out = {}
    for part in [f'cam{v}' for v in range(n_cams)] + (['joint'] if shared and n_cams >= 2 else []):
        out.update({('encoder', part, layer): 32 for layer in CONV})
        out[('encoder', part, 'all')] = 128
    out[('encoder', 'all', 'all')] = 128 if shared else 128 * n_cams  # physical channels
    body = {'trunk': {'trunk': f}, 'state_mlp': {'state_mlp.0': h, 'state_mlp.1': f},
            'fusion': {'fusion.0': h, 'fusion.1': f}}
    heads = {'actor': {'policy': {'policy.0': h, 'policy.1': h}},
             'critic': {'q1': {'q1.0': h, 'q1.1': h}, 'q2': {'q2.0': h, 'q2.1': h}},
             'critic_target': {'q1': {'q1.0': h, 'q1.1': h}, 'q2': {'q2.0': h, 'q2.1': h}},
             'value': {'v': {'v.0': h, 'v.1': h}}}
    for net, head in heads.items():
        parts = {**body, **head}
        for part, layers in parts.items():
            out.update({(net, part, layer): n for layer, n in layers.items()})
            out[(net, part, 'all')] = sum(layers.values())
        out[(net, 'all', 'all')] = sum(sum(layers.values()) for layers in parts.values())
    # every nn.Linear of the actor: trunk (pre-LayerNorm), state_mlp, fusion, 2 hidden, the output
    out[('actor', 'drm_control', 'all')] = f + (h + f) + (h + f) + 2 * h + A
    for net in ('critic', 'critic_target'):
        for q in ('q1', 'q2'):
            out[(net, f'{q}_path', 'all')] = f + (h + f) + (h + f) + 2 * h
    return out


def _same(a, b):
    return (math.isnan(a) and math.isnan(b)) or a == b


def _check_pooling(rows, shared=True):
    """Every pooled row = the dormant units / units of its layers' rows (NaN if one is NaN)."""
    idx = _index(rows)

    def pooled(rs):
        if any(math.isnan(r['dormant_ratio']) for r in rs):
            return math.nan
        return (sum(round(r['dormant_ratio'] * r['n_units']) for r in rs)
                / sum(r['n_units'] for r in rs))

    for tau in sorted({k[3] for k in idx}):
        layers = {}  # (network, part) -> its layer rows (never drm_control / q*_path: "all" only)
        for (net, part, layer, t), r in idx.items():
            if t == tau and layer != 'all':
                layers.setdefault((net, part), []).append(r)
        for (net, part), rs in layers.items():
            assert _same(idx[(net, part, 'all', tau)]['dormant_ratio'], pooled(rs)), (net, part)
        for net in {k[0] for k in layers}:
            parts = [p for (n, p) in layers if n == net]
            if net == 'encoder':
                cams = [p for p in parts if p.startswith('cam')]
                parts = ['joint'] if 'joint' in parts else (cams[:1] if shared else cams)
            r = idx[(net, 'all', 'all', tau)]
            assert r['n_units'] == sum(x['n_units'] for p in parts for x in layers[(net, p)]), net
            assert _same(r['dormant_ratio'], pooled([x for p in parts for x in layers[(net, p)]])), net
            if net in ('critic', 'critic_target'):
                for q in ('q1', 'q2'):
                    rs = [x for p in ('trunk', 'state_mlp', 'fusion', q) for x in layers[(net, p)]]
                    assert _same(idx[(net, f'{q}_path', 'all', tau)]['dormant_ratio'], pooled(rs))


def _hook_count(agent):
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks)
               for n in NETS for m in getattr(agent, n).modules())


def _state(agent):
    """What training depends on: weights, optimizer states, gradients, DrM state, RNG states."""
    return {
        'nets': {n: getattr(agent, n).state_dict() for n in NETS},
        'opts': {o: getattr(agent, o).state_dict() for o in OPTS},
        'grads': {n: [p.grad for p in getattr(agent, n).parameters()] for n in NETS},
        'drm': [agent.dormant_ratio, agent.dormant_ratio_critic, agent.dormant_ratio_predictor,
                agent.awaken_step, agent._num_updates, agent.last_perturb],
        'rng': [torch.get_rng_state(), np.random.get_state(), random.getstate()],
    }


def _assert_same(a, b, path='state'):
    """Bitwise equality of nested tensors / arrays / containers / scalars."""
    if isinstance(a, torch.Tensor):
        assert (isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape
                and torch.equal(a, b)), path
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b), path
    elif isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), path
        for k in a:
            _assert_same(a[k], b[k], f'{path}.{k}')
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_same(x, y, f'{path}[{i}]')
    else:
        assert type(a) is type(b) and a == b, (path, a, b)


class _Unprintable(Exception):
    """A failure whose message cannot be rendered: str() of it raises."""

    def __str__(self):
        raise RuntimeError('the message itself cannot be rendered')


class _BadRepr:
    """An argument that makes a standard exception unprintable too (str(KeyError(x)) is repr(x))."""

    def __repr__(self):
        raise RuntimeError('repr failed')

    __str__ = __repr__


def _train(hooks, n_updates=8):
    """8 updates from seed 40: awakening at step 3 (num_expl_steps=2, target ratio 0.5) and
    perturbations at steps 4 and 8. hooks: None (diagnostics off), 'working', 'raising' or
    'unprintable' (both hooks raise an exception whose message cannot be rendered)."""
    probe = _probe(8)  # its own generator: the global RNG streams stay those of the reference run
    _seed(40)
    random.seed(40)
    agent = make_agent(dormant_perturb_interval=4, num_expl_steps=2, target_dormant_ratio=0.5,
                       dormant_log_every=3)
    log = {'train': [], 'perturb': []}
    if hooks == 'working':
        agent.diag_fn = functools.partial(dd.measure, agent, taus=TAUS)

        def perturb_hook(phase, step):  # a probe in chunks smaller than the probe
            log['perturb'].append((phase, step, dd.measure_probe(agent, probe, TAUS, chunk=3)))
        agent.perturb_hook = perturb_hook
    elif hooks == 'raising':
        def diag_fn(obs_img, obs_fd, action, obs_sensor):  # fails in the actor, after the encoder pass
            return dd.measure(agent, obs_img, obs_fd[:, :-1], action, obs_sensor, TAUS)

        def perturb_hook(phase, step):  # fails in the actor of the first chunk
            bad = dict(probe, observation_sensor=probe['observation_sensor'][:, :-1])
            dd.measure_probe(agent, bad, TAUS, chunk=3)
        agent.diag_fn, agent.perturb_hook = diag_fn, perturb_hook
    elif hooks == 'unprintable':
        def diag_fn(obs_img, obs_fd, action, obs_sensor):
            dd.measure(agent, obs_img, obs_fd, action, obs_sensor, TAUS)
            raise _Unprintable()

        def perturb_hook(phase, step):
            raise KeyError(_BadRepr())
        agent.diag_fn, agent.perturb_hook = diag_fn, perturb_hook
    if hooks:
        agent.diag_every = 2
    it = fake_iter(6)
    metrics = []
    for step in range(1, n_updates + 1):
        metrics.append(agent.update(it, step))
        if agent.last_train_diag is not None:
            log['train'].append((step, agent.last_train_diag))
            agent.last_train_diag = None
    return agent, metrics, log


# ------------------------------------------------------------------------- rows and units
def test_rows_parts_and_units():
    _seed(0)
    agent = make_agent()
    exp = _expected_units()
    for rows, nets, per_tau in ((dd.measure(agent, *_batch(agent), TAUS), dd.TRAIN_NETWORKS, 58),
                                (dd.measure_probe(agent, _probe(), TAUS, chunk=3), dd.NETWORKS, 75)):
        want = {k for k in exp if k[0] in nets}
        assert len(want) == per_tau and len(rows) == per_tau * len(TAUS)
        idx = _index(rows)
        for tau in TAUS:  # exactly the listed rows: no output layer, joint and the paths present
            assert {k[:3] for k in idx if k[3] == tau} == want, tau
        for r in rows:
            assert set(r) == ROW_KEYS
            assert all(type(r[k]) is str for k in ('network', 'part', 'layer'))
            assert type(r['tau']) is float and type(r['dormant_ratio']) is float
            assert type(r['n_units']) is int
            assert r['n_units'] == exp[(r['network'], r['part'], r['layer'])], r
            assert 0.0 <= r['dormant_ratio'] <= 1.0
        _check_pooling(rows)
    # the network rows leave the overlapping parts out
    assert exp[('actor', 'all', 'all')] == 176 and exp[('actor', 'drm_control', 'all')] == 181
    assert exp[('critic', 'all', 'all')] == 240 and exp[('critic', 'q1_path', 'all')] == 176
    assert dd.TRAIN_NETWORKS == ('encoder', 'actor', 'critic', 'value')
    assert dd.NETWORKS == ('encoder', 'actor', 'critic', 'critic_target', 'value')


def test_encoder_parts_separate_stacks_and_camera_counts():
    for kw, n_cams, shared in ((dict(separate_encoders=True), 2, False), (dict(n_cams=1), 1, True),
                               (dict(n_cams=3), 3, True), (dict(n_cams=3, separate_encoders=True), 3, False)):
        _seed(1)
        agent = make_agent(**kw)
        exp = {k: v for k, v in _expected_units(n_cams, shared).items() if k[0] == 'encoder'}
        for rows in (dd.measure_probe(agent, _probe(4, n_cams), TAUS, networks=('encoder',), chunk=3),
                     dd.measure(agent, _batch(agent, 4)[0], None, None, None, TAUS, networks='encoder')):
            assert {(r['network'], r['part'], r['layer']) for r in rows} == set(exp), kw
            assert all(r['n_units'] == exp[(r['network'], r['part'], r['layer'])] for r in rows)
            assert any(r['part'] == 'joint' for r in rows) is (shared and n_cams >= 2)
            _check_pooling(rows, shared)


def test_default_sizes():
    """At the training's sizes (feature_dim 100, hidden_dim 1024; shared, 2 cameras): drm_control has
    4401 units, the actor and q*_path 4396; 58 training and 75 probe rows per tau."""
    _seed(2)
    agent = make_agent(feature_dim=100, hidden_dim=1024)
    exp = _expected_units(f=100, h=1024)
    assert exp[('actor', 'drm_control', 'all')] == 4401
    assert exp[('critic', 'q1_path', 'all')] == exp[('critic_target', 'q2_path', 'all')] == 4396
    assert exp[('actor', 'all', 'all')] == exp[('value', 'all', 'all')] == 4396
    train = dd.measure(agent, *_batch(agent, 2), TAUS)
    probe = dd.measure_probe(agent, _probe(3), TAUS, chunk=2)
    for rows, per_tau in ((train, 58), (probe, 75)):
        assert len(rows) == per_tau * len(TAUS)
        assert all(r['n_units'] == exp[(r['network'], r['part'], r['layer'])] for r in rows)


# ------------------------------------------------------------------------- scoring
def test_dead_units_score_dormant_after_their_activation():
    """(i) units whose pre-activation is always negative are dormant (scored after the ReLU), the
    rest of the layer active."""
    _seed(3)
    agent = make_agent()
    with torch.no_grad():
        b = agent.actor.policy[0].bias
        b[:5] = -1e4  # pre-activation always negative: ReLU output 0
        b[5:] = 1e2  # always positive
    probe = _probe()
    for rows in (dd.measure_probe(agent, probe, TAUS, networks=('actor',), chunk=8),
                 dd.measure_probe(agent, probe, TAUS, networks=('actor',), chunk=3),
                 dd.measure(agent, *_batch(agent), TAUS, networks=('actor',))):
        for tau in TAUS:
            assert _ratio(rows, 'actor', 'policy', 'policy.0', tau) == 5 / 32
    # scored before the ReLU they would be the layer's most active units
    pre = {}

    def grab(module, inputs, out):
        pre['m'] = out.abs().mean(0)  # before the in-place ReLU overwrites it
    handle = agent.actor.policy[0].register_forward_hook(grab)
    try:
        obs_img, feats, action, sensor = _batch(agent)
        with torch.no_grad():
            agent.actor(feats, 0, sensor)
    finally:
        handle.remove()
    assert pre['m'][:5].min() > pre['m'][5:].max()


def test_an_all_zero_layer_scores_one():
    """(ii) every unit of a layer outputs 0 (mu == 0): ratio 1.0, where DrM's rule gives 0."""
    zero = torch.nn.Linear(4, 32)
    with torch.no_grad():
        zero.weight.zero_()
        zero.bias.zero_()
    assert utils.cal_dormant_ratio(zero, torch.ones(3, 4), percentage=0.1) == 0.0  # DrM's rule
    assert dd._layer_counts(torch.zeros(32), TAUS).tolist() == [0] * len(TAUS) + [1, 1]

    _seed(4)
    agent = make_agent()
    with torch.no_grad():
        agent.actor.policy[2].weight.zero_()  # policy.1 = ReLU(0) on every sample
        agent.actor.policy[2].bias.zero_()
    probe = _probe()
    rows = dd.measure_probe(agent, probe, TAUS, networks=('actor',), chunk=8)
    feats, sensor = _batch(agent)[1], torch.as_tensor(probe['observation_sensor'])
    for tau in TAUS:
        assert _ratio(rows, 'actor', 'policy', 'policy.1', tau) == 1.0
        d0 = round(_ratio(rows, 'actor', 'policy', 'policy.0', tau) * 32)
        assert _ratio(rows, 'actor', 'policy', 'all', tau) == (d0 + 32) / 64
        # drm_control keeps DrM's rule: equal to cal_dormant_ratio, which counts none of them
        assert _ratio(rows, 'actor', 'drm_control', 'all', tau) == utils.cal_dormant_ratio(
            agent.actor, feats, 0, sensor, percentage=tau)
    _check_pooling(rows)


def test_a_nan_activation_gives_nan_for_its_layer_and_pooled_rows():
    """(iii) a NaN activation: NaN for its layer and the rows pooling it; the others stay finite."""
    _seed(5)
    agent = make_agent()
    with torch.no_grad():
        agent.actor.policy[2].bias[0] = float('nan')  # policy.1 unit 0 (and the output) NaN
    probe = _probe()
    feats, sensor = _batch(agent)[1], torch.as_tensor(probe['observation_sensor'])
    for chunk in (3, 8):
        rows = dd.measure_probe(agent, probe, TAUS, networks=('actor',), chunk=chunk)
        for tau in TAUS:
            for part, layer in (('policy', 'policy.1'), ('policy', 'all'), ('all', 'all')):
                assert math.isnan(_ratio(rows, 'actor', part, layer, tau)), (part, layer)
            for part, layer in (('trunk', 'trunk'), ('state_mlp', 'all'), ('fusion', 'all'),
                                ('policy', 'policy.0')):
                assert math.isfinite(_ratio(rows, 'actor', part, layer, tau)), (part, layer)
            drm = _ratio(rows, 'actor', 'drm_control', 'all', tau)  # DrM's rule: no NaN
            assert math.isfinite(drm)
            if chunk == 8:  # one chunk: DrM's number exactly
                assert drm == utils.cal_dormant_ratio(agent.actor, feats, 0, sensor, percentage=tau)
        _check_pooling(rows)
    m = torch.tensor([1.0, float('inf'), 2.0])
    assert dd._layer_counts(m, (0.1,)).tolist()[1] == 0  # not finite


def test_conv_statistics_are_per_channel():
    """The encoder statistic of channel c = mean over samples, H and W of its ReLU output, for each
    camera; computed by hand for shared and separate stacks, training and probe sources."""
    for sep in (False, True):
        _seed(6)
        agent = make_agent(separate_encoders=sep)
        probe = _probe(4)
        x = torch.as_tensor(probe['observation']).float()
        _, probe_m = dd._probe_stats(agent, probe, ('encoder',), 3)
        _, train_m = dd._training_stats(agent, x, None, None, None, ('encoder',))
        for v in range(2):
            stack = agent.encoder.convnets[v] if sep else agent.encoder.convnet
            h = x[:, 3 * v:3 * v + 3] / 255.0 - 0.5
            with torch.no_grad():
                for i, layer in enumerate(CONV):
                    h = stack[2 * i + 1](stack[2 * i](h))
                    want = h.abs().mean(dim=(0, 2, 3))
                    for means in (probe_m, train_m):
                        got = means[('encoder', f'cam{v}', layer)]
                        assert got.shape == (32,) and got.dtype == torch.float32
                        assert torch.allclose(got, want, rtol=1e-5, atol=1e-7), (sep, v, layer)


def test_strict_threshold_and_pooled_ratios():
    # a unit exactly at tau * mu is not dormant (strict <, DrM's arithmetic)
    m = torch.tensor([0.5, 1.0, 1.5, 1.0])  # mu = 1.0 exactly
    assert dd._layer_counts(m, (0.5, 0.5000001)).tolist() == [0, 1, 1, 0]
    # the same through the network: policy.1 outputs its bias on every sample, mu = 1.0
    _seed(7)
    agent = make_agent()
    with torch.no_grad():
        agent.actor.policy[2].weight.zero_()
        agent.actor.policy[2].bias.copy_(torch.tensor([0.5] * 8 + [1.0] * 16 + [1.5] * 8))
    for chunk in (8, 3):
        rows = dd.measure_probe(agent, _probe(), (0.5, 0.75), networks=('actor',), chunk=chunk)
        assert _ratio(rows, 'actor', 'policy', 'policy.1', 0.5) == 0.0
        assert _ratio(rows, 'actor', 'policy', 'policy.1', 0.75) == 8 / 32
    # pooled = sum of dormant units / sum of units, on every source and encoder mode
    for sep in (False, True):
        _seed(8)
        agent = make_agent(separate_encoders=sep)
        agent.update(fake_iter(6), 1)
        _check_pooling(dd.measure(agent, *_batch(agent), (0.05, 0.3, 0.6)), not sep)
        _check_pooling(dd.measure_probe(agent, _probe(), (0.05, 0.3, 0.6), chunk=3), not sep)


def test_changing_camera_1_leaves_the_cam0_rows_unchanged():
    for sep in (False, True):
        _seed(9)
        agent = make_agent(separate_encoders=sep)
        p = _probe(4)
        obs = p['observation'].copy()
        obs[:, 3:] = np.random.default_rng(9).integers(0, 256, obs[:, 3:].shape, dtype=np.uint8)
        q = dict(p, observation=obs)
        _, mp = dd._probe_stats(agent, p, ('encoder',), 3)
        _, mq = dd._probe_stats(agent, q, ('encoder',), 3)
        for layer in CONV:
            assert torch.allclose(mp[('encoder', 'cam0', layer)], mq[('encoder', 'cam0', layer)],
                                  rtol=1e-6, atol=0), (sep, layer)
            assert not torch.allclose(mp[('encoder', 'cam1', layer)], mq[('encoder', 'cam1', layer)])
        xp, xq = (torch.as_tensor(o).float() for o in (p['observation'], q['observation']))
        for rp, rq in ((dd.measure_probe(agent, p, TAUS, networks=('encoder',)),
                        dd.measure_probe(agent, q, TAUS, networks=('encoder',))),
                       (dd.measure(agent, xp, None, None, None, TAUS, networks=('encoder',)),
                        dd.measure(agent, xq, None, None, None, TAUS, networks=('encoder',)))):
            cam0 = [r for r in rp if r['part'] == 'cam0']
            assert len(cam0) == 5 * len(TAUS) and cam0 == [r for r in rq if r['part'] == 'cam0']


def test_joint_scores_each_physical_channel_over_both_cameras():
    """cam0 images all 0, cam1 all 255; conv1 channel 0: weights 1, bias -1 (the other channels
    output 1 everywhere). Channel 0 is dormant in cam0, not in cam1 or joint."""
    _seed(10)
    agent = make_agent()  # one shared stack, 2 cameras
    conv1 = agent.encoder.convnet[0]
    with torch.no_grad():
        conv1.weight.zero_()
        conv1.bias.fill_(1.0)
        conv1.weight[0] = 1.0
        conv1.bias[0] = -1.0  # cam0: 27 * (-0.5) - 1 < 0; cam1: 27 * 0.5 - 1 = 12.5
    n = 4
    obs = np.zeros((n, 6, 84, 84), np.uint8)
    obs[:, 3:] = 255
    probe = dict(_probe(n), observation=obs)
    _, m = dd._probe_stats(agent, probe, ('encoder',), n)
    m0, m1, mj = (m[('encoder', part, 'conv1')] for part in ('cam0', 'cam1', 'joint'))
    assert m0[0] == 0 and m1[0] == 12.5 and mj[0] == 6.25
    assert torch.allclose(mj, (m0 + m1) / 2, rtol=1e-6, atol=0)
    rows = dd.measure_probe(agent, probe, TAUS, networks=('encoder',), chunk=n)
    for tau in TAUS:
        for stat, dormant in ((m0, True), (m1, False), (mj, False)):  # channel 0, DrM's rule
            assert bool(stat[0] < stat.mean() * tau) is dormant
        assert _ratio(rows, 'encoder', 'cam0', 'conv1', tau) == 1 / 32  # channel 0 only
        assert _ratio(rows, 'encoder', 'cam1', 'conv1', tau) == 0.0
        assert _ratio(rows, 'encoder', 'joint', 'conv1', tau) == 0.0
        net = _index(rows)[('encoder', 'all', 'all', tau)]
        assert net['n_units'] == 128 and net['dormant_ratio'] == _ratio(rows, 'encoder', 'joint', 'all', tau)


# ------------------------------------------------------------------------- drm_control
def test_drm_control_equals_the_agents_ratio_after_update():
    seen = []
    for seed, thr in ((11, 0.025), (12, 0.1), (13, 0.3)):
        _seed(seed)
        agent = make_agent(dormant_threshold=thr, dormant_log_every=1)
        agent.diag_fn = functools.partial(dd.measure, agent, taus=sorted(set(TAUS) | {thr}))
        agent.diag_every = 1
        it = fake_iter(6)
        for step in range(1, 4):
            agent.update(it, step)
            rows, agent.last_train_diag = agent.last_train_diag, None
            assert rows is not None and agent.diag_error is None
            assert _ratio(rows, 'actor', 'drm_control', 'all', thr) == agent.dormant_ratio, (seed, step)
            seen.append(agent.dormant_ratio)
    assert sum(0.0 < x < 1.0 for x in seen) >= 6  # non-trivial ratios


def test_drm_control_on_a_probe_equals_cal_dormant_ratio():
    taus = (0.01, 0.025, 0.05, 0.1, 0.3, 0.6)
    for sep in (False, True):
        _seed(14)
        agent = make_agent(separate_encoders=sep)
        agent.update(fake_iter(6), 1)  # trained weights
        probe = _probe(8)
        rows = dd.measure_probe(agent, probe, taus, chunk=8)  # one chunk: DrM's reduction
        with torch.no_grad():
            feats = agent._encode(torch.as_tensor(probe['observation']).float())
        sensor = torch.as_tensor(probe['observation_sensor'])
        values = []
        for tau in taus:
            want = utils.cal_dormant_ratio(agent.actor, feats, 0, sensor, percentage=tau)
            assert _ratio(rows, 'actor', 'drm_control', 'all', tau) == want, (sep, tau)
            values.append(want)
        assert len(set(values)) > 1


def test_chunked_probe_matches_a_single_chunk():
    _seed(15)
    agent = make_agent()
    agent.update(fake_iter(6), 1)
    probe = _probe(10)
    plan1, m1 = dd._probe_stats(agent, probe, dd.NETWORKS, 10)
    plan3, m3 = dd._probe_stats(agent, probe, dd.NETWORKS, 3)  # chunks of 3, 3, 3, 1
    assert plan1 == plan3 and list(m1) == list(m3)
    for k in m1:  # the MLP outputs of a 3- and a 10-sample matmul differ in the last float32 bits (the
        # BLAS kernel path decides how much); in near-dead units (m ~ 0.01 mu) that is above rtol, so the
        # absolute part is scaled to the layer mean. 1e-5 * mu: worst case 0.1 of it over seeds 0-59 (1 or 2
        # threads), while a dropped, miscounted or overwritten chunk exceeds it 1e4-fold
        assert torch.allclose(m3[k], m1[k], rtol=1e-5, atol=1e-5 * float(m1[k].mean())), k
    rows1 = dd.measure_probe(agent, probe, TAUS, chunk=10)
    rows3 = dd.measure_probe(agent, probe, TAUS, chunk=3)
    assert rows1 == rows3 and rows1 == dd.measure_probe(agent, probe, TAUS)  # default chunk 256
    # torch tensors on the device: used as they are, same rows
    tp = {k: torch.as_tensor(v) for k, v in probe.items()}
    assert dd._on_device(tp['observation'], agent.device) is tp['observation']
    assert dd.measure_probe(agent, tp, TAUS, chunk=3) == rows3


def test_encoder_rows_identical_before_and_after_a_perturbation():
    """utils.perturb changes only nn.Linear weights: the encoder rows do not move."""
    _seed(16)
    agent = make_agent()
    agent.update(fake_iter(6), 1)
    probe = _probe(6)
    before = dd.measure_probe(agent, probe, TAUS, chunk=4)
    _, mb = dd._probe_stats(agent, probe, dd.NETWORKS, 4)
    agent.perturb(10)
    after = dd.measure_probe(agent, probe, TAUS, chunk=4)
    _, ma = dd._probe_stats(agent, probe, dd.NETWORKS, 4)
    enc_b, enc_a = ([r for r in rows if r['network'] == 'encoder'] for rows in (before, after))
    assert len(enc_b) == 16 * len(TAUS) and enc_b == enc_a
    assert all(torch.equal(mb[k], ma[k]) for k in mb if k[0] == 'encoder')
    assert not torch.equal(mb[('actor', 'trunk')], ma[('actor', 'trunk')])  # the Linears moved


# ------------------------------------------------------------------------- training unchanged
def test_training_is_bit_identical_with_diagnostics():
    ref, ref_metrics, _ = _train(None)
    ref_state = _state(ref)
    assert ref.awaken_step == 3 and ref.last_perturb['step'] == 8  # awakening and 2 perturbations
    agent, metrics, log = _train('working')
    _assert_same(_state(agent), ref_state)
    assert metrics == ref_metrics
    assert agent.diag_error is None and agent.diag_fn is not None and agent.perturb_hook is not None
    assert [s for s, _ in log['train']] == [1, 3, 5, 7]  # every 2nd update, from the first
    assert all(len(rows) == 58 * len(TAUS) for _, rows in log['train'])
    assert [(p, s) for p, s, _ in log['perturb']] == [('pre', 4), ('post', 4), ('pre', 8), ('post', 8)]
    assert all(len(rows) == 75 * len(TAUS) for _, _, rows in log['perturb'])
    assert _hook_count(agent) == 0


def test_training_is_bit_identical_when_the_diagnostics_raise():
    ref, ref_metrics, _ = _train(None)
    ref_state = _state(ref)
    agent, metrics, log = _train('raising')
    _assert_same(_state(agent), ref_state)
    assert metrics == ref_metrics
    assert agent.diag_fn is None and agent.perturb_hook is None
    assert isinstance(agent.diag_error, str)
    assert agent.diag_error.startswith('perturb_hook: RuntimeError: '), agent.diag_error
    assert log['train'] == [] and agent.last_train_diag is None
    assert _hook_count(agent) == 0


def test_call_diag_switches_off_a_failing_hook():
    agent = make_agent()
    agent.diag_fn = lambda x: (x + 1, torch.is_grad_enabled())
    assert agent._call_diag('diag_fn', 1) == (2, False) and agent.diag_error is None

    def boom(*args):
        raise ValueError('bad value')
    agent.diag_fn = boom
    assert agent._call_diag('diag_fn', 1) is None
    assert agent.diag_fn is None and agent.diag_error == 'diag_fn: ValueError: bad value'

    def interrupt(*args):
        raise KeyboardInterrupt
    agent.perturb_hook = interrupt  # Ctrl+C still stops training (and saves)
    try:
        agent._call_diag('perturb_hook', 'pre', 1)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError('KeyboardInterrupt must propagate')
    assert agent.perturb_hook is interrupt and agent.diag_error == 'diag_fn: ValueError: bad value'


def test_a_failure_whose_message_cannot_be_rendered_is_switched_off_too():
    """Rendering the message runs the exception's own code (str()); when that raises, the hook is still
    switched off, diag_error is still a string (the type only) and nothing escapes _call_diag."""
    agent = make_agent()
    for exc, name in ((_Unprintable(), '_Unprintable'), (KeyError(_BadRepr()), 'KeyError'),
                      (ValueError(_BadRepr()), 'ValueError')):
        def boom(*args, exc=exc):
            raise exc
        agent.diag_fn = boom
        assert agent._call_diag('diag_fn', 1) is None
        assert agent.diag_fn is None and agent.diag_error == f'diag_fn: {name}', agent.diag_error


def test_training_is_bit_identical_when_a_failure_message_cannot_be_rendered():
    """diag_fn (after a complete measurement) and the perturbation hook raise exceptions whose str()
    raises: update() still completes every gradient step exactly as without the diagnostics."""
    ref, ref_metrics, _ = _train(None)
    ref_state = _state(ref)
    agent, metrics, log = _train('unprintable')
    _assert_same(_state(agent), ref_state)
    assert metrics == ref_metrics and agent._num_updates == 8
    assert agent.diag_fn is None and agent.perturb_hook is None
    assert agent.diag_error == 'perturb_hook: KeyError'  # the latest failure: the hook at step 4
    assert log['train'] == [] and agent.last_train_diag is None
    assert _hook_count(agent) == 0


def test_runtime_attributes_off_by_default_and_not_constructor_arguments():
    _seed(17)
    agent = make_agent()
    names = ('diag_fn', 'diag_every', 'last_train_diag', 'perturb_hook', 'last_perturb', 'diag_error')
    assert [getattr(agent, n) for n in names] == [None, 0, None, None, None, None]
    assert not set(names) & set(agent.init_kwargs)
    calls = []

    def diag_fn(*args):
        calls.append((args, torch.is_grad_enabled()))
        return 'rows'
    agent.diag_fn = diag_fn
    it = fake_iter(6)
    agent.update(it, 1)  # diag_every = 0: never called
    assert calls == [] and agent.last_train_diag is None
    agent.diag_every = 2
    for step in (2, 3, 4):  # _num_updates 1, 2, 3: called at 2
        agent.update(it, step)
    assert len(calls) == 1 and agent.last_train_diag == 'rows'
    (obs_img, obs_fd, action, obs_sensor), grad = calls[0]
    assert not grad
    assert obs_img.dtype == torch.float32 and obs_img.shape == (base.B, 6, 84, 84)
    assert obs_fd.shape == (base.B, agent.encoder.repr_dim) and not obs_fd.requires_grad
    assert action.shape == (base.B, A) and obs_sensor.shape == (base.B, S)


def test_last_perturb_and_the_perturb_hook_phases():
    _seed(18)
    agent = make_agent(dormant_perturb_interval=3)
    assert agent.last_perturb is None
    seen = []

    def hook(phase, step):
        seen.append((phase, step, copy.deepcopy(agent.last_perturb),
                     agent.actor.trunk[0].weight.clone(), torch.is_grad_enabled()))
    agent.perturb_hook = hook
    it = fake_iter(6)
    agent.update(it, 1)
    agent.update(it, 2)
    assert seen == [] and agent.last_perturb is None
    beta, factor = agent.dormant_ratio, agent.perturb_factor(3)  # the previous update's ratio
    w = agent.actor.trunk[0].weight.clone()
    agent.update(it, 3)
    assert agent.last_perturb == {'step': 3, 'factor': factor, 'beta': beta}
    assert [type(agent.last_perturb[k]) for k in ('step', 'factor', 'beta')] == [int, float, float]
    assert factor == min(max(0.2, 1 - 2 * beta), 0.9)
    assert [(p, s) for p, s, *_ in seen] == [('pre', 3), ('post', 3)]
    (_, _, lp_pre, w_pre, g_pre), (_, _, lp_post, w_post, g_post) = seen
    assert lp_pre is None and lp_post == agent.last_perturb
    assert torch.equal(w_pre, w) and not torch.equal(w_post, w)  # before / after the perturbation
    assert not g_pre and not g_post and agent.diag_error is None
    agent.perturb(np.int64(7))  # a direct call records it too
    assert agent.last_perturb['step'] == 7 and type(agent.last_perturb['step']) is int


def test_hooks_are_removed_even_if_a_forward_raises():
    _seed(19)
    agent = make_agent()
    obs_img, feats, action, sensor = _batch(agent)
    probe = _probe()
    failing = (
        lambda: dd.measure(agent, obs_img[:, :3], feats, action, sensor, TAUS),  # encoder
        lambda: dd.measure(agent, obs_img, feats[:, :-1], action, sensor, TAUS),  # actor
        lambda: dd.measure(agent, obs_img, feats, action[:, :-1], sensor, TAUS),  # critic
        lambda: dd.measure_probe(agent, dict(probe, observation_sensor=probe['observation_sensor'][:, :-1]),
                                 TAUS, chunk=3),
    )
    for fn in failing:
        try:
            fn()
        except RuntimeError:
            pass
        else:
            raise AssertionError('expected a RuntimeError')
        assert _hook_count(agent) == 0
    real = dd._Stats.add

    def broken(self, *args):  # a diagnostics hook that raises inside the encoder's forward
        raise RuntimeError('broken statistic')
    dd._Stats.add = broken
    try:
        dd.measure_probe(agent, probe, TAUS, chunk=3)
    except RuntimeError:
        pass
    else:
        raise AssertionError('expected a RuntimeError')
    finally:
        dd._Stats.add = real
    assert _hook_count(agent) == 0
    assert len(dd.measure(agent, obs_img, feats, action, sensor, TAUS)) == 58 * len(TAUS)


def test_measuring_writes_nothing_and_draws_no_random_numbers():
    _seed(20)
    agent = make_agent()
    obs_img, feats, action, sensor = _batch(agent)
    probe = _probe()

    def snapshot():
        return [{n: copy.deepcopy(getattr(agent, n).state_dict()) for n in NETS},
                {o: copy.deepcopy(getattr(agent, o).state_dict()) for o in OPTS},
                {n: [None if p.grad is None else p.grad.clone() for p in getattr(agent, n).parameters()]
                 for n in NETS},
                [m.training for n in NETS for m in getattr(agent, n).modules()],
                [torch.get_rng_state(), np.random.get_state(), random.getstate()],
                torch.is_grad_enabled(), _hook_count(agent)]

    for trained, mode in ((False, True), (True, True), (True, False)):
        if trained and not agent.encoder_opt.state:
            agent.update(fake_iter(6), 1)  # gradients and Adam state exist from here on
        agent.train(mode)
        before = snapshot()
        dd.measure(agent, obs_img, feats, action, sensor, TAUS)
        dd.measure_probe(agent, probe, TAUS, chunk=3)
        dd.measure_probe(agent, probe, TAUS, chunk=8)
        _assert_same(snapshot(), before)
        if not trained:  # no .grad created
            assert all(p.grad is None for n in NETS for p in getattr(agent, n).parameters())


def test_argument_checks_and_order():
    _seed(21)
    agent = make_agent()
    probe = _probe(4)
    bad_calls = (
        dict(networks=('actor', 'bogus')), dict(networks=()), dict(chunk=0),
        dict(taus=()), dict(taus=(0.0,)), dict(taus=(1.0,)), dict(taus=(0.1, 1.5)),
        dict(probe=dict(probe, observation=probe['observation'].astype(np.float32))),
        dict(probe=dict(probe, action=probe['action'][:3])),
        dict(probe=dict(probe, observation_sensor=probe['observation_sensor'][:, 0])),
    )
    for kwargs in bad_calls:
        call = dict(probe=probe, taus=TAUS)
        call.update(kwargs)
        try:
            dd.measure_probe(agent, call.pop('probe'), call.pop('taus'), **call)
        except ValueError:
            continue
        raise AssertionError(f'{kwargs} must raise ValueError')
    # networks in NETWORKS order; taus sorted, without duplicates; a single tau
    rows = dd.measure_probe(agent, probe, (0.1, 0.01, 0.1), networks=('value', 'actor'))
    assert [r['network'] for r in rows] == sorted((r['network'] for r in rows), key=dd.NETWORKS.index)
    assert sorted({r['tau'] for r in rows}) == [0.01, 0.1]
    assert {r['tau'] for r in dd.measure_probe(agent, probe, 0.05, networks='value')} == {0.05}


# ------------------------------------------------------------------------- where each row is hooked
_NET_ATTR = {'actor': 'actor', 'critic': 'critic', 'critic_target': 'critic_target', 'value': 'value_predictor'}
# every hidden ReLU row: (path of the Linear before the ReLU, part, layer)
_BODY_RELU_ROWS = ((('state_enc', 'state_encoder', 0), 'state_mlp', 'state_mlp.0'),
                   (('state_enc', 'fusion', 0), 'fusion', 'fusion.0'))
_HEAD_RELU_ROWS = {'actor': ((('policy', 0), 'policy', 'policy.0'), (('policy', 2), 'policy', 'policy.1')),
                   'critic': ((('Q1', 0), 'q1', 'q1.0'), (('Q1', 2), 'q1', 'q1.1'),
                              (('Q2', 0), 'q2', 'q2.0'), (('Q2', 2), 'q2', 'q2.1')),
                   'value': ((('V', 0), 'v', 'v.0'), (('V', 2), 'v', 'v.1'))}
_HEAD_RELU_ROWS['critic_target'] = _HEAD_RELU_ROWS['critic']


def _submodule(root, path):
    for p in path:
        root = root[p] if isinstance(p, int) else getattr(root, p)
    return root


def test_every_hidden_relu_row_is_scored_after_its_relu():
    """(i) for every hidden ReLU row of every network, not only the actor's policy.0: 5 units whose
    pre-activation is always -1e4 are dormant after the ReLU (5/32 at every tau); scored before it
    they would be the layer's most active units."""
    for net in ('actor', 'critic', 'critic_target', 'value'):
        for path, part, layer in _BODY_RELU_ROWS + _HEAD_RELU_ROWS[net]:
            _seed(40)
            agent = make_agent()
            with torch.no_grad():
                b = _submodule(getattr(agent, _NET_ATTR[net]), path).bias
                b[:5] = -1e4
                b[5:] = 1e2
            sources = [dd.measure_probe(agent, _probe(), TAUS, networks=(net,), chunk=8),
                       dd.measure_probe(agent, _probe(), TAUS, networks=(net,), chunk=3)]
            if net in dd.TRAIN_NETWORKS:
                sources.append(dd.measure(agent, *_batch(agent), TAUS, networks=(net,)))
            for rows in sources:
                for tau in TAUS:
                    assert _ratio(rows, net, part, layer, tau) == 5 / 32, (net, layer, tau)


def test_the_trunk_row_is_scored_after_the_tanh():
    """The trunk row is the Tanh after the LayerNorm. LayerNorm weight 0, bias [0.5] * 8 + [20] * 8
    (f = 16): after the Tanh the unit means are tanh(0.5) = 0.46 and 1.0, none dormant at tau 0.05 or
    0.1; before it (0.5 and 20, mu 10.25) the first 8 would be (0.5 < 0.05 * 10.25)."""
    for net in ('actor', 'critic', 'critic_target', 'value'):
        _seed(41)
        agent = make_agent()
        ln = getattr(agent, _NET_ATTR[net]).trunk[1]
        assert isinstance(ln, torch.nn.LayerNorm)
        with torch.no_grad():
            ln.weight.zero_()
            ln.bias.copy_(torch.tensor([0.5] * 8 + [20.0] * 8))
        for rows in (dd.measure_probe(agent, _probe(), TAUS, networks=(net,), chunk=3),
                     dd.measure_probe(agent, _probe(), TAUS, networks=(net,), chunk=8)):
            for tau in (0.05, 0.1):
                assert _ratio(rows, net, 'trunk', 'trunk', tau) == 0.0, (net, tau)


def test_diag_fn_gets_the_augmented_images_the_update_encodes():
    """The training source's encoder statistics come from the update's own augmented obs_img."""
    _seed(43)
    agent = make_agent()
    augmented, seen = [], []
    real_aug = agent._aug

    def aug(x):
        y = real_aug(x)
        augmented.append(y.clone())
        return y
    agent._aug = aug
    agent.diag_fn = lambda obs_img, *rest: seen.append(obs_img.clone())
    agent.diag_every = 1
    agent.update(fake_iter(6), 1)
    assert len(augmented) == 2 and len(seen) == 1  # obs, then next_obs
    assert torch.equal(seen[0], augmented[0])


def test_bf16_conv_outputs_are_reduced_in_float32():
    """On the GPU the encoder runs under bf16 autocast, so the conv hooks see bf16 ReLU outputs: their
    per-channel sums are taken in float32 (a bf16 sum keeps 8 bits). CPU check of both hook branches,
    on bf16 values from a private generator (never the global RNG)."""
    g = torch.Generator().manual_seed(0)
    out = (torch.rand(2 * 4, 32, 9, 9, generator=g) * 3).to(torch.bfloat16)  # 4 samples x 2 cameras, interleaved
    stats = dd._Stats(exact=False)
    dd._conv_hook(stats, 'conv1', None, 2)(None, None, out)  # the shared stack
    want = out.float().unflatten(0, (-1, 2)).sum(dim=(0, 3, 4)) / (4 * 81)
    for v in range(2):
        got = stats.get(('encoder', f'cam{v}', 'conv1'))
        assert got.dtype == torch.float32 and torch.allclose(got, want[v], rtol=1e-6, atol=0), v
    stats = dd._Stats(exact=False)
    dd._conv_hook(stats, 'conv1', 1, 2)(None, None, out[:4])  # camera 1's own stack (separate encoders)
    got = stats.get(('encoder', 'cam1', 'conv1'))
    assert got.dtype == torch.float32
    assert torch.allclose(got, out[:4].float().sum(dim=(0, 2, 3)) / (4 * 81), rtol=1e-6, atol=0)


def test_the_probe_is_encoded_in_chunks_of_at_most_chunk():
    """measure_probe really splits the probe (the trainer's peak-memory and training-shape bound)."""
    _seed(42)
    agent = make_agent()
    sizes = []
    real = agent._encode

    def spy(img):
        sizes.append(int(img.shape[0]))
        return real(img)
    agent._encode = spy
    dd.measure_probe(agent, _probe(10), TAUS, chunk=3)
    assert sizes == [3, 3, 3, 1]
    sizes.clear()
    dd.measure_probe(agent, _probe(10), TAUS)  # default chunk 256: one pass
    assert sizes == [10]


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
