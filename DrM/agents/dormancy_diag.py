"""Dormancy diagnostics for DrMMultiViewAgent (drm_mv.py): logging only.

measure() scores one training batch (the agent calls it through its diag_fn hook every diag_every
updates); measure_probe() scores a fixed probe set (no augmentation). Both return one row per
(network, part, layer, tau): {"network", "part", "layer", "tau", "dormant_ratio", "n_units"}, plain
Python types, ratios at full precision (round(ratio * n_units) recovers the count: round, never
truncate, since for unit counts that are not powers of two the product can be off by ~1e-15).

Definitions:
  * unit statistic m_i = mean over the samples (and over H, W for conv channels) of |a_i|, in float32;
    layer mean mu = mean of m_i over the layer's units. A unit is dormant at tau if m_i < tau * mu:
    utils.cal_dormant_ratio's arithmetic exactly (strict <, no division).
  * a = the output of the activation after the layer: the ReLU in the conv stacks and hidden MLP layers,
    the Tanh after the trunk's LayerNorm; the raw Linear output where none follows (the 2nd Linear of
    state_encoder and of fusion). Output layers have no rows; they enter drm_control only.
  * ratio = dormant units / units. Rows other than drm_control: a layer whose units all output 0
    (mu == 0) scores 1.0 (DrM's rule counts 0), a non-finite m_i or mu gives NaN. Pooled rows (layer
    "all" of a part; part "all" = the network) = dormant units / units over their layers, NaN if one is.
  * actor part drm_control (layer "all"): DrM's own number, the one that drives sigma, lambda, the
    perturbation factor and awakening: every nn.Linear of the actor, the trunk Linear before LayerNorm,
    the hidden ones after their in-place ReLU, the output Linear; DrM's rule without the special cases.
    On a training batch at the run's threshold it equals agent.dormant_ratio exactly.
  * critic / critic_target parts q1_path, q2_path (layer "all"): trunk + state_mlp + fusion + that head.
  * encoder: part cam{v} per camera (a shared stack sees camera v at rows v::views of its batch). A
    shared stack with >= 2 cameras also gets part "joint": per physical channel, the mean over cameras
    of the cameras' m. Network row = physical channels: joint (shared; cam0 with one camera), or every
    stack's channels (separate encoders).
  * network rows leave the overlapping parts (drm_control, q1_path, q2_path) out.

Never changes training: everything runs under torch.no_grad(); forward hooks reduce each output at once
(the MLP ReLUs are in-place), keep no tensors, and are removed in a finally block; no augmentation, no
random numbers, no train/eval switching, no global flags, no optimizer access, no parameter or buffer
writes. Autocast only through agent._encode, so the encoder runs with the training's shapes, memory
layout and bf16.
"""
import contextlib
import math

import numpy as np
import torch
import torch.nn as nn

__all__ = ['NETWORKS', 'TRAIN_NETWORKS', 'measure', 'measure_probe']

NETWORKS = ("encoder", "actor", "critic", "critic_target", "value")
TRAIN_NETWORKS = ("encoder", "actor", "critic", "value")
CONV_LAYERS = ("conv1", "conv2", "conv3", "conv4")

# (part, layer, path of the hooked module, its type): the activation after the layer, or the Linear
_BODY = (
    ("trunk", "trunk", ("trunk", 2), nn.Tanh),
    ("state_mlp", "state_mlp.0", ("state_enc", "state_encoder", 1), nn.ReLU),
    ("state_mlp", "state_mlp.1", ("state_enc", "state_encoder", 2), nn.Linear),
    ("fusion", "fusion.0", ("state_enc", "fusion", 1), nn.ReLU),
    ("fusion", "fusion.1", ("state_enc", "fusion", 2), nn.Linear),
)
_HEADS = {
    "actor": (("policy", "policy.0", ("policy", 1), nn.ReLU),
              ("policy", "policy.1", ("policy", 3), nn.ReLU)),
    "critic": (("q1", "q1.0", ("Q1", 1), nn.ReLU), ("q1", "q1.1", ("Q1", 3), nn.ReLU),
               ("q2", "q2.0", ("Q2", 1), nn.ReLU), ("q2", "q2.1", ("Q2", 3), nn.ReLU)),
    "value": (("v", "v.0", ("V", 1), nn.ReLU), ("v", "v.1", ("V", 3), nn.ReLU)),
}
_HEADS["critic_target"] = _HEADS["critic"]
_ATTR = {"actor": "actor", "critic": "critic", "critic_target": "critic_target",
         "value": "value_predictor"}
# drm_control: the statistic cal_dormant_ratio sees for each nn.Linear of the actor. Two of them have no
# row of their own (extra hooks): the trunk Linear before LayerNorm and the output Linear.
_DRM_EXTRA = (("_trunk_linear", ("trunk", 0), nn.Linear), ("_policy_out", ("policy", 4), nn.Linear))
_DRM_CONTROL = ("_trunk_linear", "state_mlp.0", "state_mlp.1", "fusion.0", "fusion.1",
                "policy.0", "policy.1", "_policy_out")


# ---------------------------------------------------------------------- public API
def measure(agent, obs_img, feats, action, obs_sensor, taus, networks=TRAIN_NETWORKS):
    """Rows of one training batch (source "train").

    obs_img: float images in [0, 255], (B, C, 84, 84), as the update encodes them (augmented). Only
    the encoder statistics come from it, through one hooked agent._encode pass (output discarded).
    feats (B, repr_dim): the update's encoder features; action (B, A): the replay action; obs_sensor
    (B, S). The MLPs run on these (actor at std 0, critics at the given action). Single pass: the MLP
    statistics use cal_dormant_ratio's reduction (out.abs().mean(0)), so drm_control is DrM's number
    bit for bit. One device -> host transfer."""
    nets, taus = _networks(networks), _taus(taus)
    with torch.no_grad():
        return _rows(*_training_stats(agent, obs_img, feats, action, obs_sensor, nets), taus)


def measure_probe(agent, probe, taus, networks=NETWORKS, chunk=256):
    """Rows of a fixed probe set (source "probe").

    probe: dict with "observation" (N, C, 84, 84) uint8, "observation_sensor" (N, S) and "action"
    (N, A) float32, numpy arrays or torch tensors; tensors already on agent.device are used as they
    are. Processed in chunks of at most `chunk` samples (the trainer passes its batch size: the encoder
    sees the training shapes and the peak memory stays below an update's). Per chunk, one hooked
    agent._encode pass gives the encoder statistics and the features, then the MLPs run on them; the
    per-unit float32 sums of |a| and sample counts accumulate and the ratios follow the last chunk. A
    single chunk uses measure()'s reduction. One device -> host transfer."""
    nets, taus = _networks(networks), _taus(taus)
    with torch.no_grad():
        return _rows(*_probe_stats(agent, probe, nets, chunk), taus)


# ---------------------------------------------------------------------- arguments
def _networks(networks):
    names = (networks,) if isinstance(networks, str) else tuple(networks)
    if not names or set(names) - set(NETWORKS):
        raise ValueError(f"networks must be a non-empty subset of {NETWORKS}, got {names!r}")
    return tuple(n for n in NETWORKS if n in names)


def _taus(taus):
    values = sorted({float(t) for t in ((taus,) if isinstance(taus, (int, float)) else taus)})
    if not values or not all(0.0 < t < 1.0 for t in values):
        raise ValueError(f"taus must be thresholds in (0, 1), got {taus!r}")
    return tuple(values)


def _probe_arrays(probe):
    obs, sensor, action = (probe[k] for k in ("observation", "observation_sensor", "action"))
    shapes = [tuple(x.shape) for x in (obs, sensor, action)]
    if ([len(s) for s in shapes] != [4, 2, 2]
            or not shapes[0][0] == shapes[1][0] == shapes[2][0] > 0):
        raise ValueError(f"probe arrays of shapes {shapes}; expected (N, C, 84, 84), (N, S) and "
                         "(N, A) with N > 0")
    if str(obs.dtype) not in ("uint8", "torch.uint8"):
        raise ValueError(f"probe observations must be uint8 images, got {obs.dtype}")
    return obs, sensor, action


def _on_device(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device)  # the tensor itself when it is there already
    return torch.as_tensor(np.ascontiguousarray(x), device=device)


# ---------------------------------------------------------------------- statistics
class _Stats:
    """Per-unit statistics m of the hooked layers, by key (network, layer) or ("encoder", cam, layer)."""

    def __init__(self, exact):
        self.exact = exact  # one pass: MLP layers keep cal_dormant_ratio's per-unit mean
        self._mean, self._sum, self._count = {}, {}, {}

    def set_mean(self, key, mean):
        if key in self._mean:
            raise RuntimeError(f"{key} ran twice in one pass")
        self._mean[key] = mean

    def add(self, key, total, count):  # float32 per-unit sums of |a| and their sample count
        if key in self._sum:
            total, count = self._sum[key] + total, self._count[key] + count
        self._sum[key], self._count[key] = total, count

    def get(self, key):
        if key in self._mean:
            return self._mean[key]
        if key not in self._sum:
            raise RuntimeError(f"no statistics for {key}: its layer did not run")
        return self._sum[key] / self._count[key]


def _mlp_hook(stats, key, relu):
    def hook(module, inputs, out):
        if stats.exact:
            stats.set_mean(key, out.float().abs().mean(0))  # cal_dormant_ratio's reduction
        else:  # ReLU outputs: |a| = a, no abs copy
            stats.add(key, (out if relu else out.abs()).sum(0, dtype=torch.float32), out.shape[0])
    return hook


def _conv_hook(stats, layer, cam, views):
    def hook(module, inputs, out):  # ReLU outputs (|a| = a); bf16 outputs are reduced in float32
        if cam is None:  # shared stack: (B * views, C, H, W), camera v = rows v::views
            x = out.unflatten(0, (-1, views))
            total = x.sum(dim=(0, 3, 4), dtype=torch.float32)  # (views, C)
            count = x.shape[0] * x.shape[3] * x.shape[4]
            for v in range(views):
                stats.add(("encoder", f"cam{v}", layer), total[v], count)
        else:  # camera cam's own stack: (B, C, H, W)
            stats.add(("encoder", f"cam{cam}", layer), out.sum(dim=(0, 2, 3), dtype=torch.float32),
                      out.shape[0] * out.shape[2] * out.shape[3])
    return hook


def _module(root, path, kind):
    m = root
    for p in path:
        m = m[p] if isinstance(p, int) else getattr(m, p)
    if not isinstance(m, kind):
        raise RuntimeError(f"{type(root).__name__}.{'.'.join(map(str, path))} is a "
                           f"{type(m).__name__}, not the {kind.__name__} the diagnostics expect")
    return m


def _check_drm_layers(actor):
    """drm_control reuses the row statistics. That is cal_dormant_ratio's definition only when the
    actor's nn.Linear layers are exactly these, the hidden ones followed by in-place ReLUs (which
    overwrite the tensor DrM's hook keeps)."""
    se, fu, po = actor.state_enc.state_encoder, actor.state_enc.fusion, actor.policy
    expected = [actor.trunk[0], se[0], se[2], fu[0], fu[2], po[0], po[2], po[4]]
    found = [m for m in actor.modules() if isinstance(m, (nn.Linear, nn.Conv2d))]
    inplace = all(isinstance(r, nn.ReLU) and r.inplace for r in (se[1], fu[1], po[1], po[3]))
    if len(found) != len(expected) or any(a is not b for a, b in zip(found, expected)) or not inplace:
        raise RuntimeError("the actor's layers are not the ones drm_control reproduces")


def _hook_pairs(agent, nets, stats):
    pairs = []
    if "encoder" in nets:
        enc = agent.encoder
        stacks = [(None, enc.convnet)] if enc.shared else list(enumerate(enc.convnets))
        for cam, stack in stacks:
            mods = list(stack)
            if len(mods) != 8 or not all(isinstance(c, nn.Conv2d) and isinstance(r, nn.ReLU)
                                         for c, r in zip(mods[::2], mods[1::2])):
                raise RuntimeError("the diagnostics expect conv stacks of 4 x (Conv2d, ReLU)")
            pairs += [(relu, _conv_hook(stats, layer, cam, enc.views))
                      for layer, relu in zip(CONV_LAYERS, mods[1::2])]
    for net in nets:
        if net == "encoder":
            continue
        root = getattr(agent, _ATTR[net])
        pairs += [(_module(root, path, kind), _mlp_hook(stats, (net, layer), kind is nn.ReLU))
                  for _, layer, path, kind in _BODY + _HEADS[net]]
        if net == "actor":
            _check_drm_layers(root)
            pairs += [(_module(root, path, kind), _mlp_hook(stats, (net, name), False))
                      for name, path, kind in _DRM_EXTRA]
    return pairs


@contextlib.contextmanager
def _hooked(pairs):
    handles = []
    try:
        for module, fn in pairs:
            handles.append(module.register_forward_hook(fn))
        yield
    finally:  # also when a forward raises
        for handle in handles:
            handle.remove()


def _run_mlps(agent, nets, feats, action, obs_sensor):
    if "actor" in nets:
        agent.actor(feats, 0, obs_sensor)  # std 0, as cal_dormant_ratio(actor, obs, 0, obs_sensor)
    if "critic" in nets:
        agent.critic(feats, action, obs_sensor)
    if "critic_target" in nets:
        agent.critic_target(feats, action, obs_sensor)
    if "value" in nets:
        agent.value_predictor(feats, obs_sensor)


@torch.no_grad()  # also when called directly (the tests do): never an autograd graph
def _training_stats(agent, obs_img, feats, action, obs_sensor, nets):
    """(plan, per-unit statistics) of one training batch: one pass."""
    stats = _Stats(exact=True)
    with _hooked(_hook_pairs(agent, nets, stats)):
        if "encoder" in nets:
            agent._encode(obs_img)  # statistics only: the output is discarded
        _run_mlps(agent, nets, feats, action, obs_sensor)
    return _plan_and_means(agent, nets, stats)


@torch.no_grad()
def _probe_stats(agent, probe, nets, chunk):
    """(plan, per-unit statistics) of a probe, in chunks of at most `chunk` samples."""
    obs, sensor, action = _probe_arrays(probe)
    chunk = int(chunk)
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    starts = range(0, int(obs.shape[0]), chunk)
    stats = _Stats(exact=len(starts) == 1)
    dev = agent.device
    with _hooked(_hook_pairs(agent, nets, stats)):
        for i in starts:
            feats = agent._encode(_on_device(obs[i:i + chunk], dev).float())
            if nets != ("encoder",):
                _run_mlps(agent, nets, feats, _on_device(action[i:i + chunk], dev).float(),
                          _on_device(sensor[i:i + chunk], dev).float())
    return _plan_and_means(agent, nets, stats)


# ---------------------------------------------------------------------- rows
def _encoder_plan(enc):
    parts = [f"cam{v}" for v in range(enc.views)] + (["joint"] if enc.shared and enc.views >= 2 else [])
    plan = []
    for part in parts:
        keys = tuple(("encoder", part, layer) for layer in CONV_LAYERS)
        plan += [("encoder", part, layer, (key,), False) for layer, key in zip(CONV_LAYERS, keys)]
        plan.append(("encoder", part, "all", keys, False))
    if enc.shared:  # physical channels: joint, or cam0's with one camera
        net_keys = tuple(("encoder", parts[-1], layer) for layer in CONV_LAYERS)
    else:  # every stack's channels
        net_keys = tuple(("encoder", f"cam{v}", layer) for v in range(enc.views) for layer in CONV_LAYERS)
    plan.append(("encoder", "all", "all", net_keys, False))
    return plan


def _mlp_plan(net):
    parts = {}
    for part, layer, _, _ in _BODY + _HEADS[net]:
        parts.setdefault(part, []).append((net, layer))
    plan = []
    for part, keys in parts.items():
        plan += [(net, part, key[1], (key,), False) for key in keys]
        plan.append((net, part, "all", tuple(keys), False))
    if net == "actor":  # DrM's own definition and rule
        plan.append((net, "drm_control", "all", tuple((net, k) for k in _DRM_CONTROL), True))
    elif net in ("critic", "critic_target"):
        body = tuple(parts["trunk"] + parts["state_mlp"] + parts["fusion"])
        plan += [(net, f"{q}_path", "all", body + tuple(parts[q]), False) for q in ("q1", "q2")]
    plan.append((net, "all", "all", tuple(k for keys in parts.values() for k in keys), False))
    return plan


def _plan_and_means(agent, nets, stats):
    """plan: [(network, part, layer, keys of the pooled statistics, DrM's rule)] in row order;
    means: key -> per-unit statistic m (float32, on the agent's device)."""
    plan = []
    for net in nets:
        plan += _encoder_plan(agent.encoder) if net == "encoder" else _mlp_plan(net)
    means = {}
    for _, _, _, keys, _ in plan:
        for key in keys:
            if key in means:
                continue
            if key[:2] == ("encoder", "joint"):  # per physical channel: the mean over cameras
                means[key] = torch.stack([stats.get(("encoder", f"cam{v}", key[2]))
                                          for v in range(agent.encoder.views)]).mean(0)
            else:
                means[key] = stats.get(key)
    return plan, means


def _layer_counts(m, taus):
    """int64 [dormant units at each tau..., all finite, mu == 0] of one layer, on m's device. The count
    is cal_dormant_ratio's arithmetic: (m < m.mean() * tau).sum()."""
    mu = m.mean()
    thresholds = torch.stack([mu * tau for tau in taus])
    counts = (m.unsqueeze(0) < thresholds.unsqueeze(1)).sum(1)
    finite = torch.isfinite(m).all() & torch.isfinite(mu)
    return torch.cat([counts, torch.stack([finite, mu == 0]).long()])


def _rows(plan, means, taus):
    keys = list(means)
    packed = torch.stack([_layer_counts(means[k], taus) for k in keys]).tolist()  # one transfer
    layer = {k: (packed[i], means[k].numel()) for i, k in enumerate(keys)}
    nt = len(taus)
    rows = []
    for network, part, name, pooled, drm in plan:
        n_units = sum(layer[k][1] for k in pooled)
        for t, tau in enumerate(taus):
            if drm:  # cal_dormant_ratio: no special cases
                dormant = sum(layer[k][0][t] for k in pooled)
            else:
                dormant = 0
                for k in pooled:
                    counts, units = layer[k]
                    if not counts[nt]:  # a non-finite statistic
                        dormant = math.nan
                        break
                    dormant += units if counts[nt + 1] else counts[t]  # mu == 0: all dormant
            rows.append({"network": network, "part": part, "layer": name, "tau": tau,
                         "dormant_ratio": dormant / n_units, "n_units": n_units})
    return rows
