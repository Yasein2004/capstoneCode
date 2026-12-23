"""DrM agent with several wrist cameras plus a proprioceptive state vector.

Started from a copy of ``drm.py``. The image + state fusion follows the
upstream ``drm_adroit.py`` agent (``StateEncoder``, with ``obs_sensor`` passed
to the actor, critic and value predictor).

Image encoder: drm.py's conv stack, always run once per camera (each run sees
only that camera's channels). By default one stack is shared by all cameras;
with ``separate_encoders=True`` (n_cams >= 2) each camera has its own
independent stack. With one camera it is exactly drm.py's Encoder. See
``MultiViewEncoder``.

Observation contract (shared with the training code):
  * obs:        uint8 (C, 84, 84), C = 3 * n_cams * frame_stack. Cameras are
                concatenated camera-major on the channel axis:
                [cam0 RGB x frame_stack (oldest -> newest) | cam1 ... ].
  * obs_sensor: float32 (state_dim,)
  * replay batch: (obs, action, reward, discount, next_obs, obs_sensor,
                   next_obs_sensor)
"""
import math
import numbers
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[2]  # f_2
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from DrM import utils  # noqa: E402  (never a bare "import utils": a PyPI package shadows it)

__all__ = [
    'RandomShiftsAug', 'MultiViewEncoder', 'StateEncoder', 'Actor', 'Critic',
    'VNetwork', 'DrMMultiViewAgent', 'stack_frames'
]

IMG_SIZE = 84
CONV_OUT_DIM = 32 * 35 * 35  # conv-stack output per view on an 84x84 input


def stack_frames(frames, n_cams):
    """Stack k observations of shape (n_cams*3, H, W), oldest first, into one
    (n_cams*k*3, H, W) array laid out camera-major (each camera's frames are
    contiguous, oldest -> newest). Not used by default (frame_stack=1)."""
    if len(frames) == 1:
        return np.ascontiguousarray(frames[0])
    f = np.stack(frames)
    k, c, h, w = f.shape
    return np.ascontiguousarray(
        f.reshape(k, n_cams, c // n_cams, h, w).transpose(1, 0, 2, 3, 4)).reshape(-1, h, w)


class RandomShiftsAug(nn.Module):
    """Random shift (pad + random crop via grid_sample), one shift per sample.
    Copied unchanged from drm.py."""

    def __init__(self, pad):
        super().__init__()
        self.pad = pad

    def forward(self, x):
        n, c, h, w = x.size()
        assert h == w
        padding = tuple([self.pad] * 4)
        x = F.pad(x, padding, 'replicate')
        eps = 1.0 / (h + 2 * self.pad)
        arange = torch.linspace(-1.0 + eps,
                                1.0 - eps,
                                h + 2 * self.pad,
                                device=x.device,
                                dtype=x.dtype)[:h]
        arange = arange.unsqueeze(0).repeat(h, 1).unsqueeze(2)
        base_grid = torch.cat([arange, arange.transpose(1, 0)], dim=2)
        base_grid = base_grid.unsqueeze(0).repeat(n, 1, 1, 1)

        shift = torch.randint(0,
                              2 * self.pad + 1,
                              size=(n, 1, 1, 2),
                              device=x.device,
                              dtype=x.dtype)
        shift *= 2.0 / (h + 2 * self.pad)

        grid = base_grid + shift
        return F.grid_sample(x,
                             grid,
                             padding_mode='zeros',
                             align_corners=False)


def _conv_stack(in_channels):
    """drm.py's conv stack: (N, in_channels, 84, 84) -> (N, 32, 35, 35)."""
    return nn.Sequential(nn.Conv2d(in_channels, 32, 3, stride=2),
                         nn.ReLU(), nn.Conv2d(32, 32, 3, stride=1),
                         nn.ReLU(), nn.Conv2d(32, 32, 3, stride=1),
                         nn.ReLU(), nn.Conv2d(32, 32, 3, stride=1),
                         nn.ReLU())


class MultiViewEncoder(nn.Module):
    """drm.py's conv encoder applied to each camera.

    ``views`` is the number of cameras. The C input channels are split into
    ``views`` equal groups, one per camera (camera-major layout: a camera's
    3 * frame_stack channels), and the per-camera features are concatenated in
    camera order. A conv stack never sees more than one camera's channels:
      * shared=True (default): every camera goes through the same conv stack
        ``self.convnet``. With one camera (views=1) this is exactly drm.py's
        Encoder (same state_dict keys and shapes).
      * shared=False: one conv stack per camera, ``self.convnets[v]``
        (views >= 2, each initialised independently); camera v only goes
        through stack v. Same output layout as shared=True, so with every
        stack holding the shared stack's weights both modes give the same
        features."""

    def __init__(self, obs_shape, views=1, shared=True):
        super().__init__()
        assert len(obs_shape) == 3
        c, h, w = (int(x) for x in obs_shape)
        assert h == w == IMG_SIZE, f'expected {IMG_SIZE}x{IMG_SIZE} images, got {h}x{w}'
        assert views >= 1 and c % views == 0, f'{c} channels cannot be split into {views} views'
        self.views = int(views)
        self.view_c = c // self.views
        self.repr_dim = self.views * CONV_OUT_DIM
        self.shared = bool(shared)

        if self.shared:
            self.convnet = _conv_stack(self.view_c)
        else:
            assert self.views >= 2, \
                f'one conv stack per view (shared=False) needs views >= 2, got {self.views}'
            self.convnets = nn.ModuleList(
                [_conv_stack(self.view_c) for _ in range(self.views)])

        self.apply(utils.weight_init)

    def forward(self, obs):
        # obs: float in [0, 255], (B, C, 84, 84)
        b = obs.shape[0]
        if not self.shared:
            x = obs.reshape(b, self.views, self.view_c, IMG_SIZE, IMG_SIZE) / 255.0 - 0.5
            hs = []
            for v, convnet in enumerate(self.convnets):
                xv = x[:, v]  # camera v's channels [v*view_c, (v+1)*view_c)
                if xv.is_cuda:
                    xv = xv.contiguous(memory_format=torch.channels_last)  # as below
                hs.append(convnet(xv).reshape(b, -1))
            return torch.cat(hs, dim=1)  # camera-major features
        x = obs.reshape(b * self.views, self.view_c, IMG_SIZE, IMG_SIZE) / 255.0 - 0.5
        if x.is_cuda:
            # NHWC input lets cuDNN pick faster kernels (about 10-15% per update
            # on an RTX 3050). Only the activation layout changes: the weights
            # stay contiguous and the reshape below returns the usual NCHW-
            # flattened feature order.
            x = x.contiguous(memory_format=torch.channels_last)
        h = self.convnet(x)
        return h.reshape(b, -1)  # camera-major features


class StateEncoder(nn.Module):
    """Copied from drm_adroit.py: fusion(h + state_encoder(state))."""

    def __init__(self, state_dim, hidden_dim, feature_dim):
        super().__init__()
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feature_dim),
        )

        self.fusion = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(self, h, state):
        state_en = self.state_encoder(state)
        h = h + state_en
        return self.fusion(h)


class Actor(nn.Module):
    def __init__(self, repr_dim, action_shape, feature_dim, hidden_dim, state_dim):
        super().__init__()

        self.trunk = nn.Sequential(nn.Linear(repr_dim, feature_dim),
                                   nn.LayerNorm(feature_dim), nn.Tanh())
        self.state_enc = StateEncoder(state_dim, hidden_dim, feature_dim)

        self.policy = nn.Sequential(nn.Linear(feature_dim, hidden_dim),
                                    nn.ReLU(inplace=True),
                                    nn.Linear(hidden_dim, hidden_dim),
                                    nn.ReLU(inplace=True),
                                    nn.Linear(hidden_dim, action_shape[0]))

        self.apply(utils.weight_init)

    def forward(self, obs, std, obs_sensor):
        h = self.trunk(obs)
        h = self.state_enc(h, obs_sensor)

        mu = self.policy(h)
        mu = torch.tanh(mu)
        std = torch.ones_like(mu) * std

        dist = utils.TruncatedNormal(mu, std)
        return dist


class Critic(nn.Module):
    def __init__(self, repr_dim, action_shape, feature_dim, hidden_dim, state_dim):
        super().__init__()

        self.trunk = nn.Sequential(nn.Linear(repr_dim, feature_dim),
                                   nn.LayerNorm(feature_dim), nn.Tanh())
        self.state_enc = StateEncoder(state_dim, hidden_dim, feature_dim)

        self.Q1 = nn.Sequential(
            nn.Linear(feature_dim + action_shape[0], hidden_dim),
            nn.ReLU(inplace=True), nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True), nn.Linear(hidden_dim, 1))

        self.Q2 = nn.Sequential(
            nn.Linear(feature_dim + action_shape[0], hidden_dim),
            nn.ReLU(inplace=True), nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True), nn.Linear(hidden_dim, 1))

        self.apply(utils.weight_init)

    def forward(self, obs, action, obs_sensor):
        h = self.trunk(obs)
        h = self.state_enc(h, obs_sensor)

        h_action = torch.cat([h, action], dim=-1)
        q1 = self.Q1(h_action)
        q2 = self.Q2(h_action)

        return q1, q2


class VNetwork(nn.Module):
    def __init__(self, repr_dim, feature_dim, hidden_dim, state_dim):
        super().__init__()

        self.trunk = nn.Sequential(nn.Linear(repr_dim, feature_dim),
                                   nn.LayerNorm(feature_dim), nn.Tanh())
        self.state_enc = StateEncoder(state_dim, hidden_dim, feature_dim)

        self.V = nn.Sequential(nn.Linear(feature_dim, hidden_dim),
                               nn.ReLU(inplace=True),
                               nn.Linear(hidden_dim, hidden_dim),
                               nn.ReLU(inplace=True), nn.Linear(hidden_dim, 1))

        self.apply(utils.weight_init)

    def forward(self, obs, obs_sensor):
        h = self.trunk(obs)
        h = self.state_enc(h, obs_sensor)
        v = self.V(h)
        return v


def _plain(v):
    """Convert a constructor argument to plain JSON-serialisable Python types
    (tuples / lists / ListConfig -> list, numpy scalars -> int / float)."""
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, numbers.Integral):
        return int(v)
    if isinstance(v, numbers.Real):
        return float(v)
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if hasattr(v, '__iter__') and not isinstance(v, (bytes, bytearray)):
        return [_plain(x) for x in v]
    raise TypeError(f'constructor argument {v!r} of type {type(v).__name__} '
                    'is not JSON-serialisable')


_METRIC_KEYS = (
    'batch_reward', 'actor_dormant_ratio', 'critic_dormant_ratio',
    'predictor_dormant_ratio', 'predictor_loss', 'critic_target_q',
    'critic_q1', 'critic_q2', 'critic_loss', 'actor_loss', 'actor_logprob',
    'actor_ent', 'actor_std', 'lambda', 'awaken_step')


class DrMMultiViewAgent:
    def __init__(self, obs_shape, action_shape, device, lr, feature_dim,
                 hidden_dim, critic_target_tau, dormant_threshold,
                 target_dormant_ratio, dormant_temp, target_lambda,
                 lambda_temp, dormant_perturb_interval, min_perturb_factor,
                 max_perturb_factor, perturb_rate, num_expl_steps, stddev_type,
                 stddev_schedule, stddev_clip, expectile, use_tb, n_cams,
                 state_dim, use_bf16=False, dormant_log_every=1000,
                 separate_encoders=False):
        obs_shape = tuple(int(x) for x in obs_shape)
        action_shape = tuple(int(x) for x in action_shape)
        n_cams = int(n_cams)
        state_dim = int(state_dim)
        separate_encoders = bool(separate_encoders)
        assert len(obs_shape) == 3 and obs_shape[1] == obs_shape[2] == IMG_SIZE, obs_shape
        assert n_cams >= 1 and obs_shape[0] % n_cams == 0, \
            f'{obs_shape[0]} channels cannot be split over {n_cams} cameras'
        # separate_encoders: one conv stack per camera instead of one shared
        # by all cameras, so it needs several cameras
        assert not separate_encoders or n_cams >= 2, \
            f'separate_encoders needs n_cams >= 2, got n_cams={n_cams}'

        # everything except device, as plain Python types (for checkpoints)
        self.init_kwargs = _plain(dict(
            obs_shape=list(obs_shape), action_shape=list(action_shape), lr=lr,
            feature_dim=feature_dim, hidden_dim=hidden_dim,
            critic_target_tau=critic_target_tau,
            dormant_threshold=dormant_threshold,
            target_dormant_ratio=target_dormant_ratio,
            dormant_temp=dormant_temp, target_lambda=target_lambda,
            lambda_temp=lambda_temp,
            dormant_perturb_interval=dormant_perturb_interval,
            min_perturb_factor=min_perturb_factor,
            max_perturb_factor=max_perturb_factor, perturb_rate=perturb_rate,
            num_expl_steps=num_expl_steps, stddev_type=stddev_type,
            stddev_schedule=stddev_schedule, stddev_clip=stddev_clip,
            expectile=expectile, use_tb=use_tb, n_cams=n_cams,
            state_dim=state_dim, use_bf16=use_bf16,
            dormant_log_every=dormant_log_every,
            separate_encoders=separate_encoders))

        self.device = torch.device(device)
        if self.device.type == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = True
        self.critic_target_tau = critic_target_tau
        self.use_tb = use_tb
        self.num_expl_steps = num_expl_steps
        self.stddev_type = stddev_type
        self.stddev_schedule = stddev_schedule
        self.stddev_clip = stddev_clip
        self.dormant_threshold = dormant_threshold
        self.target_dormant_ratio = target_dormant_ratio
        self.dormant_temp = dormant_temp
        self.target_lambda = target_lambda
        self.lambda_temp = lambda_temp
        self.dormant_perturb_interval = dormant_perturb_interval
        self.min_perturb_factor = min_perturb_factor
        self.max_perturb_factor = max_perturb_factor
        self.perturb_rate = perturb_rate
        self.expectile = expectile
        self.n_cams = n_cams
        self.state_dim = state_dim
        self.separate_encoders = separate_encoders
        self.use_bf16 = bool(use_bf16)
        self._bf16 = self.use_bf16 and self.device.type == 'cuda'
        self.dormant_log_every = max(1, int(dormant_log_every))

        self.dormant_ratio = 1.0  # actor dormant ratio: the one that drives DrM
        self.dormant_ratio_critic = 1.0  # logging only
        self.dormant_ratio_predictor = 1.0  # logging only
        self.awaken_step = None
        self.perturb_stop_step = None  # set by the trainer; no perturbation at steps >= it
        self._num_updates = 0
        # logging-only diagnostics (dormancy_diag.py), set by the trainer at run time: not
        # constructor arguments, not checkpointed, all off by default. A hook that raises is
        # switched off (_call_diag); training goes on unchanged.
        self.diag_fn = None  # diag_fn(obs_img, obs_fd, action, obs_sensor), every diag_every updates
        self.diag_every = 0
        self.last_train_diag = None  # what the latest diag_fn call returned
        self.perturb_hook = None  # perturb_hook("pre" | "post", step), around each perturbation
        self.last_perturb = None  # {"step", "factor", "beta"} of the latest perturbation
        self.diag_error = None  # message of the latest diagnostics failure (a string)

        # models (image encoder: one view per camera)
        self.encoder = MultiViewEncoder(obs_shape, n_cams,
                                        shared=not separate_encoders).to(self.device)
        repr_dim = self.encoder.repr_dim
        self.actor = Actor(repr_dim, action_shape, feature_dim, hidden_dim,
                           state_dim).to(self.device)
        self.value_predictor = VNetwork(repr_dim, feature_dim, hidden_dim,
                                        state_dim).to(self.device)
        self.critic = Critic(repr_dim, action_shape, feature_dim, hidden_dim,
                             state_dim).to(self.device)
        self.critic_target = Critic(repr_dim, action_shape, feature_dim,
                                    hidden_dim, state_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # optimizers
        self.encoder_opt = torch.optim.Adam(self.encoder.parameters(), lr=lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.predictor_opt = torch.optim.Adam(
            self.value_predictor.parameters(), lr=lr)

        # data augmentation (applied per camera, see _aug)
        self.aug = RandomShiftsAug(pad=4)

        self.train()
        self.critic_target.train()

    # ------------------------------------------------------------------ DrM schedules
    @property
    def dormant_stddev(self):
        return 1 / (1 +
                    math.exp(-self.dormant_temp *
                             (self.dormant_ratio - self.target_dormant_ratio)))

    def stddev(self, step):
        if self.stddev_type == "max":
            return float(max(utils.schedule(self.stddev_schedule, step),
                             self.dormant_stddev))
        elif self.stddev_type == "dormant":
            return float(self.dormant_stddev)
        elif self.stddev_type == "awake":
            if self.awaken_step is None:
                return float(self.dormant_stddev)
            else:
                return float(max(
                    self.dormant_stddev,
                    utils.schedule(self.stddev_schedule,
                                   step - self.awaken_step)))
        elif self.stddev_type == "drqv2":  # plain DrQ-v2 schedule (ablation)
            return float(utils.schedule(self.stddev_schedule, step))
        else:
            raise NotImplementedError(self.stddev_type)

    def perturb_factor(self, step):
        return min(max(self.min_perturb_factor, 1 - self.perturb_rate * self.dormant_ratio), self.max_perturb_factor)

    @property
    def lambda_(self):
        return self.target_lambda / (
            1 + math.exp(self.lambda_temp *
                         (self.dormant_ratio - self.target_dormant_ratio)))

    # ------------------------------------------------------------------ helpers
    def train(self, training=True):
        self.training = training
        self.encoder.train(training)
        self.actor.train(training)
        self.critic.train(training)
        self.value_predictor.train(training)

    def _aug(self, x):
        """Random shift with an independent shift per camera (all frames of
        one camera share a shift)."""
        b, c, h, w = x.shape
        n = self.n_cams
        return self.aug(x.reshape(b * n, c // n, h, w)).reshape(b, c, h, w)

    def _encode(self, img):
        """Encoder forward; under bf16 autocast on CUDA when use_bf16."""
        if self._bf16:
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                h = self.encoder(img)
            return h.float()
        return self.encoder(img)

    def _to_tensor(self, x, dtype=None):
        if isinstance(x, torch.Tensor):
            t = x.to(self.device)
        else:
            t = torch.as_tensor(np.ascontiguousarray(x), device=self.device)
        return t if dtype is None else t.to(dtype)

    def _call_diag(self, name, *args):
        fn = getattr(self, name)
        try:
            with torch.no_grad():
                return fn(*args)
        except Exception as exc:  # logging only: never stops or changes training
            setattr(self, name, None)  # first: rendering the message below runs the exception's own code
            try:  # a string: a stored exception keeps tensors alive
                self.diag_error = f"{name}: {type(exc).__name__}: {exc}"
            except Exception:  # a message that cannot be rendered
                self.diag_error = f"{name}: {type(exc).__name__}"
            return None

    # ------------------------------------------------------------------ acting
    def act(self, obs, step, eval_mode, obs_sensor):
        obs = self._to_tensor(obs, torch.float32).unsqueeze(0)
        obs_sensor = self._to_tensor(obs_sensor, torch.float32).reshape(1, -1)
        with torch.no_grad():
            h = self._encode(obs)
            dist = self.actor(h, self.stddev(step), obs_sensor)
            if eval_mode:
                action = dist.mean
            else:
                action = dist.sample(clip=None)
                if step < self.num_expl_steps:
                    action.uniform_(-1.0, 1.0)
        return action.float().cpu().numpy()[0]

    # ------------------------------------------------------------------ learning
    def update_predictor(self, obs, action, obs_sensor):
        metrics = dict()

        # the critic only provides the regression target here
        with torch.no_grad():
            Q1, Q2 = self.critic(obs, action, obs_sensor)
            Q = torch.min(Q1, Q2)
        V = self.value_predictor(obs, obs_sensor)
        vf_err = V - Q
        vf_sign = (vf_err > 0).float()
        vf_weight = (1 - vf_sign) * self.expectile + vf_sign * (1 -
                                                                self.expectile)
        predictor_loss = (vf_weight * (vf_err**2)).mean()

        metrics['predictor_loss'] = predictor_loss.detach()

        self.predictor_opt.zero_grad(set_to_none=True)
        predictor_loss.backward()
        self.predictor_opt.step()

        return metrics

    def update_critic(self, obs, action, reward, discount, next_obs, step,
                      obs_sensor, next_obs_sensor):
        metrics = dict()

        with torch.no_grad():
            dist = self.actor(next_obs, self.stddev(step), next_obs_sensor)
            next_action = dist.sample(clip=self.stddev_clip)
            target_Q1, target_Q2 = self.critic_target(next_obs, next_action,
                                                      next_obs_sensor)
            target_V_explore = torch.min(target_Q1, target_Q2)
            target_V_exploit = self.value_predictor(next_obs, next_obs_sensor)
            lam = self.lambda_
            target_V = lam * target_V_exploit + (1 - lam) * target_V_explore
            target_Q = reward + (discount * target_V)

        Q1, Q2 = self.critic(obs, action, obs_sensor)
        critic_loss = F.mse_loss(Q1, target_Q) + F.mse_loss(Q2, target_Q)

        metrics['critic_target_q'] = target_Q.mean()
        metrics['critic_q1'] = Q1.detach().mean()
        metrics['critic_q2'] = Q2.detach().mean()
        metrics['critic_loss'] = critic_loss.detach()

        # optimize encoder and critic
        self.encoder_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()
        self.encoder_opt.step()

        return metrics

    def update_actor(self, obs, step, obs_sensor):
        metrics = dict()
        dist = self.actor(obs, self.stddev(step), obs_sensor)
        action = dist.sample(clip=self.stddev_clip)
        log_prob = dist.log_prob(action).sum(-1, keepdim=True)

        # gradients only for the actor: freeze the critic's weights so their
        # (unused) gradients are not computed
        critic_params = list(self.critic.parameters())
        for p in critic_params:
            p.requires_grad_(False)
        try:
            Q1, Q2 = self.critic(obs, action, obs_sensor)
            Q = torch.min(Q1, Q2)
            actor_loss = -Q.mean()

            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
        finally:
            for p in critic_params:
                p.requires_grad_(True)
        self.actor_opt.step()

        metrics['actor_loss'] = actor_loss.detach()
        metrics['actor_logprob'] = log_prob.detach().mean()
        metrics['actor_ent'] = dist.entropy().detach().sum(dim=-1).mean()

        return metrics

    def perturb(self, step):
        factor = self.perturb_factor(step)
        # beta: the actor ratio the factor was computed from (the previous update's)
        self.last_perturb = {"step": int(step), "factor": float(factor),
                             "beta": float(self.dormant_ratio)}
        utils.perturb(self.actor, self.actor_opt, factor)
        utils.perturb(self.critic, self.critic_opt, factor)
        utils.perturb(self.critic_target, self.critic_opt, factor)
        utils.perturb(self.encoder, self.encoder_opt, factor)
        utils.perturb(self.value_predictor, self.predictor_opt, factor)

    def _soft_update_target(self):
        tau = self.critic_target_tau
        with torch.no_grad():
            for param, target_param in zip(self.critic.parameters(),
                                           self.critic_target.parameters()):
                target_param.data.lerp_(param.data, tau)

    def update(self, replay_iter, step):
        interval = self.dormant_perturb_interval
        if (step > 0 and interval and step % interval == 0
                and (self.perturb_stop_step is None or step < self.perturb_stop_step)):
            if self.perturb_hook is not None:
                self._call_diag("perturb_hook", "pre", step)
            self.perturb(step)
            if self.perturb_hook is not None:
                self._call_diag("perturb_hook", "post", step)

        batch = next(replay_iter)
        batch = [np.ascontiguousarray(x) if isinstance(x, np.ndarray) else x
                 for x in batch]
        obs, action, reward, discount, next_obs, obs_sensor, next_obs_sensor = utils.to_torch(
            batch, self.device)
        action = action.float()
        reward = reward.float()
        discount = discount.float()
        obs_sensor = obs_sensor.float()
        next_obs_sensor = next_obs_sensor.float()

        # augment once (independent shift per camera), encode once
        obs_img = self._aug(obs.float())
        next_img = self._aug(next_obs.float())
        obs_f = self._encode(obs_img)
        with torch.no_grad():
            next_f = self._encode(next_img)
        obs_fd = obs_f.detach()

        # actor dormant ratio, every update: it drives DrM (stddev, lambda,
        # perturbation factor, awakening)
        thr = self.dormant_threshold
        self.dormant_ratio = utils.cal_dormant_ratio(
            self.actor, obs_fd, 0, obs_sensor, percentage=thr)
        if self.awaken_step is None and step > self.num_expl_steps and self.dormant_ratio < self.target_dormant_ratio:
            self.awaken_step = step

        # logging-only dormant ratios, every dormant_log_every updates (cached)
        if self._num_updates % self.dormant_log_every == 0:
            self.dormant_ratio_critic = utils.cal_dormant_ratio(
                self.critic, obs_fd, action, obs_sensor, percentage=thr)
            self.dormant_ratio_predictor = utils.cal_dormant_ratio(
                self.value_predictor, obs_fd, obs_sensor, percentage=thr)
        if self.diag_fn is not None and self.diag_every and self._num_updates % self.diag_every == 0:
            self.last_train_diag = self._call_diag("diag_fn", obs_img, obs_fd, action, obs_sensor)
        self._num_updates += 1

        tensors = {'batch_reward': reward.mean()}
        tensors.update(self.update_predictor(obs_fd, action, obs_sensor))
        tensors.update(
            self.update_critic(obs_f, action, reward, discount, next_f, step,
                               obs_sensor, next_obs_sensor))
        tensors.update(self.update_actor(obs_fd, step, obs_sensor))

        self._soft_update_target()

        # one device -> host transfer for all tensor metrics
        names = list(tensors)
        values = torch.stack([tensors[k].detach().float().reshape(())
                              for k in names]).cpu().tolist()
        scalars = dict(zip(names, values))
        scalars['actor_dormant_ratio'] = float(self.dormant_ratio)
        scalars['critic_dormant_ratio'] = float(self.dormant_ratio_critic)
        scalars['predictor_dormant_ratio'] = float(self.dormant_ratio_predictor)
        scalars['actor_std'] = float(self.stddev(step))
        scalars['lambda'] = float(self.lambda_)
        scalars['awaken_step'] = -1.0 if self.awaken_step is None else float(self.awaken_step)
        return {k: float(scalars[k]) for k in _METRIC_KEYS}
