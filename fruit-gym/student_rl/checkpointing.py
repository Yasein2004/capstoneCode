"""Checkpoints for DrMMultiViewAgent (format 2).

A checkpoint carries everything needed to rebuild the agent without the training
script: the agent's constructor arguments (``agent.init_kwargs``) and a JSON-safe
``meta`` dict (training config, cameras, raw environment kwargs). Writes are atomic.
Only plain Python types and tensors are stored, so ``torch.load(weights_only=True)``
(the default since torch 2.6) works. On loading, saved ``agent_kwargs`` are upgraded to the
current agent interface (``normalise_agent_kwargs``): architecture options added after a
checkpoint was written take the value such checkpoints were built with
(``ARCHITECTURE_DEFAULTS``, e.g. ``separate_encoders=False``), and the removed
``encoder_views`` option is dropped when it records the per-camera encoder (its default)
and refused otherwise.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

FORMAT = 2
NETS = ("encoder", "actor", "critic", "critic_target", "value_predictor")
OPTS = ("encoder_opt", "actor_opt", "critic_opt", "predictor_opt")
# agent_kwargs that change the networks' shapes: a resume must match them exactly
ARCHITECTURE = frozenset({"obs_shape", "action_shape", "feature_dim", "hidden_dim", "n_cams", "state_dim",
                          "separate_encoders"})
# values of architecture options added later, for checkpoints written before they existed
ARCHITECTURE_DEFAULTS = {"separate_encoders": False}

_ROOT = Path(__file__).resolve().parents[2]  # f_2: makes "DrM.agents.drm_mv" importable


def _json_safe(value):
    return json.loads(json.dumps(value))


def default_device() -> torch.device:
    """CUDA when it is really usable; STUDENT_RL_DEVICE=cpu|cuda overrides."""
    override = os.environ.get("STUDENT_RL_DEVICE")
    if override:
        return torch.device(override)
    usable = torch.cuda.is_available() and torch.cuda.device_count() > 0
    return torch.device("cuda" if usable else "cpu")


def normalise_agent_kwargs(kwargs: dict) -> dict:
    """Saved ``agent_kwargs`` upgraded to the current DrMMultiViewAgent interface (a new dict).

    Fills in ``ARCHITECTURE_DEFAULTS``. Checkpoints written before the ``encoder_views``
    option was removed store it: None or ``n_cams`` (one encoder pass per camera, the only
    layout still built) is dropped; any other value (1 = one encoder over all cameras'
    channels, the removed 6-channel mode) raises ValueError, as the networks cannot be rebuilt.
    """
    kwargs = {**ARCHITECTURE_DEFAULTS, **kwargs}
    if "encoder_views" in kwargs:
        views, n_cams = kwargs.pop("encoder_views"), kwargs.get("n_cams")
        if views is not None and views != n_cams:
            raise ValueError(
                f"this checkpoint was trained with encoder_views={views} (one encoder over all {n_cams} "
                "cameras' channels), a mode that was removed; it cannot be loaded"
            )
    return kwargs


def build_agent(agent_kwargs: dict, device):
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from DrM.agents.drm_mv import DrMMultiViewAgent

    kwargs = dict(agent_kwargs)
    kwargs["obs_shape"] = tuple(kwargs["obs_shape"])
    kwargs["action_shape"] = tuple(kwargs["action_shape"])
    return DrMMultiViewAgent(device=torch.device(device), **kwargs)


def save_checkpoint(path, *, step: int, episode: int, agent, meta: dict, extra: dict | None = None,
                    optimizers: bool = True) -> None:
    """optimizers=False skips the Adam state (enough for evaluation, ~40% of the size)."""
    ckpt = {
        "format": FORMAT,
        "step": int(step),
        "episode": int(episode),
        "agent_kwargs": _json_safe(agent.init_kwargs),
        "meta": _json_safe(meta),
        "awaken_step": None if agent.awaken_step is None else int(agent.awaken_step),
        "dormant_ratio": float(agent.dormant_ratio),
        **(_json_safe(extra) if extra else {}),
    }
    for name in NETS + (OPTS if optimizers else ()):
        ckpt[name] = getattr(agent, name).state_dict()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            torch.save(ckpt, f)
            f.flush()
            # Really on the disk before it replaces the last checkpoint; Windows would write it some seconds
            # later. On 2026-12-01 the PC went off 11 s after a save: the last 94 MB, and the run, were lost.
            os.fsync(f.fileno())
    except BaseException:
        tmp.unlink(missing_ok=True)  # do not leave a partial file of up to a few hundred MB
        raise
    # Atomic replace, so a crash mid-write cannot corrupt the last good checkpoint. On Windows the
    # replace fails while another process (an evaluator, an antivirus scan) has the file open: retry.
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.5)


def _load(path, device) -> dict:
    # Load on the CPU: load_state_dict copies weights to the parameters' device, and Adam keeps
    # its step counters on the CPU (on CUDA they would force a device sync per parameter per update).
    del device
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("format") != FORMAT:
        raise ValueError(
            f"{path} is not a format-{FORMAT} checkpoint (old single-camera DrMAgent checkpoints "
            "cannot be loaded by DrMMultiViewAgent)"
        )
    try:
        ckpt["agent_kwargs"] = normalise_agent_kwargs(ckpt["agent_kwargs"])
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from None
    return ckpt


def _restore(agent, ckpt: dict, optimizers: bool) -> None:
    for name in NETS + (OPTS if optimizers else ()):
        getattr(agent, name).load_state_dict(ckpt[name])
    agent.awaken_step = ckpt["awaken_step"]
    agent.dormant_ratio = ckpt["dormant_ratio"]


def load_checkpoint(path, agent, device) -> dict:
    """Restore networks, optimizers and DrM state into an existing agent (used for resume)."""
    ckpt = _load(path, device)
    # _load already normalised the saved side (old options such as encoder_views dropped); the current side too
    saved, current = ckpt["agent_kwargs"], normalise_agent_kwargs(_json_safe(agent.init_kwargs))
    differing = sorted(k for k in set(saved) | set(current) if saved.get(k) != current.get(k))
    if ARCHITECTURE & set(differing):
        raise ValueError(f"checkpoint architecture differs from the current config: {sorted(ARCHITECTURE & set(differing))}")
    if differing:
        print(f"[checkpoint] note: hyperparameters differ from the checkpoint (current values used): {differing}")
    _restore(agent, ckpt, optimizers=True)
    return ckpt


def load_for_inference(path, device):
    """Rebuild the agent from the checkpoint alone; returns (agent, ckpt)."""
    ckpt = _load(path, device)
    agent = build_agent(ckpt["agent_kwargs"], device)  # older checkpoints: upgraded by _load (normalise_agent_kwargs)
    _restore(agent, ckpt, optimizers=False)
    agent.train(False)
    return agent, ckpt
