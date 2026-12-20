"""Evaluator plug-in for checkpoints trained by student_rl/train_fruitgym.py (DrMMultiViewAgent).

Single-camera checkpoints work with the official evaluator::

    python -m student_rl.evaluate --agent student_rl.algorithms.drm_agent \
        --checkpoint <run>/best.pt --camera wrist1 --episodes 10

Two-camera checkpoints need both images, which only the student-side evaluator provides::

    python -m student_rl.evaluate_multicam --agent student_rl.algorithms.drm_agent \
        --checkpoint <run>/best.pt --episodes 10
"""

from __future__ import annotations
import sys
import os
import warnings

import numpy as np
import torch  # imported before the evaluator's first env.reset, so MuJoCo renders on the NVIDIA GPU
sys.path.append(r'C:\Users\ACER\Desktop\f_2\fruit-gym')

from student_rl.checkpointing import default_device, load_for_inference
from student_rl.drm_adapter import observation_to_arrays


class DrMPolicy:
    def __init__(self, agent, cameras, step: int):
        self.agent = agent
        self.cameras = tuple(cameras)
        # at least num_expl_steps, so --stochastic samples the trained policy instead of uniform noise
        self.step = max(int(step), int(agent.num_expl_steps))
        self._checked_gl = False

    def reset(self) -> None:
        pass

    def act(self, observation, deterministic: bool):
        if not self._checked_gl:
            self._checked_gl = True
            name = gl_renderer_name()
            if name is not None and "NVIDIA" not in name.upper():
                warnings.warn(f"MuJoCo is rendering on {name!r}; rendering will be very slow")
        pixels, state = observation_to_arrays(observation, self.cameras)
        with torch.no_grad():
            action = self.agent.act(pixels, self.step, eval_mode=bool(deterministic), obs_sensor=state)
        return np.asarray(action, dtype=np.float32)


def gl_renderer_name():
    """Name of the GPU behind the current OpenGL context, or None if unavailable."""
    try:
        from OpenGL.GL import GL_RENDERER, glGetString

        name = glGetString(GL_RENDERER)
        return name.decode() if name else None
    except Exception:  # noqa: BLE001 - diagnostics only
        return None


def create_agent(observation_space, action_space, seed, checkpoint=None):
    if checkpoint is None:
        raise ValueError("drm_agent needs --checkpoint")
    torch.manual_seed(int(seed))
    agent, ckpt = load_for_inference(checkpoint, default_device())
    meta = ckpt["meta"]
    cameras = list(meta["cameras"])

    if "images" in observation_space.spaces:
        missing = [c for c in cameras if c not in observation_space["images"].spaces]
        if missing:
            raise ValueError(f"the environment does not provide cameras {missing}")
        image_shape = observation_space["images"][cameras[0]].shape
    else:
        # student_rl.evaluate: one unnamed image from --camera (default wrist1), physics_dt 0.001
        if len(cameras) != 1:
            raise ValueError(
                f"checkpoint was trained on cameras {cameras}, but this evaluator supplies one camera; "
                "use `python -m student_rl.evaluate_multicam`"
            )
        if cameras != ["wrist1"] and os.environ.get("DRM_AGENT_CAMERA") != cameras[0]:
            raise ValueError(
                f"checkpoint was trained on {cameras[0]}; the observation does not say which camera it comes "
                f"from. Run the evaluator with --camera {cameras[0]} and set DRM_AGENT_CAMERA={cameras[0]}, "
                "or use `python -m student_rl.evaluate_multicam`"
            )
        physics_dt = meta.get("env_kwargs", {}).get("physics_dt", 0.001)
        if abs(physics_dt - 0.001) > 1e-12:
            raise ValueError(f"checkpoint was trained with physics_dt={physics_dt}; student_rl.evaluate uses 0.001. "
                             "Use `python -m student_rl.evaluate_multicam`, which reads it from the checkpoint")
        if meta.get("env_kwargs", {}).get("fixed_scene") is not None:
            # a warning, not an error: with --randomize-domain the fixed scene does not matter
            scene = meta.get("env_config", {}).get("scene", "?")
            warnings.warn(f"checkpoint was trained on the stage-1 scene {scene!r}; student_rl.evaluate builds the "
                          "original fixed scene (or randomised scenes with --randomize-domain). For the run's own "
                          "scene use `python -m student_rl.evaluate_multicam`, which reads it from the checkpoint",
                          stacklevel=2)
        image_shape = observation_space["image"].shape
    expected = tuple(ckpt["agent_kwargs"]["obs_shape"])
    if (image_shape[2] * len(cameras), image_shape[0], image_shape[1]) != expected:
        raise ValueError(f"image shape {image_shape} x {len(cameras)} cameras does not match the checkpoint {expected}")
    if tuple(action_space.shape) != tuple(ckpt["agent_kwargs"]["action_shape"]):
        raise ValueError(f"action space {action_space.shape} does not match the checkpoint")
    return DrMPolicy(agent, cameras, step=ckpt["step"])
