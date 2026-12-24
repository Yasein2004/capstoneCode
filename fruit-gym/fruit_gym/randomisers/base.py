from abc import ABC, abstractmethod
import mujoco
from typing import Optional
import numpy as np

class Randomiser(ABC):
    """Base class for all episode randomisers."""

    #: Whether the randomiser mutates the *spec* and therefore requires the env
    #: to call `spec.recompile()` afterwards.
    affects_spec: bool = False
    needs_ctx: bool = False  # whether the randomiser needs a MjrContext
    #: The wishes of env.reset(options={...}) this randomiser understands (see begin_episode).
    options: tuple = ()

    def begin_episode(self, options: dict, seed: Optional[int] = None) -> None:
        """Called at every reset before `apply`, with the options ({} without any) and the seed of env.reset."""

    @abstractmethod
    def apply(self, *,
                spec: Optional[mujoco.MjSpec],
                model: mujoco.MjModel,
                data: mujoco.MjData,
                rng: np.random.Generator,
                ctx:  Optional[mujoco.MjrContext] = None, 
                ) -> None: ...

    def after_settle(self, env, rng: np.random.Generator) -> Optional[bool]:
        """Called when the plants hang still, before the fruit's reference positions are taken.
        Returning False draws the whole scene again."""

    def episode_stats(self) -> dict:
        """What this randomiser did in the current scene (goes to env._last_reset_stats)."""
        return {}
