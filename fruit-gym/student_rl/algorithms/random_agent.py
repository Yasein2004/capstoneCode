"""Random-action integration agent; this is not a learning algorithm."""

from __future__ import annotations


class RandomAgent:
    def __init__(self, action_space, seed: int):
        self.action_space = action_space
        self.action_space.seed(seed)

    def reset(self) -> None:
        pass

    def act(self, observation, deterministic: bool):
        del observation, deterministic
        return self.action_space.sample()


def create_agent(observation_space, action_space, seed: int, checkpoint=None):
    """Create the random smoke-test agent using the standard plug-in signature."""
    del observation_space
    if checkpoint is not None:
        raise ValueError("the random integration agent does not load checkpoints")
    return RandomAgent(action_space, seed)

