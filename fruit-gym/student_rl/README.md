# Student RL Workspace

This package provides a small, framework-neutral boundary between student-owned reinforcement learning code and the Fruit Gym simulator. It deliberately contains no training loop or deep reinforcement learning implementation. A student can use PyTorch, JAX, TensorFlow, or another framework in their own code without adding that framework to Fruit Gym's dependencies.

The supported target is one `PickMultiStrawbHardEnv-v1` process. Vectorized sampling, ROS, real-robot control, SERL wrappers, OpenCV interfaces, and reward changes are outside this workspace.

## Environment contract

Create the supported environment with `EnvConfig` and `make_env`:

```python
from student_rl import EnvConfig, make_env

config = EnvConfig(
    seed=17,
    episode_limit=1000,
    camera="wrist1",
    resolution=84,
    randomize_domain=False,
)
env = make_env(config)

try:
    observation, info = env.reset()
    # Put the student's collection and learning loop here.
finally:
    env.close()
```

`EnvConfig()` uses the values shown above by default. The first reset without a seed uses `config.seed`; an explicit `env.reset(seed=...)` value takes precedence. Domain randomization is off by default so experiments begin from the stable procedural scene. Set `randomize_domain=True` to use repeatable seeded randomization.

The factory always creates the supported hard multi-fruit environment with dense reward, one RGB camera, four end-effector degrees of freedom, no privileged observation, an episode time limit, and Gymnasium episode statistics.

The public action is a `float32` `Box(-1, 1, shape=(5,))` in this fixed order:

```text
[z, y, x, yaw, grasp]
```

Each observation contains only these two keys:

- `image`: raw RGB `uint8`, HWC layout, shape `(resolution, resolution, 3)`.
- `state`: `float32`, shape `(18,)`, concatenated as `tcp_pose` (7), `tcp_vel` (6), `gripper_pos` (1), then `gripper_vec` (4).

The adapter never includes `priv_state`. Student code is responsible for framework-specific conversion, such as changing images from HWC to CHW or placing tensors on a device.

## Add an agent plug-in

Copy `student_rl/algorithms/random_agent.py` to a new module under `student_rl/algorithms/`, then replace the random action behavior with the student's checkpoint loading and inference code. The random agent is an integration check, not a learning algorithm.

Every evaluator plug-in must export:

```python
def create_agent(observation_space, action_space, seed, checkpoint=None):
    ...
```

The returned object must provide:

```python
class Agent:
    def reset(self):
        """Clear state at the start of every episode."""

    def act(self, observation, deterministic):
        """Return one action matching the environment action space."""
```

The student owns training, replay storage, update schedules, serialization, checkpoint compatibility, and all framework conversions. The evaluator converts an action to `float32`, but intentionally rejects an incorrect shape, non-finite values, or values outside `[-1, 1]`; it never silently clips an invalid action.

## Evaluate a plug-in

Verify the workspace with the random integration agent:

```bash
.venv/bin/python -m student_rl.evaluate \
  --agent student_rl.algorithms.random_agent \
  --episodes 2 \
  --episode-limit 100
```

Evaluate a student module and checkpoint with:

```bash
.venv/bin/python -m student_rl.evaluate \
  --agent student_rl.algorithms.my_agent \
  --checkpoint student_rl/checkpoints/my_agent.ckpt \
  --episodes 10 \
  --seed 17 \
  --camera wrist1 \
  --resolution 84 \
  --episode-limit 1000 \
  --deterministic
```

Use `--stochastic` when sampling from a stochastic policy and `--randomize-domain` when evaluating seeded randomized scenes. Episode `i` resets with `seed + i`. The evaluator prints one JSON record per episode and a final summary containing returns, lengths, success, and ripe/unripe fruit counts.

Run `python -m student_rl.evaluate --help` for the complete command reference. Generated artifacts belong in `student_rl/runs/`, `student_rl/checkpoints/`, or `student_rl/videos/`; these directories are ignored by Git.
