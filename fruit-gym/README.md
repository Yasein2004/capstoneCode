# Fruit Gym

Fruit Gym is a collection of Gymnasium environments for robotic manipulation tasks—specifically, for picking strawberries using a Franka Panda robot. These environments support domain randomization, image observations, and multi-target grasping. They are designed to challenge reinforcement learning algorithms in continuous control and multi-object manipulation tasks.

## Environments

### PickStrawbEnv
**PickStrawbEnv** is a single-target environment where the robot must reach for and grasp one red strawberry among multiple distractor (green) strawberries.

- **Action Space:**  
  A continuous `Box` of shape `(ee_dof + 1,)` (default: `(7,)` when `ee_dof = 6`), with each action component in the range `[-1, 1]`.  
  An action is represented as:  
  `[dz, dy, dx, droll, dpitch, dyaw, dgrasp]`  
  where the displacements and rotations are in the end-effector frame (with z and x swapped for intuitive first-person control) and the last element is the grasp command.

### PickMultiStrawbEnv
**PickMultiStrawbEnv** extends the single-target version to allow multiple red strawberry targets. When the robot successfully grasps a strawberry (both gripper fingers contact a target stem), that strawberry is removed from the environment (its associated geometries are made invisible and its index is removed from the active target lists).

The action and observation spaces, as well as reward components, are similar to **PickStrawbEnv** but are adapted to handle multiple targets.

### PickMultiStrawbHardEnv
**PickMultiStrawbHardEnv** extends the multi-fruit simulation with leaves and a wider range of fruit meshes, sizes, and textures. `PickMultiStrawbHardEnv-v1` is the supported environment for the local interactive simulator.

## Installation

Fruit Gym requires Python 3.10 or newer. On Apple Silicon, the recommended local development setup uses Python 3.11 and `uv`:

```bash
uv venv --python /opt/homebrew/bin/python3.11 .venv
uv pip install --python .venv/bin/python -e ".[sim,test]"
.venv/bin/fruit-gym-sim
```

The final command opens the deterministic multi-fruit scene. Run the test suite with:

```bash
.venv/bin/python -m pytest
```

The registered Gymnasium environment IDs are versioned:

- `PickStrawbEnv-v1`
- `PickMultiStrawbEnv-v1`
- `PickMultiStrawbEnvOld-v1`
- `PickMultiStrawbPhysicsEnv-v1`
- `PickMultiStrawbHardEnv-v1`

## Local Multi-Fruit Simulator

The supported launcher uses raw Gymnasium observations and Pygame. It does not require an RL policy, SERL wrappers, OpenCV, ROS, or robot hardware. Start it through the installed command above or as a Python module:

```bash
.venv/bin/python -m fruit_gym.sim
```

Controls:

- Move the mouse left/right and up/down for lateral and vertical movement.
- Hold W/S to move forward/backward.
- Hold A/D to yaw left/right.
- Press Space to toggle the gripper.
- Press R to reset the scene.
- Press Esc or Q to quit.

The deterministic scene is the default. Add `--randomize-domain` to enable seeded domain randomization, and use `--seed` to select its seed. Camera, square camera resolution, square window size, FPS, movement scale, and yaw scale are configurable:

```bash
.venv/bin/fruit-gym-sim \
  --camera wrist1 \
  --seed 17 \
  --resolution 480 \
  --window-size 640 \
  --fps 20 \
  --move-scale 0.5 \
  --yaw-scale 0.5
```

Run `.venv/bin/fruit-gym-sim --help` for all options. The older `fruit_gym/test/keyboard_mouse_teleop.py` path remains a compatibility shim for this launcher. The `teleop` package extra is retained for other legacy examples; the supported simulator itself needs only the `sim` extra.

For programmatic use, observations retain the Gymnasium dictionary structure, including an image for every configured camera at `obs["images"][camera]`:

```python
import gymnasium as gym
import fruit_gym  # registers the environments

env = gym.make(
    "PickMultiStrawbHardEnv-v1",
    randomize_domain=False,
    cameras=["wrist1"],
    ee_dof=4,
    render_mode="rgb_array",
)
try:
    obs, info = env.reset(seed=17)
    wrist_image = obs["images"]["wrist1"]
finally:
    env.close()
```

## Student RL Workspace

The top-level `student_rl` package is a framework-neutral place for testing a student's deep reinforcement learning code against `PickMultiStrawbHardEnv-v1`. It supplies a single-environment factory, a stable RGB-plus-state observation adapter, a plug-in evaluator, and a random-action integration example. It does not supply a learning algorithm or require PyTorch, JAX, TensorFlow, Stable-Baselines3, ROS, or robot hardware.

See [`student_rl/README.md`](student_rl/README.md) for the observation and action contracts, how to add an algorithm plug-in, how to create the environment from a training script, and how to evaluate a checkpoint. The figures and tables of the thesis are made by [`student_rl/plotting`](student_rl/plotting/README.md).

## Domain Randomization

Fruit Gym uses YAML configuration files in `fruit_gym/configs` to control domain randomization. The local simulator keeps randomization disabled unless `--randomize-domain` is passed.

## Credits

This repository builds upon the work of [serl](https://github.com/rail-berkeley/serl). Thanks to all contributors to the underlying frameworks.

## Citation

If you find Fruit Gym useful in your research, please consider citing it as follows:

```bibtex
@inproceedings{williams2025zero,
  author       = {Emlyn Williams and Athanasios Polydoros},
  title        = {Zero-Shot Sim-to-Real Reinforcement Learning for Fruit Harvesting},
  booktitle    = {Proceedings of the IEEE International Conference on Automation Science and Engineering (CASE)},
  year         = {2025},
  organization = {IEEE},
  note         = {Also available as arXiv:2505.08458}
}

```
