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

## Training the DrM agent (`train_fruitgym.py`)

`train_fruitgym.py` trains a DrM agent (`DrM/agents/drm_mv.py`) that sees both wrist cameras and the 18-d arm state. Two cameras bypass `make_env` through `student_rl/train_env.py`; every raw environment argument is recorded in the run directory (`env_kwargs.json`) and in each checkpoint, as the guide requires for experiments outside the stable interface. Use `--cameras wrist1` for an in-contract single-camera agent.

`--separate-encoders` gives each wrist camera its own conv encoder (same layers and initialisation scheme as the shared one, each initialised independently) instead of one encoder shared by both. The features keep the `--cameras` order (wrist1 then wrist2 by default), so the trunks and everything after them are unchanged. It needs two cameras. It is fixed for a run: a resumed run keeps the setting stored in its checkpoint and `--resume` refuses `--separate-encoders`, so switching needs a new run. It is recorded in each checkpoint, so the evaluators rebuild the right encoder; checkpoints from before the option load as shared, except those of the removed `--encoder-views 1` mode (one encoder over both cameras' stacked channels), which are refused. The run folder's name does not show it (`config.json` does), so tag such runs, e.g. `--separate-encoders --tag separate`. At the same `--seed` the other networks also start from different weights than in a shared run (the second encoder draws extra random numbers at construction), so compare the two modes over several seeds.

Run from the repository root with the training venv. Import order matters on Optimus laptops: a process that creates its OpenGL context without CUDA loaded renders on the integrated GPU (~90x slower); the scripts below import `torch` first, and setting `python.exe` to "High performance" in Windows graphics settings fixes it for every process.

```bash
.venv311/Scripts/python fruit-gym/student_rl/train_fruitgym.py --smoke                       # end-to-end check, a few minutes
.venv311/Scripts/python fruit-gym/student_rl/train_fruitgym.py                               # stage 1: fixed scene, 200k steps
.venv311/Scripts/python fruit-gym/student_rl/train_fruitgym.py --resume fruit-gym/student_rl/runs/<run> --frames 400000 --randomize-domain   # stage 2
.venv311/Scripts/tensorboard --logdir fruit-gym/student_rl/runs
```

Stage 1 trains on one fixed scene, chosen with `--scene` for a new run (fixed for the run; `--resume` refuses it). The default `x02_bush` is the seed-17 scene of the earlier runs with the plants' per-body depth spread cut from 6 to 2 cm (the same random draws, scaled, so ripe fruit 18 and 26 hang less deep) and the five leaf plants moved into one bush around the fruit, so that no leaf hides a berry or a ripe stem from the wrist cameras or touches a plant; `--scene original` is the scene of the runs before 2026-12-19, and those runs resume on it. Domain-randomised scenes (`--randomize-domain`, stage 2) never use these overrides. The episode limit of a new run is 2000 steps (2500 before 2026-12-19); a resumed run keeps the limit stored in its checkpoint. `evaluate_record` uses the run's own scene and limit; `evaluate_multicam` uses the run's scene but `--episode-limit` (default 1000), so pass the run's limit there.

Each run writes `config.json`, `env_kwargs.json`, `env_fingerprint.json` (effective constructor values, library versions, git commit and diff hash), `train.csv`, `eval.csv`, `tb/`, `buffer/` (replay episodes, kept so `--resume` works; delete when no longer needed), `checkpoint.pt` (every 10k steps, at the end and on Ctrl+C), `best.pt` (best evaluation: success rate, then ripe fruits picked, then return) and `videos/` to `student_rl/runs/<timestamp>_<cameras>_seed<seed>/`. `train.csv` has one row per episode with `ripe_fruits_picked`, `success`, the per-term reward sums and timing (`env_ms`, `update_ms`); `eval.csv` has one row per evaluation.

**Episode reward.** As in DrQ-v2 and DrM, the episode reward is the undiscounted sum of the environment's per-step reward over an episode, reported with the success rate and picks. Their rewards have no shaping added for training; the potential modes here add `F = gamma_s * Phi(s') - Phi(s)` to every step (`r_red`, `r_alignment`, `r_in_box`; `r_shaping` in hybrid mode), and summed without a discount that leaves `(1 - gamma_s) * (-Phi)` per step, a bonus for staying far from the fruit (+0.8 x min(d + rho) per step in potential_v3/v3ve). So every logged and displayed episode reward sums `task_reward = r - F` (`student_rl/returns.py`): picks, the close bonus, the contact, displacement and unripe penalties, the action costs and the per-step cost, with the weights of the run's reward mode. It does not depend on the discount, and without potential shaping (dense, staged) it is the environment reward. The environment reports each step's `F` as `info["shaping"]` and the potentials before and after the step as `info["shaping_phi_prev"]` / `info["shaping_phi_next"]`. This applies to `episode_reward` in `train.csv`, `eval.csv` and TensorBoard, the console `R`, the training and evaluation captions, the third entry of the `best.pt` score, and `return` / `mean_return` of the evaluators. The plain sum of the environment reward stays in `raw_episode_reward` (`raw_return` / `mean_raw_return` in the evaluators); the `r_*` columns are terms of that raw reward, so `raw_episode_reward - episode_reward` is the episode's shaping. Only the logs change: the agent still learns from the environment reward with its shaping (replay stores it), and `batch_reward` and `critic_target_q` are on that scale. Resuming a run logged before this change copies its earlier `episode_reward` values (raw sums) to `raw_episode_reward` and, in modes with potential shaping, leaves `episode_reward` empty in those rows (the file as it was is kept as `train.before_task_reward.csv` / `eval.before_task_reward.csv`); its earlier TensorBoard points stay raw sums, and its `best.pt` is archived as `best_before_step<N>.pt` because the score now means something else (in dense and staged runs the numbers are the same, so nothing is archived). Episode rewards of runs with different reward weights (e.g. `r_grasp` 50 in potential_v3/v3ve, 100 in v3b) are still not comparable: compare runs by `success_rate` and `ripe_fruits_picked`.

`videos/eval_step<step>.mp4` shows the first episode of an evaluation from a third-person camera (`student_rl/third_person.py`: the robot's left side, "zoom A"), at 480x360 with the step, episode reward and fruit counts written on each frame, so you can watch what the deterministic policy does as training goes on. It records every evaluation by default and always the final one; `--video-every N` records every Nth evaluation, `--video-every 0` none, and `--video-size W H` changes the size (both may change on `--resume`). The camera is not part of the scene and only reads the simulation state, so the physics, the rewards and `--resume` are unchanged, and the agent's wrist images stay within the environment's own rendering noise: replaying the same states, a few pixels can differ by one brightness level whether or not the camera runs (tested in `tests/test_third_person.py`). Videos need OpenCV (`cv2`, installed for the Python 3.11 interpreter, not in `.venv311`); without it, or if a video fails, the trainer prints one warning and carries on without the video.

To watch training live, type `v` in the terminal the trainer runs in: a window opens with the same third-person view of the current episode (training or evaluation), with the step, reward and fruit counts on each frame. Type `v` again, press `v` or Esc in the window, or close it, to hide it; reopen it whenever you like. `--live` starts with it open. Nothing is rendered while it is closed (then it costs a keyboard check per step); while it is open it costs about 15 ms per step, so training runs roughly 10% slower. It uses `--video-size` (480x360 by default) and can be resized; it only watches and is not saved in the configuration or the checkpoints. The key works in a Windows terminal (PowerShell, cmd); elsewhere use `--live` and close the window to stop it.

`train_fruitgym.py` trains on the reward given by `--reward-mode`, which defaults to `dense` (the evaluator reward), so a potential-based run must name its mode, e.g. `--reward-mode potential_v3ve` (`TrainEnvConfig` on its own defaults to `potential`); the in-run evaluations in `eval.csv` use that training reward; the evaluators (`student_rl.evaluate`, `student_rl.evaluate_multicam`) report the default dense reward. Compare runs by `success_rate` and `ripe_fruits_picked`, because returns from different reward modes are not comparable. `--reward-mode staged` charges a per-step cost for each ripe fruit still on the plant and refunds up to 80% of one fruit's cost for progress, so each pick permanently raises the per-step reward and finishing beats hovering. `--reward-mode hybrid` adds to that a progress term (`r_shaping`, 100 per metre) that pays for every step towards the rest position of the nearest ripe stem, takes it back for every step away and jumps up at each pick; moving other fruit out of place also cancels the staged refund. `--reward-mode potential_v2` is the potential reward with two changes: a pick pays `r_grasp` 50 instead of 10, and the alignment potential is measured on the ripe stem with the smallest distance plus lateral offset (d + rho), written as an offset from the nearest-stem distance, so `r_red` is unchanged and neither `r_red` nor `r_alignment` jumps when the nearest stem changes; the close bonus, the privileged observation, every other term and the reward at the reset pose are unchanged. `--reward-mode potential_v3` is potential_v2 with three changes: the shaping discount is 0.992 instead of 0.99, which adds a cost of 0.2 x min(d + rho) per step so that parking far from every stem is no longer free (the agent's discount stays 0.99); `r_dist` ignores the first 2.5 cm of each fruit's displacement, so resting creep and a snag the plant has recovered from cost nothing; and while the gripper tip is within 5 cm of the nearest ripe stem, touching that fruit's own berry is not charged as `r_col` (any other berry, except a held fruit's, still is). Its returns are not comparable with potential_v2's either. `--reward-mode potential_v3b` is potential_v3 with two changes: the shaping discount is 1.0 instead of 0.992, which raises the per-step cost of being away from the remaining ripe stems to 1.0 x min(d + rho) (5x v3's), so the agent feels a pull towards the next stem while it is parked; and a pick pays `r_grasp` 100 instead of 50, which offsets the larger cost each pick then pays when the nearest stem moves farther away. It needs a fresh run (the reward mode cannot change on `--resume`), and its returns are not comparable with potential_v3's. `--reward-mode potential_v3ve` is potential_v3 with one change: d and rho of the shaping potential -min(d + rho) are measured to the vine-side end of each ripe stem (the stem capsule's centre plus its half-length along the stem, on the side away from its own berry) instead of the stem centre, because the fruit's own berry often blocks the gripper at the centre. That end is where the stem joins the vine, so on forked plants the target lies close to sibling stems. Everything else stays as in potential_v3, including `r_grasp` 50 and the shaping discount 0.992: the nearest-stem distance, offset and id (and with them `r_red`, the privileged observation, the 3 cm close bonus and the 5 cm `r_col` grace), the in-box term and the unripe in-box penalty still use the stem centres, and the pick credit (both fingers on one ripe stem, berry moved less than 5 cm) is unchanged. So only the sum `r_red + r_alignment` follows the vine-end target. The rule needs capsule or cylinder stems on fruit with a berry geom and raises an error otherwise. Like potential_v3b it needs a fresh run, and its returns are not comparable with potential_v3's. `--reward-mode potential_v3pro` is potential_v3 unchanged plus two task terms (not shaping) that each pay only a new best-so-far, so hovering, retreating and coming back, or cycling the jaws earn nothing after the first visit: `r_progress` pays 100 per metre of new best min(d + rho) to the centres of the ripe stems not yet credited (the same distance as v3's shaping); it pays nothing while empty jaws are closed (the record still moves, so closed travel is forfeited), and it restarts at each credit, so a pick is never taxed when the next fruit is farther away. `r_ready` pays up to 10 per ripe fruit per episode for bringing that fruit's stem towards and into the gripper box of the in-box term with the jaws fully open, while no unripe stem and no other ripe stem is in the box and the berry is within the 5 cm credit gate: a new lowest gap g between the stem centre and the box, starting at 3 cm, pays 10 x (previous best - g) / 3 cm. Both are logged as their own columns (`r_progress`, `r_ready`, only in this mode) and count in `episode_reward`. Like the other v3 variants it needs a fresh run. A `--resume` continues from the configuration stored in the checkpoint; when it changes the evaluation protocol (e.g. `--randomize-domain`), the previous `best.pt` is kept as `best_before_step<N>.pt` and a new best is tracked. Evaluate a checkpoint:

```bash
.venv311/Scripts/python -m student_rl.evaluate_multicam --agent student_rl.algorithms.drm_agent --checkpoint fruit-gym/student_rl/runs/<run>/best.pt --episodes 10
.venv311/Scripts/python -m student_rl.evaluate --agent student_rl.algorithms.drm_agent --checkpoint <single-camera run>/best.pt --camera wrist1 --episodes 10
```

The official evaluator gives the plug-in one unnamed image, so the plug-in cannot see which `--camera` was chosen: always pass the camera the checkpoint was trained on. It refuses a non-`wrist1` checkpoint unless `DRM_AGENT_CAMERA` names that camera, refuses two-camera checkpoints, and refuses checkpoints trained with a non-default `--physics-dt`; `evaluate_multicam` reads the cameras and `physics_dt` from the checkpoint.

To test what a finished run has learned, `student_rl.evaluate_record` plays the run's `best.pt` (or `--checkpoint`) like `evaluate_multicam`, with the run's own episode limit, and writes the results and a full-resolution third-person video (2880x2160, 8x anti-aliasing: the largest 4:3 frame at 4K height, which keeps the zoom-A framing) to `<run>/evaluations/<timestamp>_<checkpoint>/`: `summary.json` (scores, checkpoint and its step, every environment setting, video settings, command), `episodes.csv`, `steps_epNNN.csv` (per step: action, reward and its terms, fruit counts, gripper position) and `epNNN.mp4`. Full resolution is slow and uses GPU memory, so run it after training rather than next to a training run: on the RTX 3050 laptop one 2500-step episode takes ~13 min instead of ~4, the video is ~125 MB and the process peaks at ~1.3 GB of GPU memory. `--video-size`, `--video-episodes` and `--codec h264` (more detail, ~7x larger files, Windows only) change the trade-off. The training videos cost ~1.5 min per evaluation (~3% of training time at one evaluation per 20k steps) and ~12 MB each; `--video-every 5` cuts that to a fifth.

```bash
python fruit-gym/student_rl/evaluate_record.py --run fruit-gym/student_rl/runs/<run>    # works from any folder
python fruit-gym/student_rl/evaluate_record.py --run fruit-gym/student_rl/runs/<run> --checkpoint fruit-gym/student_rl/runs/<run>/checkpoint.pt --episodes 3
```

While it runs, a live window shows the evaluation as large as the screen allows (resizable or maximisable; the 2880x2160 frames are scaled to it). Type `v` in the terminal to close or reopen it, or use `--no-show` to start without it; the files are written either way.
