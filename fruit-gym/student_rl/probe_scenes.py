"""
probe_scenes.py - make the fixed 512 inputs of the dormancy measurements for runs in random scenes.

The inputs of student_rl/probe.py are samples from one run's replay. The file of the fixed scene
(probe_x02_bush_2cam.npz) shows one background and one bush, which a run in random scenes never sees, so
random runs need inputs from their own kind of scenes. No finished run has enough of them: a training
sees few random looks at its start. Here a trained network plays new episodes instead, with its
exploration noise as in the training, in fully random scenes with every background equally often. The
episodes are stored like replay files, and probe.build_probe takes the samples from them.

Make the file once, before the first run of an experiment, and never replace it: all runs must measure the
same inputs. From fruit-gym/ (GPU, about 45 minutes; the run directory is only read, and it must not be
training):

    python -m student_rl.probe_scenes --run student_rl/runs/<run_dir>    # -> probes/probe_x02_bush_natural_2cam.npz

A new randomised run on the bush then uses it by itself (probe.RANDOM_PROBES).
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch  # before any environment exists: MuJoCo then renders on the NVIDIA GPU

from student_rl import easy_start, probe
from student_rl.checkpointing import default_device, load_for_inference
from student_rl.drm_adapter import observation_to_arrays
from student_rl.train_env import TrainEnvConfig, make_train_env

SCENE = "x02_bush_natural"
FIRST_SEED = 300_000  # used by nothing else: evaluations 100,000 on, final test 210,000 on, training 1,000,000 on
SCENES = 44           # probe.build_probe leaves out the 3 oldest files and the newest: 40 episodes give samples
STEPS = 500           # per episode


def record(agent, step: int, env, cameras, folder: Path, scenes: int) -> list[dict]:
    """Play `scenes` fully random scenes, the backgrounds in turn, and store each one as a replay file
    (<time>_<index>_<length>.npz, entry 0 = the reset). Returns one dict per episode."""
    facts, backgrounds = [], easy_start.backgrounds_of(env)[0]
    for k in range(scenes):
        torch.manual_seed(FIRST_SEED + k)  # the exploration noise
        observation, info = env.reset(seed=FIRST_SEED + k, options={"places": 1.0, "random_look": True,
                                                                    "background": k % backgrounds})
        data = {key: [] for key in probe.ARRAY_KEYS}
        action, done = np.zeros(env.action_space.shape, np.float32), False
        while True:
            pixels, state = observation_to_arrays(observation, cameras)
            for key, value in zip(probe.ARRAY_KEYS, (pixels, state, action)):
                data[key].append(value)
            if done:
                break
            with torch.no_grad():
                action = agent.act(pixels, step, eval_mode=False, obs_sensor=state)
            action = np.clip(np.asarray(action, np.float32), -1.0, 1.0)
            observation, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        length = len(data["action"]) - 1
        np.savez_compressed(folder / f"scene{k:05d}_{k}_{length}.npz", **{key: np.array(v) for key, v in data.items()})
        u = env.unwrapped
        facts.append({"seed": FIRST_SEED + k, "background": u._last_reset_stats.get("background", ""),
                      "ripe": len(u.red_blocks), "ripe_picked": int(info.get("ripe_fruits_picked", 0)), "steps": length})
        print("  scene {:2d} of {}: {background}, {ripe} ripe, {ripe_picked} picked, {steps} steps".format(
            k + 1, scenes, **facts[-1]), flush=True)
    return facts


def make(run_dir: Path, out: Path, scenes: int = SCENES, steps: int = STEPS, n: int = 512) -> dict:
    """Record the scenes with the run's last checkpoint, take n samples and save them; returns the probe."""
    agent, checkpoint = load_for_inference(run_dir / "checkpoint.pt", default_device())
    cameras, step = tuple(checkpoint["meta"]["cameras"]), int(checkpoint["step"])
    env = make_train_env(TrainEnvConfig(seed=FIRST_SEED, episode_limit=steps, cameras=cameras, randomize_domain=True,
                                        scene=SCENE))
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / "buffer").mkdir()
        try:
            facts = record(agent, step, env, cameras, folder / "buffer", scenes)
        finally:
            env.close()
        config = {"cameras": list(cameras), "scene": SCENE, "randomize_domain": True}
        (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
        result = probe.build_probe(folder, n=n, episodes=scenes, seed=0)
    result["meta"].update(source_run=run_dir.name, source_run_path=str(run_dir), source_step=step,
                          source_scenes=facts)
    result["sha256"] = probe.save_probe(result, out)
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Make the fixed inputs of the dormancy measurements for runs in random "
                                             "scenes (about 45 minutes).")
    ap.add_argument("--run", type=Path, required=True,
                    help="run directory whose checkpoint.pt plays the scenes; a run that is not training now")
    ap.add_argument("--out", type=Path, default=probe.HERE / probe.RANDOM_PROBES[SCENE],
                    help="output file (default: the trainer's default for new random runs)")
    args = ap.parse_args(argv)
    run_dir, out = args.run.resolve(), args.out.resolve()
    if out.exists():
        raise SystemExit(f"error: {out} exists. Runs may have measured it, so it is never replaced; give a new file a "
                         "new name with --out")
    if not (run_dir / "checkpoint.pt").is_file():
        raise SystemExit(f"error: no checkpoint.pt in {run_dir}")
    start = time.time()
    print(f"playing {SCENES} random scenes ({SCENE}) with the network of {run_dir.name}")
    result = make(run_dir, out)
    meta = result["meta"]
    used = {name.split("_")[1] for name in meta["files"]}
    counts = Counter(f["background"] for k, f in enumerate(meta["source_scenes"]) if str(k) in used)
    print(f"{meta['n']} samples from {meta['episodes']} scenes: " + ", ".join(f"{b} {c}" for b, c in sorted(counts.items())))
    print(f"wrote {out} in {(time.time() - start) / 60:.0f} minutes\nsha256 {result['sha256']}")


if __name__ == "__main__":
    main()
