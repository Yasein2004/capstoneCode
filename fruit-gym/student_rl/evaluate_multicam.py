"""Evaluator for agents that use more than one wrist camera.

Same seeding (episode i resets with seed + i), action validation and JSON records as
``python -m student_rl.evaluate``; only the environment differs (train_env.make_train_env
with the requested cameras and the dense environment reward, so returns are comparable
with the official evaluator). Results are not produced by the official one-camera tool,
so label them as such.

    python -m student_rl.evaluate_multicam --agent student_rl.algorithms.drm_agent \
        --checkpoint <run>/best.pt --episodes 10 [--randomize-domain]
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence

import torch  # before the first env.reset, so MuJoCo renders on the NVIDIA GPU

from .evaluate import build_parser, evaluate, load_agent
from .train_env import CAMERAS, TrainEnvConfig, make_train_env, new_random_scene


def _checkpoint_env_kwargs(checkpoint) -> dict:
    if checkpoint is None:
        return {}
    try:
        meta = torch.load(checkpoint, map_location="cpu", weights_only=True).get("meta", {})
    except Exception:  # noqa: BLE001 - not a format-2 checkpoint; the plug-in reports that properly
        return {}
    return dict(meta.get("env_kwargs", {}), cameras=meta.get("cameras"),
                scene=meta.get("env_config", {}).get("scene", "original"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    parser.prog = "python -m student_rl.evaluate_multicam"
    parser.add_argument("--cameras", nargs="+", default=None, choices=list(CAMERAS),
                        help="default: the cameras recorded in the checkpoint, else both")
    parser.add_argument("--physics-dt", type=float, default=None,
                        help="default: the value recorded in the checkpoint, else 0.001")
    args = parser.parse_args(argv)
    if args.camera != "wrist1":
        parser.error("use --cameras (one or more) instead of --camera")

    recorded = _checkpoint_env_kwargs(args.checkpoint)
    cameras = args.cameras or recorded.get("cameras") or list(CAMERAS)
    physics_dt = args.physics_dt if args.physics_dt is not None else recorded.get("physics_dt", 0.001)
    scene = recorded.get("scene", "original")  # with --randomize-domain: the random scenes built on it
    if args.randomize_domain and not recorded.get("randomize_domain"):  # trained on the fixed scene
        scene = new_random_scene(scene)
    config = TrainEnvConfig(
        seed=args.seed,
        episode_limit=args.episode_limit,
        cameras=tuple(cameras),
        resolution=args.resolution,
        randomize_domain=args.randomize_domain,
        reward_mode="dense",
        physics_dt=physics_dt,
        scene=scene,
    )
    if recorded.get("randomize_domain") and not args.randomize_domain:  # stderr: stdout holds only the JSON records
        print("warning: this run was trained with --randomize-domain, but it is tested on its stage-1 scene with "
              "the background campus, which runs with the 5 natural backgrounds never see; add --randomize-domain to "
              "test it on random scenes (and --episode-limit 2000, the run's own limit)", file=sys.stderr)
    env = make_train_env(config)
    try:
        agent = load_agent(args.agent, env.observation_space, env.action_space, args.seed,
                           checkpoint=str(args.checkpoint) if args.checkpoint is not None else None)
    except Exception:
        env.close()
        raise
    records, summary = evaluate(agent, env, episodes=args.episodes, base_seed=args.seed,
                                deterministic=args.deterministic)
    summary["evaluator"] = "student_rl.evaluate_multicam"
    summary["env_kwargs"] = config.env_kwargs()
    for record in records:
        print(json.dumps(record, sort_keys=True))
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
