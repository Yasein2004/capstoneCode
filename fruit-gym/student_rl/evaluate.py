"""Framework-neutral rollout evaluator for student agent plug-ins."""

from __future__ import annotations

import argparse
import importlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .env_factory import EnvConfig, make_env
from .returns import task_reward


def load_agent(module_name: str, observation_space, action_space, seed: int, checkpoint=None):
    """Import and construct an agent that follows the documented plug-in contract."""
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise ValueError(f"could not import agent module {module_name!r}") from exc

    factory = getattr(module, "create_agent", None)
    if not callable(factory):
        raise ValueError(f"agent module {module_name!r} must export create_agent(...)")

    agent = factory(observation_space, action_space, seed, checkpoint=checkpoint)
    for method_name in ("reset", "act"):
        if not callable(getattr(agent, method_name, None)):
            raise ValueError(f"agent returned by {module_name!r} must implement {method_name}()")
    return agent


def validate_action(action: Any, action_space) -> np.ndarray:
    """Convert a plug-in action to float32 and reject invalid policy output."""
    try:
        numeric = np.asarray(action, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("agent action must be convertible to float32") from exc

    if numeric.shape != action_space.shape:
        raise ValueError(f"agent action has shape {numeric.shape}; expected {action_space.shape}")
    if not np.all(np.isfinite(numeric)):
        raise ValueError("agent action contains non-finite values")
    if np.any(numeric < action_space.low) or np.any(numeric > action_space.high):
        raise ValueError("agent action is outside the environment action bounds")
    return numeric.astype(np.float32)


def evaluate(
    agent,
    env,
    *,
    episodes: int,
    base_seed: int,
    deterministic: bool,
    observer=None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run complete episodes and return JSON-compatible episode and summary records.

    "return" is the episode's sum of task_reward (student_rl/returns.py: the reward without its
    potential-based shaping), "raw_return" the sum of the rewards env.step returned. They differ
    only when the reward contains shaping; the dense reward used here by default has none.

    `observer` (optional) only watches, e.g. to record videos or per-step files: it gets
    on_reset(episode, seed, observation, info) after each reset, on_step(episode, step,
    action, observation, reward, terminated, truncated, info) after each step,
    on_episode_end(record) after each episode, and close() before the environment closes.
    """
    records: list[dict[str, Any]] = []
    try:
        if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes <= 0:
            raise ValueError("episodes must be a positive integer")
        if isinstance(base_seed, bool) or not isinstance(base_seed, int) or base_seed < 0:
            raise ValueError("base_seed must be a non-negative integer")
        for episode_index in range(episodes):
            observation, reset_info = env.reset(seed=base_seed + episode_index)
            agent.reset()
            if observer is not None:
                observer.on_reset(episode_index, base_seed + episode_index, observation, reset_info)
            episode_return = 0.0
            raw_return = 0.0
            episode_length = 0
            terminated = truncated = False
            final_info: dict[str, Any] = {}

            while not (terminated or truncated):
                action = validate_action(
                    agent.act(observation, deterministic=deterministic),
                    env.action_space,
                )
                observation, reward, terminated, truncated, final_info = env.step(action)
                episode_return += task_reward(reward, final_info)
                raw_return += float(reward)
                episode_length += 1
                if observer is not None:
                    observer.on_step(episode_index, episode_length, action, observation, reward,
                                     terminated, truncated, final_info)

            record = {
                "type": "episode",
                "episode": episode_index,
                "seed": base_seed + episode_index,
                "return": episode_return,
                "raw_return": raw_return,
                "length": episode_length,
                "success": bool(final_info.get("success", False)),
                "ripe_fruits_picked": int(final_info.get("ripe_fruits_picked", 0)),
                "unripe_fruits_picked": int(final_info.get("unripe_fruits_picked", 0)),
            }
            records.append(record)
            if observer is not None:
                observer.on_episode_end(record)
    finally:
        try:
            if observer is not None:
                observer.close()
        finally:
            env.close()

    summary = {
        "type": "summary",
        "episodes": len(records),
        "mean_return": float(np.mean([record["return"] for record in records])),
        "mean_raw_return": float(np.mean([record["raw_return"] for record in records])),
        "mean_length": float(np.mean([record["length"] for record in records])),
        "successes": sum(record["success"] for record in records),
        "success_rate": float(np.mean([record["success"] for record in records])),
        "ripe_fruits_picked": sum(record["ripe_fruits_picked"] for record in records),
        "unripe_fruits_picked": sum(record["unripe_fruits_picked"] for record in records),
    }
    return records, summary


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m student_rl.evaluate",
        description="Evaluate a framework-neutral agent plug-in in Fruit Gym.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--agent", default="student_rl.algorithms.random_agent")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--episodes", type=_positive_int, default=1)
    parser.add_argument("--seed", type=_non_negative_int, default=17)
    parser.add_argument("--camera", default="wrist1")
    parser.add_argument("--resolution", type=_positive_int, default=84)
    parser.add_argument("--episode-limit", type=_positive_int, default=1000)
    parser.add_argument("--randomize-domain", action="store_true")
    policy_mode = parser.add_mutually_exclusive_group()
    policy_mode.add_argument("--deterministic", dest="deterministic", action="store_true")
    policy_mode.add_argument("--stochastic", dest="deterministic", action="store_false")
    parser.set_defaults(deterministic=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = EnvConfig(
        seed=args.seed,
        episode_limit=args.episode_limit,
        camera=args.camera,
        resolution=args.resolution,
        randomize_domain=args.randomize_domain,
    )
    env = make_env(config)
    checkpoint = str(args.checkpoint) if args.checkpoint is not None else None
    try:
        agent = load_agent(
            args.agent,
            env.observation_space,
            env.action_space,
            args.seed,
            checkpoint=checkpoint,
        )
    except Exception:
        env.close()
        raise

    records, summary = evaluate(
        agent,
        env,
        episodes=args.episodes,
        base_seed=args.seed,
        deterministic=args.deterministic,
    )
    for record in records:
        print(json.dumps(record, sort_keys=True))
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
