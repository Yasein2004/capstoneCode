from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from student_rl.evaluate import evaluate, load_agent, validate_action


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ACTION_SPACE = gym.spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
OBSERVATION_SPACE = gym.spaces.Dict(
    {
        "image": gym.spaces.Box(0, 255, shape=(2, 2, 3), dtype=np.uint8),
        "state": gym.spaces.Box(-np.inf, np.inf, shape=(18,), dtype=np.float32),
    }
)


class _Agent:
    def __init__(self, action=None):
        self.action = np.zeros(5, dtype=np.float32) if action is None else action
        self.reset_count = 0
        self.deterministic_values = []

    def reset(self):
        self.reset_count += 1

    def act(self, observation, deterministic):
        assert set(observation) == {"image", "state"}
        self.deterministic_values.append(deterministic)
        return self.action


class _TwoStepEnv:
    action_space = ACTION_SPACE
    observation_space = OBSERVATION_SPACE

    def __init__(self):
        self.closed = False
        self.seeds = []
        self._step = 0

    @staticmethod
    def _observation():
        return {
            "image": np.zeros((2, 2, 3), dtype=np.uint8),
            "state": np.zeros(18, dtype=np.float32),
        }

    def reset(self, *, seed=None):
        self.seeds.append(seed)
        self._step = 0
        return self._observation(), {}

    def step(self, action):
        assert action.dtype == np.float32
        self._step += 1
        done = self._step == 2
        info = {
            "success": done,
            "ripe_fruits_picked": 2 if done else 0,
            "unripe_fruits_picked": 1 if done else 0,
        }
        return self._observation(), 1.5, done, False, info

    def close(self):
        self.closed = True


def test_load_agent_uses_documented_factory(monkeypatch):
    expected = _Agent()
    calls = []

    def create_agent(observation_space, action_space, seed, checkpoint=None):
        calls.append((observation_space, action_space, seed, checkpoint))
        return expected

    monkeypatch.setitem(
        sys.modules,
        "student_test_agent",
        SimpleNamespace(create_agent=create_agent),
    )

    result = load_agent(
        "student_test_agent",
        OBSERVATION_SPACE,
        ACTION_SPACE,
        23,
        checkpoint="model.ckpt",
    )

    assert result is expected
    assert calls == [(OBSERVATION_SPACE, ACTION_SPACE, 23, "model.ckpt")]


@pytest.mark.parametrize(
    ("module", "message"),
    [
        (SimpleNamespace(), "create_agent"),
        (SimpleNamespace(create_agent=lambda *args, **kwargs: SimpleNamespace(act=lambda *args: 0)), "reset"),
        (SimpleNamespace(create_agent=lambda *args, **kwargs: SimpleNamespace(reset=lambda: None)), "act"),
    ],
)
def test_load_agent_rejects_incomplete_plugins(monkeypatch, module, message):
    monkeypatch.setitem(sys.modules, "incomplete_agent", module)

    with pytest.raises(ValueError, match=message):
        load_agent("incomplete_agent", OBSERVATION_SPACE, ACTION_SPACE, 0)


def test_load_agent_reports_missing_module():
    with pytest.raises(ValueError, match="could not import"):
        load_agent("student_rl.algorithms.does_not_exist", OBSERVATION_SPACE, ACTION_SPACE, 0)


@pytest.mark.parametrize(
    ("action", "message"),
    [
        (np.zeros(4), "shape"),
        (np.array([0, 0, 0, 0, np.nan]), "non-finite"),
        (np.array([0, 0, 0, 0, 1.01]), "bounds"),
        (np.array([0, 0, 0, 0, 1.0 + 1e-8]), "bounds"),
    ],
)
def test_validate_action_rejects_invalid_policy_output(action, message):
    with pytest.raises(ValueError, match=message):
        validate_action(action, ACTION_SPACE)


def test_validate_action_converts_to_float32_without_clipping():
    action = validate_action([0, 0.25, -0.5, 0.75, 1], ACTION_SPACE)

    assert action.dtype == np.float32
    np.testing.assert_array_equal(action, [0, 0.25, -0.5, 0.75, 1])


def test_evaluate_collects_seeded_records_and_closes_environment():
    env = _TwoStepEnv()
    agent = _Agent()

    records, summary = evaluate(
        agent,
        env,
        episodes=2,
        base_seed=30,
        deterministic=False,
    )

    assert env.closed is True
    assert env.seeds == [30, 31]
    assert agent.reset_count == 2
    assert agent.deterministic_values == [False] * 4
    assert records == [
        {
            "type": "episode",
            "episode": 0,
            "seed": 30,
            "return": 3.0,
            "raw_return": 3.0,
            "length": 2,
            "success": True,
            "ripe_fruits_picked": 2,
            "unripe_fruits_picked": 1,
        },
        {
            "type": "episode",
            "episode": 1,
            "seed": 31,
            "return": 3.0,
            "raw_return": 3.0,
            "length": 2,
            "success": True,
            "ripe_fruits_picked": 2,
            "unripe_fruits_picked": 1,
        },
    ]
    assert summary == {
        "type": "summary",
        "episodes": 2,
        "mean_return": 3.0,
        "mean_raw_return": 3.0,
        "mean_length": 2.0,
        "successes": 2,
        "success_rate": 1.0,
        "ripe_fruits_picked": 4,
        "unripe_fruits_picked": 2,
    }


def test_evaluate_closes_environment_when_agent_action_fails():
    env = _TwoStepEnv()
    agent = _Agent(action=np.zeros(4))

    with pytest.raises(ValueError, match="shape"):
        evaluate(agent, env, episodes=1, base_seed=0, deterministic=True)

    assert env.closed is True


def test_evaluate_rejects_invalid_episode_count_and_closes_environment():
    env = _TwoStepEnv()

    with pytest.raises(ValueError, match="episodes"):
        evaluate(_Agent(), env, episodes=0, base_seed=0, deterministic=True)

    assert env.closed is True


def test_module_help():
    result = subprocess.run(
        [sys.executable, "-m", "student_rl.evaluate", "--help"],
        cwd=PROJECT_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=30,
    )

    assert result.returncode == 0, result.stdout
    assert "--agent" in result.stdout
    assert "--randomize-domain" in result.stdout
    assert "--stochastic" in result.stdout


def test_random_agent_cli_short_rollout_without_ml_framework():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "student_rl.evaluate",
            "--episodes",
            "1",
            "--episode-limit",
            "1",
            "--resolution",
            "24",
        ],
        cwd=PROJECT_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout
    lines = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert [line["type"] for line in lines] == ["episode", "summary"]
    assert lines[0]["length"] == 1
    assert lines[1]["episodes"] == 1
