import os
import subprocess
import sys
import textwrap

import pytest


ENV_IDS = [
    "PickStrawbEnv-v1",
    "PickMultiStrawbEnv-v1",
    "PickMultiStrawbEnvOld-v1",
    "PickMultiStrawbPhysicsEnv-v1",
    "PickMultiStrawbHardEnv-v1",
]


def run_python_smoke(code: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    process = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=os.getcwd(),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    assert process.returncode == 0, process.stdout
    return process


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_env_reset_and_step_smoke(env_id):
    run_python_smoke(
        f"""
        import math
        import numpy as np
        import gymnasium as gym
        import fruit_gym

        env = gym.make(
            {env_id!r},
            image_obs=False,
            randomize_domain=False,
            cameras=["wrist1"],
            width=32,
            height=32,
            render_mode="rgb_array",
        )
        try:
            obs, info = env.reset(seed=0)
            assert "state" in obs
            for key in ("tcp_pose", "tcp_vel", "gripper_pos"):
                assert key in obs["state"], key
            action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
            result = env.step(action)
            assert len(result) == 5
            obs, reward, terminated, truncated, info = result
            assert "state" in obs
            assert math.isfinite(float(reward))
            assert isinstance(terminated, bool)
            assert isinstance(truncated, bool)
            assert isinstance(info, dict)
        finally:
            env.close()
        """
    )


def test_hard_env_image_observation_smoke():
    run_python_smoke(
        """
        import gymnasium as gym
        import fruit_gym

        env = gym.make(
            "PickMultiStrawbHardEnv-v1",
            image_obs=True,
            randomize_domain=False,
            cameras=["wrist1"],
            width=32,
            height=32,
            render_mode="rgb_array",
        )
        try:
            obs, info = env.reset(seed=0)
            image = obs["images"]["wrist1"]
            assert image.shape == (32, 32, 3)
            assert image.dtype.name == "uint8"
        finally:
            env.close()
        """
    )


def test_hard_env_randomized_reset_and_step_smoke():
    run_python_smoke(
        """
        import math
        import numpy as np
        import gymnasium as gym
        import fruit_gym

        env = gym.make(
            "PickMultiStrawbHardEnv-v1",
            image_obs=False,
            randomize_domain=True,
            cameras=["wrist1"],
            width=32,
            height=32,
            render_mode="rgb_array",
        )
        try:
            obs, info = env.reset(seed=1)
            assert "state" in obs
            action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
            obs, reward, terminated, truncated, info = env.step(action)
            assert math.isfinite(float(reward))
            assert isinstance(info, dict)
        finally:
            env.close()
        """,
        timeout=180,
    )
