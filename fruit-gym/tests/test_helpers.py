from importlib.resources import files
from types import SimpleNamespace

import numpy as np

from fruit_gym.envs.reward import RewardConfig, _is_point_in_gripper_box


def test_reward_config_scales_can_be_overridden():
    scales = RewardConfig(reward_scales={"r_grasp": 12.0, "r_alive": -0.5}).scales()

    assert scales["r_grasp"] == 12.0
    assert scales["r_alive"] == -0.5
    assert "r_red" in scales


def test_gripper_box_uses_depth_bound():
    sites = {
        "left_pinch": SimpleNamespace(xpos=np.array([0.0, -0.02, 0.0])),
        "right_pinch": SimpleNamespace(xpos=np.array([0.0, 0.02, 0.0])),
        "long_pinch": SimpleNamespace(xmat=np.eye(3).reshape(-1)),
    }
    env = SimpleNamespace(data=SimpleNamespace(site=lambda name: sites[name]))

    assert _is_point_in_gripper_box(env, np.array([0.0, 0.0, 0.018]))
    assert not _is_point_in_gripper_box(env, np.array([0.0, 0.0, 0.0195]))


def test_package_assets_are_available():
    package_root = files("fruit_gym")
    expected = [
        "configs/multi_strawb.yaml",
        "configs/strawb_hanging.yaml",
        "envs/xmls/scene.xml",
        "envs/xmls/mjmodel.xml",
        "envs/xmls/assets/strawberry.obj",
        "envs/xmls/textures/Strawberry_Normal.png",
    ]

    for relative_path in expected:
        assert package_root.joinpath(relative_path).is_file()
