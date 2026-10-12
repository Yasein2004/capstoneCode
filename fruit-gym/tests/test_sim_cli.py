from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from fruit_gym import sim

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 only
    import tomli as tomllib


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_parser_defaults_to_deterministic_hard_simulator():
    args = sim.build_parser().parse_args([])

    assert sim.ENV_ID == "PickMultiStrawbHardEnv-v1"
    assert args.seed == 17
    assert args.camera == "wrist1"
    assert args.randomize_domain is False


def test_parser_accepts_launcher_options():
    args = sim.build_parser().parse_args(
        [
            "--camera",
            "front",
            "--seed",
            "23",
            "--resolution",
            "128",
            "--window-size",
            "512",
            "--fps",
            "30",
            "--move-scale",
            "0.25",
            "--yaw-scale",
            "0.75",
            "--randomize-domain",
        ]
    )

    assert args.camera == "front"
    assert args.seed == 23
    assert args.resolution == 128
    assert args.window_size == 512
    assert args.fps == 30
    assert args.move_scale == 0.25
    assert args.yaw_scale == 0.75
    assert args.randomize_domain is True


@pytest.mark.parametrize(
    "arguments",
    [
        ["--seed", "-1"],
        ["--resolution", "0"],
        ["--window-size", "0"],
        ["--fps", "0"],
        ["--move-scale", "0"],
        ["--move-scale", "1.1"],
        ["--yaw-scale", "-0.1"],
    ],
)
def test_parser_rejects_invalid_numeric_options(arguments):
    with pytest.raises(SystemExit):
        sim.build_parser().parse_args(arguments)


def test_mouse_axis_uses_center_dead_zone_and_full_range():
    assert sim.mouse_axis(50, 100) == 0.0
    assert sim.mouse_axis(53, 100) == 0.0
    assert sim.mouse_axis(0, 100) == pytest.approx(-1.0)
    assert sim.mouse_axis(100, 100) == pytest.approx(1.0)


def test_action_mapping_covers_mouse_keys_and_gripper_toggle():
    action = sim.build_action(
        (200, 0),
        (200, 200),
        forward=True,
        yaw_right=True,
        gripper_closed=True,
        move_scale=0.25,
        yaw_scale=0.75,
    )

    np.testing.assert_allclose(action, [0.25, 0.25, 0.25, -0.75, 1.0])
    assert action.dtype == np.float32

    idle = sim.build_action((100, 100), (200, 200))
    np.testing.assert_allclose(idle, [0.0, 0.0, 0.0, 0.0, -1.0])


def test_center_mouse_uses_window_center():
    positions = []
    fake_pygame = SimpleNamespace(
        mouse=SimpleNamespace(set_pos=positions.append),
    )
    screen = SimpleNamespace(get_size=lambda: (301, 199))

    sim._center_mouse(fake_pygame, screen)

    assert positions == [(150, 99)]


def test_wrist1_is_rotated_for_display_without_mutating_observation():
    observation = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    original = observation.copy()

    displayed = sim.image_for_display(observation, "wrist1")

    np.testing.assert_array_equal(displayed, observation[::-1, ::-1])
    np.testing.assert_array_equal(observation, original)
    assert sim.image_for_display(observation, "front") is observation


def test_module_help_does_not_require_a_pygame_window():
    result = subprocess.run(
        [sys.executable, "-m", "fruit_gym.sim", "--help"],
        cwd=PROJECT_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=30,
    )

    assert result.returncode == 0, result.stdout
    assert "--randomize-domain" in result.stdout
    assert "--window-size" in result.stdout


def test_launcher_closes_environment_and_pygame(monkeypatch):
    calls = {"pygame_quit": False, "make": None}

    class FakeSurface:
        def __init__(self, size):
            self._size = size

        def get_size(self):
            return self._size

    class FakeScreen(FakeSurface):
        def blit(self, surface, position):
            assert surface.get_size() == self.get_size()
            assert position == (0, 0)

    class FakeEnv:
        closed = False

        def reset(self, seed=None):
            return {
                "images": {"wrist1": np.zeros((8, 8, 3), dtype=np.uint8)}
            }, {}

        def close(self):
            self.closed = True

    fake_env = FakeEnv()
    fake_pygame = SimpleNamespace(
        QUIT=1,
        KEYDOWN=2,
        K_ESCAPE=3,
        K_q=4,
        K_SPACE=5,
        K_r=6,
        K_w=7,
        K_s=8,
        K_a=9,
        K_d=10,
        init=lambda: None,
        quit=lambda: calls.__setitem__("pygame_quit", True),
        display=SimpleNamespace(
            set_mode=lambda size: FakeScreen(size),
            set_caption=lambda caption: None,
            flip=lambda: None,
        ),
        time=SimpleNamespace(Clock=lambda: SimpleNamespace(tick=lambda fps: None)),
        surfarray=SimpleNamespace(
            make_surface=lambda frame: FakeSurface((frame.shape[0], frame.shape[1]))
        ),
        transform=SimpleNamespace(
            smoothscale=lambda surface, size: FakeSurface(size)
        ),
        event=SimpleNamespace(get=lambda: [SimpleNamespace(type=1)]),
        mouse=SimpleNamespace(set_pos=lambda position: None),
    )

    def fake_make(env_id, **kwargs):
        calls["make"] = (env_id, kwargs)
        return fake_env

    monkeypatch.setitem(sys.modules, "pygame", fake_pygame)
    monkeypatch.setattr(sim.gym, "make", fake_make)

    sim.run(sim.build_parser().parse_args(["--resolution", "8", "--window-size", "16"]))

    env_id, kwargs = calls["make"]
    assert env_id == "PickMultiStrawbHardEnv-v1"
    assert kwargs["randomize_domain"] is False
    assert kwargs["cameras"] == ["wrist1"]
    assert kwargs["ee_dof"] == 4
    assert fake_env.closed is True
    assert calls["pygame_quit"] is True


def test_package_metadata_exposes_simulator():
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())
    project = pyproject["project"]

    assert project["requires-python"] == ">=3.10"
    assert "packaging" in project["dependencies"]
    assert "pygame" in project["optional-dependencies"]["sim"]
    assert "pygame" in project["optional-dependencies"]["teleop"]
    assert project["scripts"]["fruit-gym-sim"] == "fruit_gym.sim:main"
