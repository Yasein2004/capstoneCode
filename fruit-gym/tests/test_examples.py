import py_compile
from pathlib import Path


EXAMPLE_SCRIPTS = [
    Path("fruit_gym/test/gamepad_teleop.py"),
    Path("fruit_gym/test/keyboard_mouse_teleop.py"),
    Path("fruit_gym/test/phone_teleop.py"),
    Path("fruit_gym/test/vec_env_keyboard.py"),
]


def test_teleop_examples_compile():
    for script in EXAMPLE_SCRIPTS:
        py_compile.compile(str(script), doraise=True)


def test_examples_do_not_reference_removed_test_env():
    for script in EXAMPLE_SCRIPTS:
        assert "TestEnv" not in script.read_text()
