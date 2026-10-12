from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 only
    import tomli as tomllib


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_student_workspace_is_in_package_discovery():
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())

    assert "student_rl*" in pyproject["tool"]["setuptools"]["packages"]["find"][
        "include"
    ]


def test_student_generated_outputs_are_ignored():
    ignored = (PROJECT_ROOT / ".gitignore").read_text().splitlines()

    assert "student_rl/runs/" in ignored
    assert "student_rl/checkpoints/" in ignored
    assert "student_rl/videos/" in ignored
