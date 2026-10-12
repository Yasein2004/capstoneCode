from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised on Python < 3.11
    import tomli as tomllib


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_pyproject():
    return tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())


def test_test_extra_installs_pytest():
    pyproject = load_pyproject()

    assert "pytest" in pyproject["project"]["optional-dependencies"]["test"]


def test_package_data_globs_cover_runtime_assets():
    pyproject = load_pyproject()
    package_data = pyproject["tool"]["setuptools"]["package-data"]["fruit_gym"]

    expected_assets = {
        "configs/multi_strawb.yaml",
        "envs/xmls/scene.xml",
        "envs/xmls/assets/strawberry.obj",
        "envs/xmls/assets/textures/strawberry.png",
        "envs/xmls/assets/textures/skyboxes/field.png",
        "envs/xmls/table_textures/Table.png",
        "envs/xmls/textures/strawberry.png",
        "envs/xmls/textures/skyboxes/field.png",
        "envs/xmls/textures_small/strawberry.png",
        "envs/xmls/textures_small/skyboxes/field.png",
    }

    matched_assets = set()
    for pattern in package_data:
        for path in (PROJECT_ROOT / "fruit_gym").glob(pattern):
            matched_assets.add(path.relative_to(PROJECT_ROOT / "fruit_gym").as_posix())

    assert expected_assets.issubset(matched_assets)
