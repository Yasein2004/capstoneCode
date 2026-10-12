import importlib

from gymnasium.envs.registration import registry


def test_registered_environment_ids():
    import fruit_gym  # noqa: F401

    expected = {
        "PickStrawbEnv-v1",
        "PickMultiStrawbEnv-v1",
        "PickMultiStrawbEnvOld-v1",
        "PickMultiStrawbPhysicsEnv-v1",
        "PickMultiStrawbHardEnv-v1",
    }

    assert expected.issubset(registry.keys())


def test_envs_package_imports_without_teleop_extras():
    importlib.import_module("fruit_gym.envs")
