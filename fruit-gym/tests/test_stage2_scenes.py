"""The random scenes of stage 2 (--randomize-domain on the bush of stage 1).

configs/x02_bush_natural.yaml: the depth spread of the stage-1 bush, leaves that never cover or touch a
strawberry, every ripe fruit in reach and one in view, unripe berries without red, a level arm start,
5 natural backgrounds; and the easy start's wishes (env.reset options places, random_look, background).
The schedule itself and the lists of backgrounds are tested in test_easy_start.py.
"""

from pathlib import Path

import fruit_gym
import mujoco
import numpy as np
import pytest
import yaml
from PIL import Image

from fruit_gym.randomisers import LeavesOffFruit, LookRandomiser, RipeInReach
from fruit_gym.randomisers.factory import build_randomisers
from fruit_gym.randomisers.leaves import leaf_plant_roots, plant_geoms
from fruit_gym.randomisers.textures import _cross_to_strip
from student_rl import easy_start, scene_log
from student_rl.drm_adapter import FruitGymWrapper
from student_rl.train_env import CAMERAS, TrainEnvConfig, make_train_env

CONFIGS = Path(fruit_gym.__file__).resolve().parent / "configs"
FIVE = ["field_2.png", "field_3.png", "field_5.png", "forest.png", "park.png"]


def make(randomize_domain):
    return make_train_env(TrainEnvConfig(seed=17, episode_limit=2000, scene="x02_bush_natural", resolution=84,
                                         randomize_domain=randomize_domain, reward_mode="potential_v3pro"))


@pytest.fixture(scope="module")
def env():
    env = make(randomize_domain=True)
    yield env
    env.close()


@pytest.fixture(scope="module")
def stage_1():
    env = make(randomize_domain=False)
    env.reset(seed=17)
    yield env.unwrapped
    env.close()


def fruit_plants(u):
    return [b for b in range(1, u.model.nbody) if u.model.body_parentid[b] == 0
            and u.model.body(b).name.startswith("vine") and "leaves" not in u.model.body(b).name]


def plants(u):
    """What the scene's random stream decides: places of the fruit plants, colours and numbers."""
    return (u.model.body_pos[fruit_plants(u)].copy(),
            [int(u.model.geom_matid[u.fruit_instances[i].fruit_geoms[0]]) for i in sorted(u.fruit_instances)],
            len(leaf_plant_roots(u.model)))


def same_plants(a, b):
    return a[0].shape == b[0].shape and np.allclose(a[0], b[0], atol=1e-9) and a[1:] == b[1:]


def leaf_contacts(u):
    """Contacts between a leaf plant and anything that is not the same plant."""
    owner = {int(g): root for root in leaf_plant_roots(u.model).values() for g in plant_geoms(u.model, root)}
    pairs = [(int(c.geom1), int(c.geom2)) for c in u.data.contact[:u.data.ncon]]
    return [(u.model.geom(a).name, u.model.geom(b).name) for a, b in pairs if owner.get(a) != owner.get(b)]


def hidden_shares(u, size=168):
    """{(camera, fruit id): share of the berry that leaves cover} for the berries in view of each wrist
    camera.  Counted in pictures of object numbers, with and without the leaves (not with the geometry of
    the rules themselves)."""
    model, data = u.model, u.data
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, size)
    model.vis.global_.offheight = max(model.vis.global_.offheight, size)
    samples = int(model.vis.quality.offsamples)
    model.vis.quality.offsamples = 0  # smoothed edges would mix the object numbers
    renderer = mujoco.Renderer(model, size, size)
    model.vis.quality.offsamples = samples
    renderer.enable_segmentation_rendering()
    leaves = np.concatenate([[], *(plant_geoms(model, r) for r in leaf_plant_roots(model).values())]).astype(int)

    def picture(camera):
        renderer.update_scene(data, camera=camera)
        image = renderer.render()
        return np.where(image[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), image[..., 0], -1)

    shares = {}
    groups = model.geom_group[leaves].copy()
    for camera in ("wrist1", "wrist2"):
        with_leaves = picture(camera)
        model.geom_group[leaves] = 5
        without = picture(camera)
        model.geom_group[leaves] = groups
        for i, fruit in u.fruit_instances.items():
            berry = fruit.fruit_geoms[0]
            if (without == berry).sum() >= 10:
                shares[camera, i] = 1.0 - (with_leaves == berry).sum() / (without == berry).sum()
    renderer.close()
    return shares


# ---------------------------------------------------------------------------
# the settings file
# ---------------------------------------------------------------------------

def flat(tree, name=""):
    out = {}
    for key, value in tree.items():
        out.update(flat(value, f"{name}{key}.") if isinstance(value, dict) else {f"{name}{key}": value})
    return out


def test_settings_are_pinned():
    """Runs are resumed and evaluated by the scene's NAME, so the file of a run must never change: a
    new kind of random scenes needs a new file and a new name (train_env.RANDOM_SCENES).
    (x02_bush_natural.yaml is this file with 5 backgrounds: test_easy_start.py.)"""
    old, new = (flat(yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))["domain_randomization"])
                for name in ("multi_strawb.yaml", "x02_bush_random.yaml"))
    changed = {k: new[k] for k in new if new[k] != old.get(k) and not k.startswith("look.normal.")
               and k != "object_positions.places_plants"}
    assert changed == {
        "action_scale.pos_mult": 0.2, "action_scale.rot_mult": 0.2,
        "hard_mode.enabled": False, "robot_pose.rotation_enabled": False,
        "leaves_off_fruit.enabled": True, "ripe_in_reach.enabled": True, "ripe_in_reach.in_view": True,
        "object_positions.position_deviation_std": [0.02, 0.06, 0.06],
        "object_positions.places_centre": [0.029024, -0.003375, 0.044524],
        "strawberry_texture.materials": ["r1", "r2", "r3", "g1", "g2", "g3", "g1", "g2", "g3"],
    }
    gone = {k.split(".")[0] for k in old if k not in new}
    assert gone == {"floor", "hard_mode", "lighting", "robot_pose"}  # details of what is off or never used
    assert np.shape(new["object_positions.places_plants"]) == (11, 3)


@pytest.mark.parametrize("name", ["multi_strawb.yaml", "final_test.yaml"])
def test_other_random_scenes_have_none_of_the_new_rules(name, env):
    settings = yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))
    randomisers = build_randomisers(settings, xml_dir=env.unwrapped.xml_path)
    assert randomisers and not any(isinstance(r, (LookRandomiser, LeavesOffFruit, RipeInReach)) for r in randomisers)
    assert not any(r.options for r in randomisers)


# ---------------------------------------------------------------------------
# the scenes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed, options", [
    (3_000_000, None), (6_200_004, None), (100_004, None),  # the last two: without the rule, no ripe berry in view
    (3_000_022, None), (1_591_466_517, {"places": 0.2, "random_look": False}),
])
def test_ripe_fruit_is_in_reach_and_in_view_and_leaves_never_cover_or_touch(env, seed, options):
    u = env.unwrapped
    env.reset(seed=seed, options=options)
    model, data = u.model, u.data

    colours = {model.mat(int(model.geom_matid[f.fruit_geoms[0]])).name for f in u.fruit_instances.values()}
    assert colours <= {"r1", "r2", "r3", "g1", "g2", "g3"}
    low, high = u._CARTESIAN_BOUNDS
    stems = np.array([data.geom_xpos[u.fruit_instances[i].stem_geom] for i in u.red_blocks])
    assert len(stems) >= 2 and np.all((stems >= low) & (stems <= high))
    start = np.roll(u.initial_orientation / np.linalg.norm(u.initial_orientation), 1)
    assert abs(np.dot(data.mocap_quat[0] / np.linalg.norm(data.mocap_quat[0]), start)) > 1 - 1e-6  # level

    shares = hidden_shares(u)
    assert max(shares.values()) <= 0.1
    assert any(i in u.red_blocks for _, i in shares)  # a ripe berry is in view
    assert leaf_contacts(u) == []
    if options is not None:  # the normal look always has the table, the random look only sometimes
        assert model.geom("table").contype[0] == 1
    stats = u._last_reset_stats
    assert stats["background"] in FIVE
    assert stats["leaf_plants"] == len(leaf_plant_roots(model)) and stats["leaf_plants_hidden"] <= 1

    # and it stays like that: nothing is pushed out of anything in the first second
    leaves = np.concatenate([plant_geoms(model, r) for r in leaf_plant_roots(model).values()])
    before = data.geom_xpos[leaves].copy()
    for _ in range(20):
        env.step(np.zeros(env.action_space.shape, dtype=np.float32))
    assert np.linalg.norm(data.geom_xpos[leaves] - before, axis=1).max() < 0.01
    assert leaf_contacts(u) == []


def test_an_error_in_the_leaf_rule_costs_only_the_leaves(env, monkeypatch, capsys):
    def broken(*args):
        raise RuntimeError("odd scene")

    monkeypatch.setattr(LeavesOffFruit, "_place", broken)
    env.reset(seed=5)
    assert "the leaf rule failed (RuntimeError: odd scene)" in capsys.readouterr().out
    u = env.unwrapped
    leaves = np.concatenate([plant_geoms(u.model, r) for r in leaf_plant_roots(u.model).values()])
    assert not u.model.geom_contype[leaves].any() and not u.model.geom_rgba[leaves, 3].any()
    facts = scene_log.scene_facts(env, 5)
    assert facts["leaf_plants_hidden"] == facts["leaf_plants"] > 0
    env.step(np.zeros(env.action_space.shape, dtype=np.float32))


# ---------------------------------------------------------------------------
# the easy start's wishes, through the wrappers of the trainer
# ---------------------------------------------------------------------------

def test_wishes_reach_the_scene_and_last_one_reset(env, stage_1):
    u, trained = env.unwrapped, FruitGymWrapper(env, CAMERAS)
    trained.reset(seed=7)
    fully_random, sky = plants(u), u._last_reset_stats["background"]
    assert u._last_reset_stats["places"] == 1.0 and u._last_reset_stats["random_look"]

    # the normal look: the same plants in front of field_2, with the light and the table of stage 1
    trained.reset(seed=7, options={"places": 1.0, "random_look": False})
    assert same_plants(plants(u), fully_random) and u._last_reset_stats["background"] == "field_2.png"
    table, fixed_table = u.model.geom("table"), stage_1.model.geom("table")
    np.testing.assert_allclose(table.rgba, fixed_table.rgba, atol=1e-4)
    for name in ("light0", "table"):
        np.testing.assert_allclose(u.model.body(name).pos, stage_1.model.body(name).pos, atol=1e-4)
    for name in ("light_diffuse", "light_ambient", "light_specular"):
        np.testing.assert_allclose(getattr(u.model, name)[0], getattr(stage_1.model, name)[0], atol=1e-4)
    for name in ("diffuse", "ambient", "specular"):
        np.testing.assert_allclose(getattr(u.model.vis.headlight, name), getattr(stage_1.model.vis.headlight, name),
                                   atol=1e-4)
    picture = u.model.tex_data[:300_000].copy()  # the background is the first texture
    with Image.open(Path(u.xml_path) / "textures" / "skyboxes" / "campus.png") as image:  # stage 1 still has campus
        campus = _cross_to_strip(image.convert("RGB"), int(u.model.tex_width[0]), int(u.model.tex_height[0]))
    np.testing.assert_array_equal(stage_1.model.tex_data[:300_000], np.asarray(campus).reshape(-1)[:300_000])
    assert not np.array_equal(picture, stage_1.model.tex_data[:300_000])

    # a background of the list, and the places of the stage-1 scene
    look = next(r for r in u._randomisers if isinstance(r, LookRandomiser))
    assert [path.name for path in look.backgrounds] == FIVE and easy_start.backgrounds_of(env) == (5, 0)
    trained.reset(seed=7, options={"places": 0.0, "random_look": True, "background": 0})
    assert u._last_reset_stats["background"] == "field_2.png"
    np.testing.assert_array_equal(u.model.tex_data[:300_000], picture)
    ours, theirs = (m.model.body_pos[fruit_plants(m)] for m in (u, stage_1))
    n = min(len(ours), len(theirs))
    np.testing.assert_allclose(ours[:n], theirs[:n], atol=2e-4)

    # without wishes everything is fully random again
    trained.reset(seed=7)
    assert same_plants(plants(u), fully_random) and u._last_reset_stats["background"] == sky
    assert u._last_reset_stats["places"] == 1.0


def test_unknown_wishes_are_refused(env, stage_1):
    with pytest.raises(ValueError, match="do not know"):
        env.reset(seed=7, options={"place": 0.5})
    with pytest.raises(ValueError, match="do not know"):
        stage_1.reset(seed=17, options={"places": 0.5})
    for wrong in ({"places": 1.5}, {"background": 5}):
        with pytest.raises(ValueError):
            env.reset(seed=7, options=wrong)


def test_scene_facts_fill_the_log(env):
    env.reset(seed=11, options={"places": 0.6, "random_look": True, "background": 3})
    facts, u = scene_log.scene_facts(env, 11), env.unwrapped
    assert set(facts) == set(scene_log.COLUMNS) - {"frame", "split", "episode", "steps", "ripe_picked", "unripe_picked"}
    assert (facts["seed"], facts["places"], facts["random_look"]) == (11, 0.6, 1)
    assert facts["fruit_plants"] == len(fruit_plants(u)) and facts["berries"] == len(u.fruit_instances)
    assert facts["ripe"] == len(u.red_blocks) >= 2 and facts["attempts"] >= 1
