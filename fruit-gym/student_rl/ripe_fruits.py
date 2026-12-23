"""Random fruit scenes for the evaluator (evaluate_record --ripe-fruits and --green-fruits).

RandomFruits wraps an evaluation environment. In every episode the red fruits are in other
places, and there are exactly as many ripe and green fruits as asked for:

  1. The plants of a stage-1 scene hang at new random places: around the centre of the trained
     cluster, with the scene's own spread (object_positions.position_deviation_std). With
     --randomize-domain they already hang at random, so they stay where they are.
  2. The ripe fruits are drawn at random from all berries whose stem the gripper may go to, on
     different plants as long as there are enough (as in the trained scene), so that they do not
     hang side by side on one plant. Without a number, the scene's own is kept (4 in stage 1).
  3. With a number for the green fruits, that many of the other berries stay, all plain green,
     and the rest is taken away exactly like a picked fruit (invisible, no contact); a plant
     left without fruit goes too. Without a number, every other berry stays: the ones that were
     ripe turn green, the others keep their colour.

After the plants have settled, a scene with a ripe stem outside the gripper's reach is drawn
again. Everything follows from the reset seed: the same seed gives the same scene. The light, sky,
table, leaves, cameras and the arm's start are those of the scene, and training never uses this.
"""

from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np

from fruit_gym.envs.constants import ripe_mats
from fruit_gym.envs.indexing import index_fruits_and_stems
from fruit_gym.envs.mujoco_utils import set_inactive_properties_recursive
from fruit_gym.envs.reward import init_potentials
from fruit_gym.randomisers.base import Randomiser
from fruit_gym.randomisers.factory import build_randomisers

RIPE_FRUIT_CHOICES = (1, 2, 3, 4, 5)
GREEN_FRUIT_CHOICES = tuple(range(16))  # with 5 ripe ones: the 20 berries of the stage-1 scenes
# clearly green ones only: the scenes' pale materials u1-u3 are partly red, so a berry turned unripe
# would still look half ripe, and g1 looks almost white (the random scenes of x02_bush_random.yaml and
# the final test also use g1)
GREEN_MATERIALS = ("g2", "g3")
MAX_REDRAWS = 50


def _check(name: str, value, choices) -> None:
    if value is not None and (isinstance(value, bool) or value not in choices):
        raise ValueError(f"the number of {name} fruits must be {choices[0]} to {choices[-1]}, got {value!r}")


def _in_reach(u, stems: np.ndarray) -> np.ndarray:
    """For each stem position: may the gripper go there?"""
    low, high = u._CARTESIAN_BOUNDS
    return np.all((stems >= low) & (stems <= high), axis=-1)


class FruitLayout(Randomiser):
    """The model pass of RandomFruits; it runs last, after the scene's own randomisers."""

    affects_spec = False
    needs_ctx = False

    def __init__(self, env, ripe: int | None, green: int | None):
        self._env = env
        self.ripe, self.green = ripe, green
        self.redraw = 0  # how many scenes were already drawn for this reset seed
        self.removed: tuple[int, ...] = ()

    def apply(self, *, spec, model, data, rng, ctx=None) -> None:
        # `rng` is the scene's generator (always the same numbers in a stage-1 scene): it is not used
        own = np.random.default_rng([int(self._env.np_random_seed), 5, self.redraw])
        plants = [b for b in range(1, model.nbody) if model.body_parentid[b] == 0
                  and model.body(b).name.startswith("vine") and "leaves" not in model.body(b).name]
        if not self._env.randomize_domain:
            spread = self._env.cfg["domain_randomization"]["object_positions"]["position_deviation_std"]
            model.body_pos[plants] = model.body_pos[plants].mean(axis=0) + own.normal(0.0, spread, (len(plants), 3))

        fruits, was_ripe, _, _ = index_fruits_and_stems(model, ripe_mats=ripe_mats)
        n_green = self.green or 0
        n_ripe = self.ripe if self.ripe is not None else min(len(was_ripe), len(fruits) - n_green)
        if n_ripe + n_green > len(fruits):
            raise ValueError(f"the scene has only {len(fruits)} fruits; "
                             f"cannot have {n_ripe} ripe and {n_green} green ones")
        keys = sorted(fruits, key=int)
        order = [keys[i] for i in own.permutation(len(keys))]
        mujoco.mj_kinematics(model, data)  # where the stems hang before they settle
        reach = dict(zip(order, _in_reach(self._env, np.array([data.geom_xpos[fruits[k].stem_geom] for k in order]))))
        turn, seen = {}, {}  # 0 for the first berry in reach of each plant, 1 for the second, ...
        for k in (k for k in order if reach[k]):
            plant = int(model.body_rootid[fruits[k].fruit_body])
            turn[k] = seen[plant] = seen.get(plant, -1) + 1
        ripe = sorted(order, key=lambda k: turn.get(k, len(order)))[:n_ripe]  # stable: random among equals
        others = [k for k in order if k not in ripe]
        green, removed = (others, []) if self.green is None else (others[:n_green], others[n_green:])

        red_ids = [model.material(name).id for name in sorted(ripe_mats)]
        green_ids = [model.material(name).id for name in GREEN_MATERIALS]
        for key in ripe:
            if key not in was_ripe:
                model.geom_matid[fruits[key].fruit_geoms] = own.choice(red_ids)
        for key in green:
            if self.green is not None or key in was_ripe:
                model.geom_matid[fruits[key].fruit_geoms] = own.choice(green_ids)

        for key in removed:  # as mujoco_utils.hide_fruit_by_instance does with a picked fruit
            for gid in (*fruits[key].fruit_geoms, *fruits[key].calyx_geoms, fruits[key].stem_geom):
                model.geom_group[gid], model.geom_rgba[gid, 3] = 3, 0.0
                model.geom_contype[gid] = model.geom_conaffinity[gid] = 0
        kept = {int(model.body_rootid[fruits[k].fruit_body]) for k in (*ripe, *green)}
        for plant in plants:
            if plant not in kept:
                set_inactive_properties_recursive(model, plant)
        for key in removed:  # indexed as unripe until RandomFruits forgets them: never as ripe
            model.geom_matid[fruits[key].fruit_geoms] = green_ids[0]
        self.removed = tuple(int(k) for k in removed)


class RandomFruits(gym.Wrapper):
    """Every episode: `ripe` ripe and `green` green fruits (None: as in the scene) in random places."""

    def __init__(self, env: gym.Env, ripe: int | None = None, green: int | None = None):
        _check("ripe", ripe, RIPE_FRUIT_CHOICES)
        _check("green", green, GREEN_FRUIT_CHOICES)
        super().__init__(env)
        u = env.unwrapped
        needed = (ripe or 1) + (green or 0)
        counts = u.cfg["domain_randomization"]["objects_count"]
        if u.randomize_domain and counts["min_fruits"] < needed:  # plants; each has at least one berry
            counts["min_fruits"], counts["max_fruits"] = needed, max(needed, counts["max_fruits"])
            u._randomisers = build_randomisers(u.cfg, xml_dir=u.xml_path)
        self.layout = FruitLayout(u, ripe, green)
        u._randomisers = [*u._randomisers, self.layout]

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        u = self.unwrapped
        self.layout.redraw = 0
        observation, info = self.env.reset(seed=seed, options=options)
        while True:
            self._forget_removed(u)
            stems = np.array([u.data.geom_xpos[u.fruit_instances[i].stem_geom] for i in u.red_blocks])
            if np.all(_in_reach(u, stems)):
                return observation, info
            self.layout.redraw += 1
            if self.layout.redraw > MAX_REDRAWS:
                raise RuntimeError(f"no scene with every ripe fruit in reach in {MAX_REDRAWS} redraws")
            observation, info = self.env.reset()  # still set by the seed: it draws the next scene

    def _forget_removed(self, u) -> None:
        """The environment indexed the removed berries as unripe fruit; they are not there."""
        gone = set(self.layout.removed)
        if not gone:
            return
        for i in gone:
            u.stem_to_fruit.pop(int(u.fruit_instances.pop(i).stem_geom), None)
            u.green_positions.pop(i, None)
        u.unripe_ids = [i for i in u.unripe_ids if i not in gone]
        u.green_blocks = [i for i in u.green_blocks if i not in gone]
        if u.reward_cfg.use_potential_rewards:
            init_potentials(u)
