"""Every ripe fruit can be reached, one is in view and no plant hangs at the arm (the random scenes of
x02_bush_natural.yaml)."""

from __future__ import annotations

import mujoco
import numpy as np

from .base import Randomiser


class RipeInReach(Randomiser):
    """Draws the scene again when

      * a ripe stem hangs where the gripper may not go: such a fruit could never be picked, and the
        reward would still pull the arm towards it.  The final test and evaluate_record --ripe-fruits
        have the same rule;
      * (in_view) neither wrist camera has a ripe berry in its picture at the arm's start: the policy
        remembers nothing, so it could only search blindly.  Without this rule 3 of 10 fully random
        scenes were like that; in the final test it is 1 of 25;
      * (arm_gap) a fruit plant is nearer to the arm than this gap in metres.  The plants get their
        places without a look at the arm, which at that moment still stands 10 to 20 cm in front of its
        start: in 4 of 100 fully random scenes plants lay on the gripper before the episode began.
        None: no such check, as in x02_bush_random.yaml (the run of 2026-12-23, 06:33, keeps its
        scenes)."""

    affects_spec = False
    needs_ctx = False

    def __init__(self, in_view: bool = False, picture: float = 0.9, arm_gap: float | None = None):
        self.in_view = bool(in_view)
        self.picture = float(picture)  # the middle of the berry lies within this share of the picture
        self.arm_gap = None if arm_gap is None else float(arm_gap)

    def apply(self, *, spec, model, data, rng, ctx=None) -> None:
        pass

    def after_settle(self, env, rng) -> bool:
        model, data = env.model, env.data
        ripe = [env.fruit_instances[i] for i in env.ripe_ids]
        low, high = env._CARTESIAN_BOUNDS
        stems = data.geom_xpos[[int(f.stem_geom) for f in ripe if f.stem_geom is not None]]
        if not np.all((stems >= low) & (stems <= high)):
            return False
        if self.arm_gap is not None and self._plant_at_the_arm(env):
            return False
        berries = data.geom_xpos[[int(f.fruit_geoms[0]) for f in ripe]]
        return not self.in_view or any(self._seen(model, data, name, berries) for name in ("wrist1", "wrist2"))

    def _plant_at_the_arm(self, env) -> bool:
        """A solid part of a fruit plant is nearer to the arm than arm_gap.  (The contacts of the physics are
        not enough: a berry can rest a hair's breadth from a finger.  The leaf plants get their places
        later and keep a gap of their own: leaves.py.)"""
        model, data = env.model, env.data
        root = model.body_rootid[model.geom_bodyid]
        solid = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        plants = np.flatnonzero(solid & np.isin(root, [root[f.fruit_geoms[0]] for f in env.fruit_instances.values()]))
        for part in np.flatnonzero(solid & (root == model.body_rootid[model.body("hand").id])):
            # the exact distance only where the balls around the two parts come that near
            space = np.linalg.norm(data.geom_xpos[plants] - data.geom_xpos[part], axis=1)
            space -= model.geom_rbound[plants] + model.geom_rbound[part]
            if any(mujoco.mj_geomDistance(model, data, int(part), int(plant), self.arm_gap, None) < self.arm_gap
                   for plant in plants[space < self.arm_gap]):
                return True
        return False

    def _seen(self, model, data, camera: str, points: np.ndarray) -> bool:
        cam = model.camera(camera).id
        x, y, z = ((points - data.cam_xpos[cam]) @ data.cam_xmat[cam].reshape(3, 3)).T  # it looks along -z
        half = self.picture * np.tan(np.radians(model.cam_fovy[cam]) / 2.0) * -z
        return bool(np.any((z < 0) & (np.abs(x) < half) & (np.abs(y) < half)))
