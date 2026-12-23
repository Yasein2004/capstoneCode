"""Every ripe fruit can be reached and one is in view (the random scenes of x02_bush_natural.yaml)."""

from __future__ import annotations

import numpy as np

from .base import Randomiser


class RipeInReach(Randomiser):
    """Draws the scene again when

      * a ripe stem hangs where the gripper may not go: such a fruit could never be picked, and the
        reward would still pull the arm towards it.  The final test and evaluate_record --ripe-fruits
        have the same rule;
      * (in_view) neither wrist camera has a ripe berry in its picture at the arm's start: the policy
        remembers nothing, so it could only search blindly.  Without this rule 3 of 10 fully random
        scenes were like that; in the final test it is 1 of 25."""

    affects_spec = False
    needs_ctx = False

    def __init__(self, in_view: bool = False, picture: float = 0.9):
        self.in_view = bool(in_view)
        self.picture = float(picture)  # the middle of the berry lies within this share of the picture

    def apply(self, *, spec, model, data, rng, ctx=None) -> None:
        pass

    def after_settle(self, env, rng) -> bool:
        model, data = env.model, env.data
        ripe = [env.fruit_instances[i] for i in env.ripe_ids]
        low, high = env._CARTESIAN_BOUNDS
        stems = data.geom_xpos[[int(f.stem_geom) for f in ripe if f.stem_geom is not None]]
        if not np.all((stems >= low) & (stems <= high)):
            return False
        berries = data.geom_xpos[[int(f.fruit_geoms[0]) for f in ripe]]
        return not self.in_view or any(self._seen(model, data, name, berries) for name in ("wrist1", "wrist2"))

    def _seen(self, model, data, camera: str, points: np.ndarray) -> bool:
        cam = model.camera(camera).id
        x, y, z = ((points - data.cam_xpos[cam]) @ data.cam_xmat[cam].reshape(3, 3)).T  # it looks along -z
        half = self.picture * np.tan(np.radians(model.cam_fovy[cam]) / 2.0) * -z
        return bool(np.any((z < 0) & (np.abs(x) < half) & (np.abs(y) < half)))
