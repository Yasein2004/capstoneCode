"""Leaf plants that never cover the strawberries (the random scenes of the bush, configs/x02_bush_natural.yaml).

While the plants settle, the leaf plants touch nothing, so every plant sags freely.  Afterwards each
leaf plant is moved as a whole to the nearest free place (its own place first): the sag does not
depend on the place, so nothing has to settle again.  A place is free when

  * no leaf hides any part of a berry or of a ripe stem from the wrist cameras: at the arm's start,
    from places in front of the cluster, and right in front of every ripe fruit;
  * the leaves and their stalk keep a gap to every berry, stem and vine, to the other leaf plants,
    to the table and to the arm at its start;
  * no leaf hangs clearly nearer to the robot than the fruit.

A leaf plant without a free place is hidden (this is counted; it should be rare).  An error in this
rule must not end a training run: the scene then goes on without leaves, with a warning.
"""

from __future__ import annotations

import mujoco
import numpy as np

from .base import Randomiser

LEAF_ROOT = "vine_root_leaves_"
FLOAT = np.float32  # fast enough and exact to far below a millimetre here


def leaf_plant_roots(model: mujoco.MjModel) -> dict[int, int]:
    """{index of the leaf plant: its root body}."""
    roots = {}
    for body in range(1, model.nbody):
        name = model.body(body).name
        if name.startswith(LEAF_ROOT) and int(model.body_parentid[body]) == 0:
            roots[int(name[len(LEAF_ROOT):])] = body
    return roots


def plant_geoms(model: mujoco.MjModel, root: int) -> np.ndarray:
    return np.flatnonzero(model.body_rootid[model.geom_bodyid] == root)


def _mesh_points(model, data, geom: int) -> np.ndarray:
    mesh = int(model.geom_dataid[geom])
    first, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    return data.geom_xpos[geom] + model.mesh_vert[first:first + count] @ data.geom_xmat[geom].reshape(3, 3).T


def _distance2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared distances between the points of a and of b."""
    d = a @ b.T
    d *= -2.0
    d += (a ** 2).sum(axis=1)[:, None]
    d += (b ** 2).sum(axis=1)
    return d


def _capsule_points(model, data, geoms, per_capsule: int = 4) -> np.ndarray:
    """Points along the axes of the capsules among `geoms` (vines, stems, leaf stalks)."""
    geoms = [g for g in geoms if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_CAPSULE)]
    if not geoms:
        return np.empty((0, 3))
    axis = data.geom_xmat[geoms].reshape(-1, 3, 3)[:, :, 2] * model.geom_size[geoms, 1][:, None]
    steps = np.linspace(-1.0, 1.0, per_capsule)
    return (data.geom_xpos[geoms][:, None] + steps[None, :, None] * axis[:, None]).reshape(-1, 3)


class LeavesOffFruit(Randomiser):
    """See the module text.  `apply` switches the leaf contacts off, `after_settle` moves the plants."""

    affects_spec = False
    needs_ctx = False

    def __init__(self, *, gap: float = 0.015, margin: float = 0.004, front: float = 0.02, leaf_gap: float = 0.015,
                 arm_gap: float = 0.03, reach: float = 0.12, tries: int = 1500,
                 approach: tuple[float, ...] = (0.15, 0.06),
                 look_y: tuple[float, ...] = (-0.12, 0.0, 0.12), look_z: tuple[float, ...] = (-0.08, 0.08)):
        self.gap, self.margin, self.front, self.leaf_gap = float(gap), float(margin), float(front), float(leaf_gap)
        self.arm_gap, self.reach, self.tries = float(arm_gap), float(reach), int(tries)
        self.approach, self.look_y, self.look_z = tuple(approach), tuple(look_y), tuple(look_z)
        self._contacts: dict[int, tuple[int, int]] = {}
        self.stats: dict = {}

    # ------------------------------------------------------------------ before the settling
    def apply(self, *, spec, model, data, rng, ctx=None) -> None:
        self._contacts = {}
        for root in leaf_plant_roots(model).values():
            for geom in plant_geoms(model, root):
                self._contacts[int(geom)] = (int(model.geom_contype[geom]), int(model.geom_conaffinity[geom]))
                model.geom_contype[geom] = model.geom_conaffinity[geom] = 0

    # ------------------------------------------------------------------ after the settling
    def after_settle(self, env, rng) -> None:
        model, data = env.model, env.data
        rng = np.random.default_rng(int(rng.integers(2**63 - 1)))  # one draw: nothing else depends on the leaves
        roots = leaf_plant_roots(model)
        self.stats = {"leaf_plants": len(roots), "leaf_plants_hidden": 0, "leaf_move_cm": 0.0}
        try:
            self._place(env, roots, rng)
        except Exception as exc:  # noqa: BLE001 - one odd scene must not end a run of two days
            print(f"warning: the leaf rule failed ({type(exc).__name__}: {exc}); this scene has no leaves")
            for root in roots.values():
                self._hide(model, plant_geoms(model, root))
            self.stats["leaf_plants_hidden"] = len(roots)
        for geom, (contype, conaffinity) in self._contacts.items():
            model.geom_contype[geom], model.geom_conaffinity[geom] = contype, conaffinity
        mujoco.mj_forward(model, data)

    def episode_stats(self) -> dict:
        return self.stats

    def _place(self, env, roots, rng) -> None:
        model, data = env.model, env.data
        fruits = list(env.fruit_instances.values())
        self._see(env, fruits)
        self._obstacles(env, fruits)
        placed: list[np.ndarray] = []
        for root in roots.values():
            geoms = plant_geoms(model, root)
            leaves = np.concatenate([_mesh_points(model, data, g) for g in geoms
                                     if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH)])
            stalk = _capsule_points(model, data, geoms)
            shift = self._free_shift(leaves, stalk, placed, rng)
            if shift is None:
                self._hide(model, geoms)
                self.stats["leaf_plants_hidden"] += 1
                continue
            model.body_pos[root] += shift
            placed.append((np.concatenate([leaves[::4], stalk]) + shift).astype(FLOAT))
            self.stats["leaf_move_cm"] = max(self.stats["leaf_move_cm"],
                                             round(100.0 * float(np.linalg.norm(shift)), 1))

    def _hide(self, model, geoms) -> None:
        for geom in geoms:
            model.geom_group[geom], model.geom_rgba[geom, 3] = 3, 0.0
            self._contacts.pop(int(geom), None)  # its contacts stay off

    def _see(self, env, fruits) -> None:
        """The sight lines to keep free: from each camera place to each berry and ripe stem."""
        model, data = env.model, env.data
        berries = [f.fruit_geoms[0] for f in fruits]
        stems = [f.stem_geom for f in fruits if f.ripe and f.stem_geom is not None]
        self.berry, self.berry_r = data.geom_xpos[berries].copy(), model.geom_rbound[berries].copy()
        points = np.concatenate([self.berry, data.geom_xpos[stems]])
        radius = np.concatenate([self.berry_r, np.full(len(stems), 0.012)]) + self.margin
        pinch = data.site_xpos[env._pinch_site_id].copy()
        cameras = [data.cam_xpos[model.camera(name).id] - pinch for name in ("wrist1", "wrist2")]
        everything, centre = np.arange(len(points)), self.berry.mean(axis=0)
        views = [(pinch + c, everything) for c in cameras]
        views += [(np.array([pinch[0], centre[1] + dy, centre[2] + dz]) + c, everything)
                  for dy in self.look_y for dz in self.look_z for c in cameras]
        ripe = [k for k, f in enumerate(fruits) if f.ripe and f.stem_geom is not None]
        views += [(data.geom_xpos[stem] - np.array([d, 0.0, 0.0]) + c, np.array([ripe[k], len(berries) + k]))
                  for k, stem in enumerate(stems) for d in self.approach for c in cameras]
        eye = np.concatenate([np.repeat(position[None], len(which), axis=0) for position, which in views])
        which = np.concatenate([which for _, which in views])
        line = points[which] - eye
        length = np.linalg.norm(line, axis=1)
        self.eye, self.line = eye.astype(FLOAT), (line / length[:, None]).astype(FLOAT)
        self.length = length.astype(FLOAT)
        self.slope2 = ((radius[which] / length) ** 2).astype(FLOAT)  # cone to the berry: radius = slope x depth
        self.start, self.eye2 = np.einsum("ij,ij->i", self.eye, self.line), (self.eye ** 2).sum(axis=1)

    def _hides(self, points: np.ndarray) -> np.ndarray:
        """For every point: does it lie in front of a berry, inside one of the cones?"""
        along = points @ self.line.T
        along -= self.start
        square = points @ self.eye.T
        square *= -2.0
        square += self.eye2
        square += (points ** 2).sum(axis=1)[:, None]
        depth2 = along * along
        square -= depth2  # squared distance from the sight line
        depth2 *= self.slope2  # squared radius of the cone at that depth
        bad = square < depth2
        bad &= along > 0
        bad &= along < self.length
        return bad.any(axis=1)

    def _obstacles(self, env, fruits) -> None:
        model, data = env.model, env.data
        plants = {int(model.body_rootid[f.fruit_body]) for f in fruits}
        self.thin = np.concatenate([_capsule_points(model, data, plant_geoms(model, p)) for p in plants]).astype(FLOAT)
        self.front_x = float((self.berry[:, 0] - self.berry_r).min()) - self.front
        self.keep_away2 = ((self.berry_r + self.gap) ** 2).astype(FLOAT)
        self.berry = self.berry.astype(FLOAT)
        # the table (missing in half of the random scenes) and the arm at its start, as boxes
        arm = model.body_rootid[model.site_bodyid[env._pinch_site_id]]
        boxes = [g for g in range(model.ngeom) if model.body_rootid[model.geom_bodyid[g]] == arm]
        table = model.geom("table").id
        if int(model.geom_contype[table]):
            boxes.append(table)
        axes = data.geom_xmat[boxes].reshape(-1, 3, 3)
        self.box_axes = axes.astype(FLOAT)
        self.box_centre = (data.geom_xpos[boxes] + np.einsum("bij,bj->bi", axes, model.geom_aabb[boxes, :3])).astype(FLOAT)
        self.box_half = (model.geom_aabb[boxes, 3:] + np.where(np.array(boxes) == table, 0.01, self.arm_gap)[:, None]).astype(FLOAT)

    def _free_shift(self, leaves, stalk, placed, rng):
        """The smallest of the random shifts (none first) that leads to a free place, or None."""
        shifts = rng.normal(size=(self.tries, 3)) * np.linspace(0.005, self.reach, self.tries)[:, None]
        shifts[:, 0] = np.where(rng.random(self.tries) < 0.8, np.abs(shifts[:, 0]), shifts[:, 0])  # mostly backwards
        shifts[0] = 0.0
        shifts = shifts[np.argsort(np.linalg.norm(shifts, axis=1))]
        shifts = shifts[leaves[:, 0].min() + shifts[:, 0] >= self.front_x].astype(FLOAT)
        leaves, stalk = leaves.astype(FLOAT), stalk.astype(FLOAT)
        few = np.concatenate([leaves[::48], stalk[::6]])  # a few points already rule out most places
        near = _distance2((few[None] + shifts[:, None]).reshape(-1, 3), self.berry) < self.keep_away2
        shifts = shifts[~near.any(axis=1).reshape(len(shifts), -1).any(axis=1)]
        rough = np.concatenate([leaves[::12], stalk[::3]])
        start, size = 0, 16
        while start < len(shifts):
            some = shifts[start:start + size]
            start, size = start + size, min(2 * size, 128)
            hiding = self._hides((rough[None] + some[:, None]).reshape(-1, 3)).reshape(len(some), -1).any(axis=1)
            for shift in some[~hiding]:
                if self._is_free(leaves + shift, stalk + shift, placed):
                    return shift.astype(float)
        return None

    def _is_free(self, leaves, stalk, placed) -> bool:
        every = np.concatenate([leaves, stalk])
        inside = np.abs(np.einsum("pbi,bij->pbj", every[:, None] - self.box_centre, self.box_axes)) < self.box_half
        if inside.all(axis=2).any():
            return False
        if (_distance2(every, self.berry) < self.keep_away2).any():
            return False
        if (_distance2(every, self.thin) < self.gap ** 2).any():
            return False
        if any((_distance2(every[::2], other) < self.leaf_gap ** 2).any() for other in placed):
            return False
        return not self._hides(every).any()
