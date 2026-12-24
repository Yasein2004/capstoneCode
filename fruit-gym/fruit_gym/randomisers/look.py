"""The look of an episode: background, light, table and plant colours together.

Used by settings with a `look` block (configs/x02_bush_natural.yaml).  An episode has either a random
look (the default) or the normal look of that block: one background, the light and table of the stage-1
scene and always the same shades of green.  The trainer asks for one with
env.reset(options={"random_look": bool, "background": index}); see student_rl/easy_start.py.

With `background_by_seed: true` in that block, a random look without such a wish has background number
seed % 5 (with 5 backgrounds): the five evaluation scenes, seeds 100000 to 100004, show each one once.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from .base import Randomiser
from .textures import (AssignBerryMaterialsRandomiser, SkyboxRandomiser, VineColorRandomiser, skybox_texture_id,
                       upload_skybox_texture)


class LookRandomiser(Randomiser):
    """`parts`: the skybox randomiser and the other look randomisers (light, table, vine and leaf colours).

    One number of the scene's random stream seeds the look, so a seed draws the same plants with
    either look and with any background (where plants touch the table, which belongs to the look, they
    can settle a little differently)."""

    affects_spec = False
    needs_ctx = True
    options = ("random_look", "background")

    def __init__(self, parts: Sequence[Randomiser], normal: Mapping, background_by_seed: bool = False):
        skies = [p for p in parts if isinstance(p, SkyboxRandomiser)]
        if len(skies) != 1:
            raise ValueError("a look needs exactly one skybox randomiser")
        self.backgrounds = sorted(skies[0]._skyboxes, key=lambda path: path.name)
        self.parts = [p for p in parts if not isinstance(p, SkyboxRandomiser)]
        self.normal = dict(normal)
        names = [path.name for path in self.backgrounds]
        if self.normal["background"] not in names:
            raise ValueError(f"the normal look's background {self.normal['background']!r} is not in {names}")
        self.by_seed = bool(background_by_seed)
        self.random_look, self.background, self.seed = True, None, None
        self.background_name = ""

    def begin_episode(self, options: Mapping, seed: int | None = None) -> None:
        self.random_look = bool(options.get("random_look", True))
        self.background, self.seed = options.get("background"), seed
        if self.background is not None and not 0 <= int(self.background) < len(self.backgrounds):
            raise ValueError(f"background must be 0 to {len(self.backgrounds) - 1}, got {self.background!r}")

    def apply(self, *, spec, model, data, rng, ctx=None) -> None:
        own = np.random.default_rng(int(rng.integers(2**63 - 1)))
        if self.random_look:
            index = own.integers(len(self.backgrounds)) if self.background is None else self.background
            if self.by_seed and self.background is None and self.seed is not None:
                index = self.seed % len(self.backgrounds)  # drawn above all the same: light and colours stay
            path = self.backgrounds[int(index)]
            for part in self.parts:
                part.apply(spec=spec, model=model, data=data, rng=own, ctx=ctx)
        else:
            path = next(p for p in self.backgrounds if p.name == self.normal["background"])
            self._set_normal(model)
        self.background_name = path.name
        upload_skybox_texture(model, ctx, tex_id=skybox_texture_id(model), path=path)

    def episode_stats(self) -> dict:
        return {"random_look": self.random_look, "background": self.background_name}

    def _set_normal(self, model) -> None:
        for part in self.parts:  # the same shades in every episode with the normal look
            if isinstance(part, (VineColorRandomiser, AssignBerryMaterialsRandomiser)):
                part.apply(spec=None, model=model, data=None, rng=np.random.default_rng(17))
        light, table = self.normal["light"], self.normal["table"]
        model.body_pos[model.body("light0").id] = light["position"]
        model.light_diffuse[0], model.light_ambient[0] = light["diffuse"], light["ambient"]
        model.light_specular[0] = light["specular"]
        headlight = model.vis.headlight
        headlight.diffuse[:], headlight.ambient[:] = light["headlight_diffuse"], light["headlight_ambient"]
        headlight.specular[:] = light["headlight_specular"]
        model.body_pos[model.body("table").id] = table["position"]
        geom = model.geom("table").id
        model.geom_rgba[geom] = table["rgba"]
        model.geom_contype[geom] = model.geom_conaffinity[geom] = 1
