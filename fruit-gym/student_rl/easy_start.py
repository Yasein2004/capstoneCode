"""The easy start of the randomised training (stage 2): which scenes training episode number n gets.

Two things grow over the first episodes; everything else of the random scenes is there from the start:

  places  how far the plants may hang from their places in the stage-1 scene, as a share of the full
          range: first_places at episode 1, in a straight line to 1.0.
  look    how many episodes have a random background, light, table and plant colours.  Every block of
          20 episodes has an exact number of them, at random positions: 1 in the first block, 2 in
          the second, ... 20 of 20 from episode 381 on (step 760,000 with 2,000 steps per episode).
          The backgrounds come from a shuffled list, each one once before any is repeated, the one
          of the normal look last.  All other episodes have the normal look, that of the stage-1 scene.

Everything follows from the run's seed and the episode number alone, so a resumed run goes on with
this schedule exactly where it stopped.  Evaluations never use it: they are fully random from the
first one on.
"""

from __future__ import annotations

import numpy as np

BLOCK = 20  # episodes; one of them is 5%


def backgrounds_of(env) -> tuple[int, int]:
    """How many backgrounds the random looks of this environment have, and which of them (counted from
    0) the normal look has."""
    look = next(r for r in env.unwrapped._randomisers if hasattr(r, "backgrounds"))
    return len(look.backgrounds), [path.name for path in look.backgrounds].index(look.normal["background"])


def places_share(episode: int, first: float, episodes: int) -> float:
    """Share of the full range of places in training episode `episode` (counted from 0)."""
    if episodes <= 0:
        return 1.0
    return float(min(1.0, first + (1.0 - first) * episode / episodes))


def random_looks(block: int, first: int, more: int) -> int:
    """Number of episodes with a random look in block `block` (counted from 0)."""
    return int(min(BLOCK, first + more * block))


def _positions(seed: int, block: int, first: int, more: int) -> np.ndarray:
    """The episodes of the block (0 to 19) that have a random look, sorted."""
    order = np.random.default_rng([int(seed), 20, int(block)]).permutation(BLOCK)
    return np.sort(order[:random_looks(block, first, more)])


def background(seed: int, number: int, backgrounds: int, normal: int) -> int:
    """Background of the random look number `number` (counted from 0)."""
    cycle, index = divmod(int(number), int(backgrounds))
    order = np.random.default_rng([int(seed), 21, cycle]).permutation(int(backgrounds))
    return int([*order[order != normal], normal][index])


def scene_options(episode: int, *, seed: int, first_places: float, places_episodes: int, first_looks: int,
                  more_looks: int, backgrounds: tuple[int, int]) -> dict:
    """env.reset options of training episode `episode` (counted from 0). backgrounds: see backgrounds_of."""
    block, position = divmod(int(episode), BLOCK)
    chosen = _positions(seed, block, first_looks, more_looks)
    options = {"places": places_share(episode, first_places, places_episodes),
               "random_look": bool(position in chosen)}
    if options["random_look"]:
        number = (sum(random_looks(b, first_looks, more_looks) for b in range(block))
                  + int(np.searchsorted(chosen, position)))
        options["background"] = background(seed, number, *backgrounds)
    return options
