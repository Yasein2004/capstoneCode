"""The easy start of the randomised training (stage 2): which scenes training episode number n gets.

Two things grow over the first episodes; everything else of the random scenes is there from the start:

  places  how far the plants may hang from their places in the stage-1 scene, as a share of the full
          range: first_places (0) for the first still_episodes episodes, then in a straight line to 1.0.
  look    how many episodes have a random background, light, table and plant colours.  Every block of
          20 episodes has an exact number of them, at random positions: 1 in the first block, then
          more and more, at last all 20.
          The backgrounds come from a shuffled list, each one once before any is repeated, the one
          of the normal look last.  All other episodes have the normal look of the settings file: the
          light and the table of the stage-1 scene and one background.

How long this takes is a percentage of the run (growth(); --full-random-percent, default 80): the look is
complete there, the places begin to grow after 1/8 of that time and are complete at 10/19 of it.  With
5,000,000 steps in episodes of 2,000: the places grow after episode 250 (step 500,000) and are complete from
episode 1054 on (step 2,106,000), the look from episode 2001 on (step 4,000,000).  The trainer calculates this
once, when the random scenes begin, and saves it with the run: a resumed or an extended run keeps its growth.

Everything follows from the run's seed and the episode number alone, so a resumed run goes on with
this schedule exactly where it stopped.  Evaluations never use it: they are fully random from the
first one on.
"""

from __future__ import annotations

import math

import numpy as np

BLOCK = 20  # episodes; one of them is 5%
FULL_RANDOM_PERCENT = 80.0  # of a new run, without --full-random-percent
STILL_PART, PLACES_PART = 1 / 8, 10 / 19  # of the time the look takes: the places begin to grow, are complete (chosen)


def growth(percent: float, episodes: float, first_looks: int = 1) -> tuple[int, int, int, float]:
    """(still_episodes, places_episodes, first_looks, more_looks) for `episodes` training episodes that are fully
    random from `percent` of them on, rounded up to whole blocks of 20.  0: fully random from the first episode on."""
    if percent <= 0:
        return 0, 0, BLOCK, 0.0
    blocks = max(1, math.ceil(round(percent * episodes / (100 * BLOCK), 9)))
    more = math.ceil((BLOCK - first_looks) / blocks * 1e9) / 1e9  # rounded up, because random_looks rounds down
    return round(blocks * BLOCK * STILL_PART), round(blocks * BLOCK * PLACES_PART), first_looks, more


def backgrounds_of(env) -> tuple[int, int]:
    """How many backgrounds the random looks of this environment have, and which of them (counted from
    0) the normal look has."""
    look = next(r for r in env.unwrapped._randomisers if hasattr(r, "backgrounds"))
    return len(look.backgrounds), [path.name for path in look.backgrounds].index(look.normal["background"])


def places_share(episode: int, first: float, episodes: int, still: int = 0) -> float:
    """Share of the full range of places in training episode `episode` (counted from 0)."""
    if episodes <= 0:
        return 1.0
    return float(min(1.0, first + (1.0 - first) * max(0, episode - still) / (episodes - still)))


def random_looks(block: int, first: int, more: float) -> int:
    """Number of episodes with a random look in block `block` (counted from 0), rounded down: with more = 0.5
    there is one more in every second block."""
    return int(min(BLOCK, first + more * block))


def fully_random_from(first_places: float, places_episodes: int, first_looks: int, more_looks: float) -> int | None:
    """The first episode (counted from 0) from which every scene is fully random; None: never."""
    if first_looks < BLOCK and more_looks <= 0:
        return None
    places = 0 if first_places >= 1 else max(0, int(places_episodes))
    looks = 0 if first_looks >= BLOCK else BLOCK * math.ceil((BLOCK - first_looks) / more_looks)
    return max(places, looks)


def complete_from(settings: dict, begin: int | None = None) -> tuple[float, float] | None:
    """The steps from which on a run with these settings (its config.json) has the full range of places and a
    random look in every episode, if the episodes have their full length (math.inf: never).  begin: the step
    at which the random scenes began; None: all earlier episodes count with their full length.  Returns None
    for a run without an easy start."""
    start = settings.get("easy_start_episode", -1)
    if not settings.get("randomize_domain") or start < 0:
        return None
    ends = (fully_random_from(settings["first_places"], settings["places_episodes"], BLOCK, 0),
            fully_random_from(1, 0, settings["first_looks"], settings["more_looks"]))
    if ends == (0, 0):
        return None
    begin = start * settings["episode_limit"] if begin is None else begin
    return tuple(math.inf if n is None else begin + n * settings["episode_limit"] for n in ends)


def _positions(seed: int, block: int, first: int, more: float) -> np.ndarray:
    """The episodes of the block (0 to 19) that have a random look, sorted."""
    order = np.random.default_rng([int(seed), 20, int(block)]).permutation(BLOCK)
    return np.sort(order[:random_looks(block, first, more)])


def background(seed: int, number: int, backgrounds: int, normal: int) -> int:
    """Background of the random look number `number` (counted from 0)."""
    cycle, index = divmod(int(number), int(backgrounds))
    order = np.random.default_rng([int(seed), 21, cycle]).permutation(int(backgrounds))
    return int([*order[order != normal], normal][index])


def scene_options(episode: int, *, seed: int, first_places: float, places_episodes: int, first_looks: int,
                  more_looks: float, backgrounds: tuple[int, int], still_episodes: int = 0) -> dict:
    """env.reset options of training episode `episode` (counted from 0). backgrounds: see backgrounds_of."""
    block, position = divmod(int(episode), BLOCK)
    chosen = _positions(seed, block, first_looks, more_looks)
    options = {"places": places_share(episode, first_places, places_episodes, still_episodes),
               "random_look": bool(position in chosen)}
    if options["random_look"]:
        number = (sum(random_looks(b, first_looks, more_looks) for b in range(block))
                  + int(np.searchsorted(chosen, position)))
        options["background"] = background(seed, number, *backgrounds)
    return options
