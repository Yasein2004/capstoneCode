"""Plot 21: the plan of the easy start. How random the training scenes are at every step of a run: the places of the plants and
the random look (student_rl/easy_start.py). Calculated from the settings of a run, or from a percentage and a length before
there is a run. The course that a run really had is in the left panel of Plot 18."""
from __future__ import annotations

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patheffects import Normal, Stroke

from ..easy_start import BLOCK, complete_from, growth, places_share, random_looks
from .context import scenes_and_seeds
from .runs import NotDrawable
from .style import DASH, GRID, INK, INK2, note_lines, page_for, spread, step_ticks, word_width

PLACES, LOOK, LATE = "#2e8b57", "#1f2937", "#6b7280"          # the plants, the look, the time after the easy start
SHADE = {PLACES: 0.10, LATE: 0.14}                           # how strong the two parts are shaded
LEFT, UP, WIDE, HIGH, TOP = 0.62, 0.70, 6.2, 3.0, 106         # the panel in inches, and the end of its y-axis in percent
LIMIT = 2_000                                                 # steps of a full training episode (train_fruitgym.py)
LINE = 0.125                                                  # height of a line of text in the panel, in inches


class Plan:
    """The easy start of a run in steps, if every episode has its full length. `cfg`: the settings in its config.json. A run
    that ends before its easy start does (it was made shorter) keeps the whole plan: `steps` is the end of the axis."""

    def __init__(self, cfg: dict):
        ends = complete_from(cfg)
        if ends is None:
            raise NotDrawable("these runs have no easy start: every training scene is fully random")
        limit, self.run = int(cfg["episode_limit"]), int(cfg["num_train_frames"])
        self.begin, self.full, self.end = int(cfg["easy_start_episode"]) * limit, ends[0], max(ends)
        self.steps = max(self.run, self.end)
        first, still, grown = cfg["first_places"], int(cfg.get("still_episodes", 0)), int(cfg["places_episodes"])
        self.first, self.still = 100.0 * first, self.begin + still * limit                    # the places begin to change
        looks = lambda n: 100.0 * random_looks(n // BLOCK, cfg["first_looks"], cfg["more_looks"]) / BLOCK  # noqa: E731
        episodes = np.arange(int(np.ceil((self.steps - self.begin) / limit)) + 1)
        self.step = np.minimum(self.begin + episodes * limit, self.steps)
        self.places = np.array([100.0 * places_share(int(n), first, grown, still) for n in episodes])
        self.look = np.array([looks(int(n)) for n in episodes])
        self.look_at_full = looks(grown)

    def places_reach(self, percent: float) -> float:
        """The step at which the places have reached this share."""
        return self.still + (percent - self.first) / (100.0 - self.first) * (self.full - self.still)


def planned(percent: float, steps: int) -> dict:
    """The settings that the trainer gives a new run with --randomize-domain --full-random-percent and --frames."""
    still, grown, looks, more = growth(percent, steps / LIMIT)
    return dict(randomize_domain=True, easy_start_episode=0, episode_limit=LIMIT, num_train_frames=int(steps),
                first_places=0.0, still_episodes=still, places_episodes=grown, first_looks=looks, more_looks=more)


def plot21(ctx) -> None:
    """The plan of the easy start of the runs of experiment 1: one for all, because only runs with equal ones are compared."""
    if ctx.roles.mean:
        raise NotDrawable("it is the same for every seed; see the folders of the seeds")
    curves = ctx.exp1("Plot 21")
    if not curves[0].run.random:
        raise NotDrawable("only runs with random scenes have it")
    keys = ("easy_start_episode", "first_places", "still_episodes", "places_episodes", "first_looks", "more_looks")
    if len({tuple(c.run.cfg.get(k, 0) for k in keys) for c in curves}) > 1:            # accepted with --allow
        raise NotDrawable("the compared runs have different easy starts")
    draw_plan(ctx, curves[0].run.cfg, scenes_and_seeds(curves))


def draw_plan(ctx, cfg: dict, words: str) -> None:
    """The figure; `words` are the first ones of its note."""
    plan = Plan(cfg)
    steps, inside = plan.steps, plan.end < plan.steps
    course = f"from step {plan.end:,.0f} on every training scene is fully random" if inside else \
        "the training scenes get harder until the end of the run"
    note = note_lines(
        words, f"The plan of the easy start: {course}. Calculated from the settings, if no episode ends early; Plot 18 shows "
        "the course of a real run. Places: 0% = the fruit plants hang where they hang in the reference scene, 100% = anywhere "
        "in their full range. Look = background, light, table and plant colours. Everything else, for example which fruits are "
        "ripe, is random from the first episode on. The evaluations are fully random from the first one on.")
    page = page_for(ctx, UP + HIGH, note)
    ax = page.axes(LEFT, UP, WIDE, HIGH)
    ticks, short = step_ticks(steps)
    ax.set(xlim=(0, steps), ylim=(0, TOP))
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks] if len(ticks) < 9 else short)
    ax.set_yticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    ax.set_xlabel("training step (if no episode ends early)", labelpad=3)
    ax.set_ylabel("share", labelpad=3)
    ax.grid(axis="y", color=GRID, lw=0.75)
    ax.plot(plan.step, plan.places, color=PLACES, lw=2.2, zorder=4, clip_on=False, solid_joinstyle="round")
    ax.plot(plan.step, plan.look, color=LOOK, lw=1.2, zorder=3, clip_on=False, drawstyle="steps-post")
    marks = [(plan.still, "the places begin to change")] * (plan.still > plan.begin)
    marks += [(plan.full, "places at their full range")] * (plan.full < plan.end and plan.full < steps)
    marks += [(plan.end, "end of the easy start")] * inside + [(plan.run, "this run ends")] * (plan.run < steps)
    marks.sort()
    named_steps(page, ax, marks, steps)
    if plan.still > plan.begin:
        ax.axvspan(plan.begin, plan.still, color=PLACES, alpha=SHADE[PLACES], lw=0)
    if inside:
        ax.axvspan(plan.end, steps, color=LATE, alpha=SHADE[LATE], lw=0)
    names(ax, plan)
    for key, value in (("places_begin_to_change_at_step", plan.still if plan.still > plan.begin else None),
                       ("places_at_full_range_at_step", plan.full), ("easy_start_ends_at_step", plan.end),
                       ("easy_start_ends_at_percent_of_the_run", 100 * plan.end / plan.run)):
        ctx.log("plot21", key, value)
    every = slice(None, None, BLOCK)
    ctx.log("plot21", "course", {"steps": plan.step[every], "places_percent": plan.places[every],
                                 "random_look_percent": plan.look[every]})
    page.note(note)
    page.save("plot21_easy_start.png")


def named_steps(page, ax, marks, steps: int) -> None:
    """A dashed line at every (step, words) of `marks`, and its name above the panel. Names that would touch each other move
    apart; then the line bends to its name."""
    if not marks:
        return
    wide = [max(1.12 * word_width(f"step {s:,.0f}"), word_width(words)) for s, words in marks]
    at = np.array([s / steps * WIDE for s, _ in marks])
    x = np.array(spread(at, max((a + b) / 2 for a, b in zip(wide, wide[1:])) + 0.12 if len(marks) > 1 else 0))
    x += max(0.0, max(w / 2 - 0.5 - p for p, w in zip(x, wide)))                     # not over the edges of the page
    x -= max(0.0, max(p + w / 2 - WIDE - 0.3 for p, w in zip(x, wide)))
    for (step, words), a, b in zip(marks, at, x):
        ax.plot([step, step, b / WIDE * steps], [0, TOP, TOP + 0.09 / HIGH * TOP], color=INK2, lw=0.8, dashes=DASH, zorder=2,
                clip_on=False)
        page.text(LEFT + b, UP - 0.29, f"step {step:,.0f}", color=INK, fontweight="semibold", ha="center")
        page.text(LEFT + b, UP - 0.165, words, color=INK, ha="center")


def names(ax, plan: Plan) -> None:
    """The names of the two lines and of the two shaded parts. A name stands beside its line if there is room; if not (a small
    percentage), it stands with a piece of the line in the part after the easy start, which is then wide."""
    at = lambda step: min(step, plan.steps) / plan.steps * WIDE  # noqa: E731

    def put(x: float, percent: float, s: str, shade: str | None = None, **kw) -> None:
        """A text whose ground hides the grid; `shade`: it stands in this shaded part. x in inches from the left."""
        ground = [1 + SHADE[shade] * (v - 1) for v in to_rgb(shade)] if shade else "white"
        ax.text(x / WIDE, percent / TOP, s, **{**dict(transform=ax.transAxes, va="top", fontsize=7.5, color=INK2, zorder=5,
                linespacing=1.18, path_effects=[Stroke(linewidth=3, foreground=ground), Normal()]), **kw})

    down = TOP / HIGH                                                                # percent of the axis per inch
    still, full, end = at(plan.still), at(plan.full), at(plan.end)
    places, look = ("Places of the plants", "how far from the\nreference scene"), \
        ("Random look", "episodes with a new\nbackground, light, table\nand plant colours")
    width = {name: max(1.15 * word_width(name), *map(word_width, words.split("\n"))) for name, words in (places, look)}
    low = 98 - 3 * LINE * down                                                       # the lower edge of the first name
    beside = {places: (still + 0.07, 98) if still + width[places[0]] + 0.14 < at(plan.places_reach(low)) else None,
              look: (full + 0.10, plan.look_at_full - 8) if full + width[look[0]] + 0.17 < end else None}
    free = 92
    for (name, words), color in ((places, PLACES), (look, LOOK)):
        x, y = beside[name, words] or (end + 0.45, free)
        shade = None if beside[name, words] else LATE
        if shade:
            ax.plot(np.array([x - 0.30, x - 0.07]) / WIDE, [(y - 0.06 * down) / TOP] * 2, transform=ax.transAxes, color=color,
                    lw=2.2 if color == PLACES else 1.2)
            free -= (words.count("\n") + 2.8) * LINE * down
        put(x, y, name, shade, color=color, fontweight="semibold", fontsize=8)
        put(x, y - 1.12 * LINE * down, words, shade)
    if still - at(plan.begin) >= 0.16:
        room = still - at(plan.begin) >= 0.42
        put((still + at(plan.begin)) / 2, 57, "still\nphase" if room else "still phase", PLACES, ha="center", va="center",
            rotation=0 if room else 90)
    if WIDE - end >= 0.20:
        room = WIDE - end >= 1.0
        put((end + WIDE) / 2, 50 if free == 92 else free / 2, f"the last\n{plan.steps - plan.end:,.0f} steps:\nonly fully\n"
            "random scenes" if room else "only fully random scenes", LATE, ha="center", va="center", rotation=0 if room else 90)
    if still - at(plan.begin) >= 0.52:                                               # the look at the start ...
        ax.plot(np.full(2, at(plan.begin) + 0.15) / WIDE, np.array([20.5, plan.look[0] + 1.2]) / TOP, transform=ax.transAxes,
                color=INK2, lw=0.5)
        put(at(plan.begin) + 0.05, 20.8, f"{plan.look[0] * BLOCK / 100:.0f} of {BLOCK}", PLACES, va="bottom")
    if end - full >= 0.55:                                                           # ... and where the places are complete
        ax.plot([plan.full], [plan.look_at_full], marker="o", ms=3.6, color=LOOK, zorder=5)
        put(full + 0.05, plan.look_at_full - 0.8, f"{plan.look_at_full * BLOCK / 100:.0f} of {BLOCK}")
