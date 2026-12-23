"""How much is picked, and what the cumulative reward says: Plots 1, 2 and 20 (experiment 1), Plot 9 (experiment 2) and
Plot 18 (the training scenes of one run). The panels and notes of the first two parts are also used by other files."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patheffects import Normal, Stroke

from ..easy_start import BLOCK
from .context import TAU_NOTE, episodes_text, per_block, scenes_and_seeds, side_text, success_text
from .runs import FIXED_RIPE, NotDrawable, Seeds, singles
from .style import (DASH, GRID, GRID_W, GRID_X, INK, INK2, LEARN_W, LEARN_X, Curve, blocks_text, draw_series, half_line,
                    key_line, keys, nice_ticks, note_lines, page_for, step_axis, steps_text, y_axis)
from .trials import FEW as FEW_PICKS
from .trials import fruit_share

WORDS = {"train": "training", "eval": "evaluation"}
HARDEST = "full difficulty\nfrom here on"
NORMAL = "#a3a3a3"                           # the normal look of a training scene
FEW = 10                                     # Plot 18: fewer episodes give no point
SMALL = dict(fontsize=7.5, color=INK2, path_effects=[Stroke(linewidth=3, foreground="white"), Normal()])   # text in a panel
COSTS = "It also has costs for time, motion and touching: it can fall while the picks rise. Compare the picks first."


# ------------------------------------------------------------------------------------------------------ panels
def clearance(ax, left: float, right: float, heights) -> np.ndarray:
    """How far the nearest line passes from a text in a panel, for every height in `heights`. All numbers are parts of the
    panel (0 to 1); the text goes from `left` to `right`."""
    x, passing = np.linspace(left, right, 25), [[np.inf]]
    for line in ax.lines:
        p = ax.transAxes.inverted().transform(line.get_transform().transform(np.asarray(line.get_xydata(), float)))
        p = p[np.isfinite(p).all(axis=1)]
        if len(p) and np.ptp(p[:, 0]) > 0:
            passing.append(np.interp(x, p[:, 0], p[:, 1], left=np.inf, right=np.inf))
    return np.abs(np.subtract.outer(heights, np.concatenate(passing))).min(axis=1)


def inches(ax) -> np.ndarray:
    """Width and height of a panel."""
    return ax.get_window_extent().size / ax.figure.dpi


def free_place(ax, run) -> tuple[float, float]:
    """Where the name of the vertical line fits best, left of it and between the other lines of the panel: the height of its
    middle (0 to 1), and how far the nearest line is from there in inches."""
    wide, high = inches(ax)
    x, places = run.full_difficulty / ax.get_xlim()[1], np.linspace(1 - 0.16 / high, 0.16 / high, 40)
    free = clearance(ax, x - 0.68 / wide, x, places).round(3)                              # the text is 0.60 x 0.27 inches
    return places[free.argmax()], free.max() * high


def full_difficulty_line(ax, run, text: bool = False) -> None:
    """Random scenes, a panel with training data: a thin vertical line where the easy start ends; from there on every scene
    is fully random. With `text` it is named, once per figure. Draw it last: the text looks for a place between the lines."""
    x = run.full_difficulty / ax.get_xlim()[1]
    if not 0 < x < 1:
        return
    ax.axvline(run.full_difficulty, color=INK2, lw=0.9, zorder=1.5)
    if text and not any(t.get_text() == HARDEST for a in ax.figure.axes for t in a.texts):
        ax.text(x - 0.05 / inches(ax)[0], free_place(ax, run)[0], HARDEST, transform=ax.transAxes, ha="right", va="center",
                linespacing=1.1, **SMALL)


def one_pick(run, split: str) -> float:
    """Random scenes: one ripe pick in every episode, as % of the ripe fruits in the scenes."""
    return 100.0 / run.ripe_per_scene(split)


def picks_axis(axs, run, splits, values, names: bool = True) -> None:
    """The y-axis of panels that show how much is picked, the same for all of them. Fixed scene: 0 to 4 ripe picks per
    episode. Random scenes: % of the ripe fruits, with dashed lines where every episode has 1, 2 or 3 ripe picks; `names`:
    the first panel says so at the lines. Call it after the data are drawn."""
    axs[0].set_ylabel("ripe fruits picked (%)" if run.random else f"ripe picks per episode (of {FIXED_RIPE})", labelpad=3)
    if not run.random:
        for i, ax in enumerate(axs):
            y_axis(ax, range(FIXED_RIPE + 1), labels=i == 0, top=FIXED_RIPE + 0.1)
        return
    one = [one_pick(run, split) for split in splits]
    ticks = nice_ticks(values, bins=5, floor=1.2 * np.nanmax(one))        # one pick per episode is always inside the axis
    for i, (ax, share) in enumerate(zip(axs, one)):
        y_axis(ax, ticks, labels=i == 0)
        for k in (1, 2, 3):
            if k * share < ticks[-1]:
                if names and i == 0:
                    name_pick_line(ax, k, k * share / ticks[-1])
                ax.axhline(k * share, color=INK2, lw=0.9, dashes=DASH, zorder=1.5)


def name_pick_line(ax, k: int, y: float) -> None:
    """The name of a dashed line at the height `y` (0 to 1): above it if there is place, at the left end if no other line
    passes there."""
    wide, high = inches(ax)
    side = 1 if (1 - y) * high > 0.14 else -1
    free = [clearance(ax, a, a + 0.68 / wide, [y + side * 0.08 / high])[0] for a in (0.01, 0.99 - 0.68 / wide)]
    left = free[0] * high > 0.1 or free[0] >= free[1]
    ax.text(0.015 if left else 0.985, y + side * 0.02 / high, f"{k} per episode", transform=ax.transAxes,
            ha="left" if left else "right", va="bottom" if side > 0 else "top", **SMALL)


def pick_line_key(ax, run) -> Line2D:
    """The dashed lines of a training panel as one legend entry, where names at the lines would be in the way."""
    inside = sum(k * one_pick(run, "train") < ax.get_ylim()[1] for k in (1, 2, 3))
    name = {1: "1 ripe pick", 2: "1 and 2 ripe picks", 3: "1, 2 and 3 ripe picks"}[inside]
    return Line2D([], [], color=INK2, lw=0.9, dashes=DASH, label=f"{name} per episode")


def picks_title(run, split: str) -> str:
    if not run.random:
        return f"Ripe picks in {WORDS[split]}"
    if split == "eval":
        return f"Evaluation (always the same {run.eval_episodes} scenes)"
    return "Training (scenes get harder)" if run.full_difficulty else "Training"


def picks_panels(ctx, page, curves, plot, splits, xs, y, w, h, labels=True) -> None:
    """How much is picked, one panel per split ("eval" or "train"), all with the same y-axis. `labels`: names under the
    x-axis."""
    run, axs, values = curves[0].run, [], []
    for x, split in zip(xs, splits):
        axs.append(page.axes(x, y, w, h, picks_title(run, split)))
        step_axis(axs[-1], run.steps, labels)
        name, most = ("ripe_fruits_picked_percent", 100) if run.random else ("ripe_picks_per_episode", FIXED_RIPE)
        values += ctx.block_panel(page, axs[-1], curves, lambda r, s=split: r.picks(s), plot, f"{name}_{split}", (0, most))
        if run.random:
            ctx.log(plot, "one_pick_per_episode_percent", split, one_pick(run, split))
    picks_axis(axs, run, splits, values)
    for ax, split in zip(axs, splits):
        if split == "train":
            full_difficulty_line(ax, run, text=True)


def episodes_axis(ax, run, first: bool) -> None:
    """The axes of a panel with training episodes (%), and a dashed line at half of the episodes."""
    step_axis(ax, run.steps)
    y_axis(ax, range(0, 101, 25), labels=first, top=103)
    half_line(ax)
    if first:
        ax.set_ylabel("training episodes (%)", labelpad=3)


def at_least_panels(ctx, page, curves, plot, xs, y, w, h, ks) -> None:
    """In how many training episodes (%) at least k ripe fruits were picked, one panel for every k. The vertical line is
    named in the first panel with a free place."""
    run, axs = curves[0].run, []
    for x, k in zip(xs, ks):
        axs.append(page.axes(x, y, w, h, "At least 1 ripe pick" if k == 1 else f"At least {k} ripe picks"))
        episodes_axis(axs[-1], run, k == ks[0])
        ctx.block_panel(page, axs[-1], curves, lambda r, k=k: r.at_least(k), plot, f"episodes_with_at_least_{k}_percent",
                        (0, 100))
    room = [free_place(ax, run)[1] for ax in axs]
    named = next((i for i, r in enumerate(room) if r > 0.17), int(np.argmax(room)))
    for i, ax in enumerate(axs):
        full_difficulty_line(ax, run, text=i == named)


def reward_ticks(values) -> np.ndarray:
    """Round ticks for a panel with rewards; the axis need not contain zero."""
    return nice_ticks(values, low=None, bins=5, floor=40)


def reward_panel(ctx, page, ax, curves, plot, split) -> None:
    """The cumulative reward of an episode, median of the block; `split`: "train" or "eval"."""
    get = (lambda r: r.block("reward", how="median")) if split == "train" else (lambda r: r.evaluation("reward"))
    y_axis(ax, reward_ticks(ctx.block_panel(page, ax, curves, get, plot, f"cumulative_reward_{split}")))
    if split == "train":
        full_difficulty_line(ax, curves[0].run)


def too_few(ax) -> None:
    ax.text(0.5, 0.5, "too few episodes yet", transform=ax.transAxes, ha="center", va="center", **SMALL)


# ------------------------------------------------------------------------------------------------------ notes and legend
def evaluation_text(run) -> str:
    """Random scenes: what one point of an evaluation is and when it was made (shortly before every perturbation, and once
    more at the end of the training)."""
    one = singles(run)[0]
    every = one.period["eval"]
    first = every - int(one.cfg.get("eval_offset_frames", 0))
    last = first + (one.steps - 1 - first) // every * every
    twice = ((one.eval.step - 1) // one.block_size == one.n_blocks - 1).sum() > 1
    end = f"; the last point: {steps_text(last)} and {steps_text(one.steps)} together" if twice else ""
    return (f"Evaluation: one point = the same {one.eval_episodes} scenes without exploration noise "
            f"(at {steps_text(first)}, {steps_text(first + every)}, ...{end}).")


def points_text(curves, noise: str = "") -> str:
    """What one point is; `noise`: words about the exploration noise of the training."""
    run = curves[0].run
    block, episodes = f"one block of {steps_text(run.block_size)} steps", episodes_text([c.run for c in curves]) + noise
    if run.random:
        last = max((one for c in curves for one in singles(c.run)), key=lambda one: one.eval.step.max() if len(one.eval) else 0)
        return f"{evaluation_text(last)} Training: one point = {block} = {episodes}."
    about = "about " * any(one.successes()[0] for c in curves for one in singles(c.run))       # episodes that end early shift them
    return (f"One point = {block}: the mean of {episodes}, or of {about}{per_block(run)[1] * run.eval_episodes} evaluation "
            f"episodes without exploration noise.")


def share_text(run) -> str:
    """Random scenes: what the % of the ripe fruits means."""
    if not run.random:
        return ""
    return (f"Ripe fruits picked (%) = ripe fruits picked / ripe fruits in the scenes ({run.ripe_per_scene('train'):.0f} "
            f"per scene on average): one pick in every episode is {one_pick(run, 'train'):.0f}%.")


def seeds_text(n: int) -> str:
    """How the mean of n seeds can mislead: a fruit is learned in a jump, at another time in every seed."""
    return {1: "", 2: "A mean near 50% can also mean that one of two seeds learned it and the other did not.",
            3: "A mean near 33% or 67% can also mean that one or two of three seeds learned it and the others did not."
            }.get(n, "A mean between 0 and 100% can also mean that only some of the seeds learned it.")


def log_facts(ctx, curves, plot) -> None:
    """The numbers of the note, and where the vertical line is."""
    run = curves[0].run
    if run.random:
        ctx.log(plot, "ripe_fruits_per_training_scene", run.ripe_per_scene("train"))
        ctx.log(plot, "full_difficulty_from_step", run.full_difficulty or None)
    for c in curves:
        for one in singles(c.run):
            ctx.log(plot, "successes_and_training_episodes", c.key, one.seed, one.successes())


# ------------------------------------------------------------------------------------------------------ plots 1, 2, 9 and 20
def learning_row(ctx, page, curves, plot, reward_from, h, labels=True) -> None:
    """How much is picked in evaluation and in training, and the cumulative reward in one of them."""
    picks_panels(ctx, page, curves, plot, ("eval", "train"), LEARN_X[:2], 0.80, LEARN_W, h, labels)
    ax = page.axes(LEARN_X[2], 0.80, LEARN_W, h, f"Cumulative reward in {WORDS[reward_from]}")
    step_axis(ax, curves[0].run.steps, labels)
    reward_panel(ctx, page, ax, curves, plot, reward_from)


def plot01(ctx) -> None:
    """Learning, experiment 1: how much is picked in evaluation and in training, and the cumulative reward in training."""
    curves = ctx.exp1("Plot 1")
    note = note_lines(scenes_and_seeds(curves), points_text(curves), share_text(curves[0].run),
                      reward_text(curves, "median of the block"), COSTS, success_text(curves))
    page = page_for(ctx, 2.30, note)
    learning_row(ctx, page, curves, "plot01", "train", 1.5)
    log_facts(ctx, curves, "plot01")
    page.legend(keys(curves))
    page.note(note)
    page.save("plot01_learning.png")


def plot02(ctx) -> None:
    """In how many training episodes at least 1, 2 and 3 ripe fruits were picked, experiment 1. If every ripe fruit of a
    scene was ever picked, a fourth panel shows how often."""
    curves = ctx.exp1("Plot 2")
    run, several = curves[0].run, isinstance(curves[0].run, Seeds)
    half = "Dashed line: half of the episodes." if run.random or several else \
        "A fruit counts as learned in the first block from which the line stays at or above the dashed 50% line."
    until = "until the vertical line" if run.full_difficulty < run.steps else "until the end"
    harder = f"The scenes get harder {until}: a falling line does not have to mean lost skill." \
        if run.full_difficulty else ""
    note = note_lines(scenes_and_seeds(curves), f"One point = one block of {steps_text(run.block_size)} steps = "
                      f"{episodes_text([c.run for c in curves])}.", half, harder, seeds_text(len(singles(run))),
                      success_text(curves))
    page = page_for(ctx, 2.20, note)
    success = any(one.successes()[0] for c in curves for one in singles(c.run))
    xs, w = ((0.55, 2.24, 3.93, 5.62), 1.42) if success else (GRID_X, GRID_W)
    at_least_panels(ctx, page, curves, "plot02", xs, 0.80, w, 1.4, (1, 2, 3))
    if success:
        every = "Every ripe fruit" if run.random else f"All {FIXED_RIPE} ripe fruits"
        ax = page.axes(xs[3], 0.80, w, 1.4, f"{every} (success)")
        episodes_axis(ax, run, False)
        ctx.block_panel(page, ax, curves, lambda r: r.block("success", at_least=1), "plot02",
                        "episodes_with_success_percent", (0, 100))
        full_difficulty_line(ax, run)
        for ax in page.fig.axes[-4:]:
            fewer_step_names(ax)
    log_facts(ctx, curves, "plot02")
    for c in curves:
        for one in singles(c.run):
            blocks = {k: one.half_from(k) for k in (1, 2, 3)}
            ctx.log("plot02", "at_least_k_in_half_of_the_episodes_from_block", c.key, one.seed,
                    {k: None if b is None else blocks_text(one, b) for k, b in blocks.items()})
    page.legend(keys(curves))
    page.note(note)
    page.save("plot02_episodes_with_picks.png")


def fewer_step_names(ax) -> None:
    """A narrow panel: only the start, the middle and the end of the x-axis have a number, if there are more than five."""
    if len(ax.get_xticks()) > 5:
        ticks = [0, ax.get_xlim()[1] / 2, ax.get_xlim()[1]]
        ax.set_xticks(ticks, [steps_text(t) for t in ticks])


def reward_text(curves, how: str) -> str:
    """What the cumulative reward is; `how` it is averaged. The trainer leaves the shaping out since 17 December 2026."""
    old = [one.name for c in curves for one in singles(c.run) if one.with_shaping]
    shaped = f" (but with it in the runs from before 17 December 2026: {', '.join(old)})" if old else ""
    return f"Cumulative reward = all rewards of one episode added up, without the shaping{shaped}; {how}."


def evaluation_reward_text(curves) -> str:
    """How the cumulative reward of the evaluation is averaged. Only runs with eval_episodes.csv know the reward of every
    scene; eval.csv has the mean of the scenes of one evaluation."""
    known = [c.run.eval_rows is not None or c.run.eval_episodes == 1 for c in curves]
    how, mean = "median of the evaluation episodes", f"mean of the {curves[0].run.eval_episodes} evaluation scenes"
    if not any(known):
        how = mean
    elif not all(known):
        how += f" ({mean} for a run without eval_episodes.csv)"
    return reward_text(curves, how)


def plot09(ctx) -> None:
    """Learning, experiment 2: as Plots 1 and 2. The cumulative reward comes from the evaluation, because the exploration noise
    of the training differs between the runs."""
    curves = ctx.roles.exp2()
    variants = sum(c.key.startswith("variant") for c in curves)
    note = note_lines(
        scenes_and_seeds(curves[:1]), points_text(curves, " with the run's own noise"), share_text(curves[0].run),
        evaluation_reward_text(curves),
        "Grey: other runs with the settings of the baseline (other seeds or a repeated run). They show how much equal runs "
        "differ by chance." if len(curves) > 1 + variants else "",
        TAU_NOTE, side_text(curves))
    page = page_for(ctx, 4.59, note)
    learning_row(ctx, page, curves, "plot09", "eval", 1.65, labels=False)
    at_least_panels(ctx, page, curves, "plot09", LEARN_X, 2.94, LEARN_W, 1.65, (1, 2, 3))      # the same edges as above
    log_facts(ctx, curves, "plot09")
    page.legend(keys(curves))
    page.note(note)
    page.save("plot09_learning.png")


def plot20(ctx) -> None:
    """The three parts of the cumulative reward in training, all on the same axis: what picking brings, and what time, motion
    and touching cost."""
    curves = ctx.available(ctx.exp1("Plot 20"), "Plot 20",
                           lambda r: "" if r.reward_has_parts else "its reward does not consist of these three parts")
    run = curves[0].run
    note = note_lines(
        scenes_and_seeds(curves), f"One point = one block of {steps_text(run.block_size)} steps: the median of "
        f"{episodes_text([c.run for c in curves])}. In one episode the three parts add up to the cumulative reward.",
        "Picking: every ripe pick, coming closer to a ripe fruit, and bringing its stem between the open fingers. Time and "
        "motion: every step, and more for large and jerky movements. Touching: touched berries, moved fruits, unripe stems "
        "between the fingers.")
    page = page_for(ctx, 2.45, note)
    axs, values = [], []
    for x, (part, title) in zip(LEARN_X, (("picking", "Reward from picking"), ("time_and_motion", "Cost of time and motion"),
                                          ("touching", "Cost of touching"))):
        axs.append(page.axes(x, 0.80, LEARN_W, 1.65, title))
        step_axis(axs[-1], run.steps)
        values += ctx.block_panel(page, axs[-1], curves, lambda r, p=part: r.reward_part(p), "plot20", f"{part}_median")
    low, high = min(np.nanmin(v) for v in values), max(np.nanmax(v) for v in values)
    room = 0.06 * (high - low)
    ticks = [t for t in reward_ticks(values) if low - room <= t <= high + room]
    for i, ax in enumerate(axs):
        y_axis(ax, ticks, labels=i != 1, bottom=low - room, top=high + room)       # LEARN_X has place for them at two panels
        ax.axhline(0, color=INK2, lw=0.9, zorder=1.4)
        full_difficulty_line(ax, run, text=i == 0)
    axs[0].set_ylabel("reward per episode", labelpad=3)
    log_facts(ctx, curves, "plot20")
    page.legend(keys(curves))
    page.note(note)
    page.save("plot20_reward_parts.png")


# ------------------------------------------------------------------------------------------------------ plot 18
def plot18(ctx) -> None:
    """The training scenes, one picture for every run of experiment 1: how hard they are, and how much is picked with the
    normal and the random look and in front of every background."""
    if ctx.roles.mean:
        raise NotDrawable("it shows one run; see the folders of the seeds")
    curves = ctx.exp1("Plot 18")
    if not curves[0].run.random:
        raise NotDrawable("only runs with random scenes have it")
    for c in ctx.available(curves, "Plot 18", lambda r: "" if r.scenes is not None else "no scenes.csv"):
        scenes_page(ctx, c._replace(marker=c.marker or "o"))                     # the repeated run has no marker elsewhere


def scenes_page(ctx, c: Curve) -> None:
    """Plot 18 for one run. The colour of the run stands for the random look, light grey for the normal look."""
    run, train = c.run, c.run.scenes[c.run.scenes.split == "train"]
    table = backgrounds(train)
    counts = " to ".join(map(str, dict.fromkeys((table.n.min(), table.n.max()))))          # one number if they are equal
    lines = "" if table.low.isna().all() else "thin lines: 95% interval from resampled episodes"
    few = f"no line: fewer than {FEW_PICKS} episodes with a ripe pick" if table.low.isna().any() else ""
    each = f"at least {FEW} per background" if table.empty else \
        "; ".join(filter(None, (f"{counts} per background", lines, few)))
    note = note_lines(
        scenes_and_seeds([c]), f"Run: {c.label}. Look = background, light, table and plant colours. Left: one value per "
        f"{BLOCK} training episodes. Positions of the plants: 100% = anywhere in their full range; random look: 100% = in "
        f"every episode. Middle: one point = the training episodes of one block of {steps_text(run.block_size)} steps with "
        f"this look, if there are at least {FEW}. Right: the training episodes with a random look and the plants anywhere "
        f"in their full range ({each}).")
    h = max(1.5, 0.125 * len(table))
    page = page_for(ctx, 0.80 + h, note)
    hard, looks = (page.axes(x, 0.80, 1.98, 1.5, title) for x, title in ((0.55, "How hard the scenes are"),
                                                                        (3.05, "Normal and random look")))
    difficulty_panel(ctx, hard, c, train)
    look_panel(ctx, page, looks, c)
    background_panel(ctx, page.axes(5.68, 0.80, 1.36, h, "By background"), c, table)
    ctx.log("plot18", c.key, "full_difficulty_from_step", run.full_difficulty or None)
    page.legend([Line2D([], [], color=INK, lw=1.6, label="positions of the plants"), key_line(c, "random look"),
                 key_line(Curve("", run, NORMAL, "D", "normal look")), pick_line_key(looks, run)])
    page.note(note)
    page.save(f"plot18_training_scenes_{c.key}.png")


def difficulty_panel(ctx, ax, c: Curve, train) -> None:
    """How far the plants may hang from their places in the fixed scene, and how many episodes have a random look."""
    group = train.groupby((train.episode.astype(int) - 1) // BLOCK)              # each has an exact number of random looks
    g = group.agg(step=("step", "mean"), n=("step", "size"), places=("places", "mean"), look=("random_look", "mean"))
    g = g[g.n == BLOCK]
    for name, share, color in (("random_look", g.look, c.color), ("positions", g.places, INK)):
        ax.plot(g.step, 100 * share, color=color, lw=1.5, zorder=4, clip_on=False)
        ctx.log("plot18", c.key, "percent_of_the_full_difficulty", name, 100 * share.to_numpy(float))
    ctx.log("plot18", c.key, "percent_of_the_full_difficulty", "steps", g.step.to_numpy(float))
    step_axis(ax, c.run.steps)
    y_axis(ax, range(0, 101, 25), top=103)
    ax.set_ylabel("% of the full difficulty", labelpad=3)
    full_difficulty_line(ax, c.run, text=True)


def look_panel(ctx, page, ax, c: Curve) -> None:
    """How much is picked in the training episodes with the normal and with the random look."""
    values = []
    for look, name, color, marker in ((0, "normal_look", NORMAL, "D"), (1, "random_look", c.color, c.marker)):
        s = c.run.fruit_share("train", rows=lambda d, look=look: d.random_look == look)
        values.append(np.where(s.count >= FEW, s.value, np.nan))
        draw_series(page, ax, c.run.middle, s._replace(value=values[-1]), color, marker, rank=1 - look)
        ctx.log("plot18", c.key, "ripe_fruits_picked_percent", name, values[-1])
        ctx.log("plot18", c.key, "training_episodes", name, s.count)
    step_axis(ax, c.run.steps)
    picks_axis([ax], c.run, ["train"], values, names=False)
    ctx.log("plot18", c.key, "one_pick_per_episode_percent", one_pick(c.run, "train"))
    full_difficulty_line(ax, c.run)
    if not np.isfinite(values).any():
        too_few(ax)


def backgrounds(train) -> pd.DataFrame:
    """The training episodes with a random look and the plants in their full range, one row per background: number of
    episodes, ripe fruits picked (%) and its interval. Backgrounds with too few episodes are left out."""
    late = train[(train.random_look == 1) & (train.places >= 1.0)]
    rows = [(name, len(g), *fruit_share(g.ripe_picked, g.ripe)) for name, g in late.groupby("background")
            if len(g) >= FEW]
    return pd.DataFrame(rows, columns=["name", "n", "share", "low", "high"])


def background_panel(ctx, ax, c: Curve, table) -> None:
    """One row per background: a dot for the ripe fruits picked (%) and a thin line for its interval."""
    ax.set_xlabel("ripe fruits picked (%)", labelpad=2)
    if table.empty:
        ax.set(xticks=[], yticks=[])
        too_few(ax)
        return
    y = np.arange(len(table))[::-1]
    ax.hlines(y, table.low, table.high, color=c.color, lw=1, clip_on=False)
    ax.plot(table.share, y, ls="", marker=c.marker, ms=4.4, color=c.color, mec="white", mew=0.4, clip_on=False, zorder=4)
    ax.set_yticks(y, [name.rsplit(".", 1)[0].replace("_", " ") for name in table.name])
    ax.set_ylim(-0.6, len(table) - 0.4)
    ticks = nice_ticks([table.share, table.high], floor=10)
    ax.set_xlim(0, ticks[-1])
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.grid(axis="x", color=GRID, lw=0.75)
    for r in table.itertuples():
        ctx.log("plot18", c.key, "by_background", r.name, {"training_episodes": r.n, "ripe_fruits_picked_percent": r.share,
                                                           "interval_95_percent": [r.low, r.high]})
