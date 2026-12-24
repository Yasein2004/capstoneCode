"""DrM's dormant ratio β and what it steers: Plot 7 (the four signals), Plot 14 (dormant ratio and picks), Plot 15 (the fixed
scene and random scenes), Plot 16 (earlier runs) and Plot 19 (how DrM reacts to the dormant ratio).

β is the number that DrM itself uses, a ratio from 0 to 1: the dormant units of the actor on the run's own training data, at
the run's own threshold (train.csv, actor_dormant_ratio: the mean of one training episode)."""
from __future__ import annotations

import re

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.path import Path as Shape

from .context import TAU_NOTE, episodes_text, harder_text, runs_only, scenes_and_seeds, side_text
from .learning import full_difficulty_line, picks_panels
from .roles import OLD_RUN
from .runs import FIXED_RIPE, OTHER_TAUS, NotDrawable, Run
from .style import (DASH, GRID, INK, INK2, STYLE, TAU_COLOR, VARIANT_STYLE, Curve, blocks_text, draw_series, key_line,
                    mark_size, nice_ticks, note_lines, page_for, side, spread, step_axis, steps_text, write_free, y_axis)

RATIO = (0.0, 1.0)                           # the possible values of β, σ and α
FIFTHS = np.arange(0, 1.01, 0.2).round(1)    # their ticks
FIRST_STEPS = 50_000                         # Plot 14, left panel
TIP_UP = Shape([(0, 0), (-1, -2), (1, -2), (0, 0)], closed=True)               # a triangle whose tip is at the point
FIXED_COLOR = "#33424d"                      # Plot 15: the run in the fixed scene
LAST_STEPS = 100_000                         # Plot 16, right panel
# Plot 16: the groups of the earlier runs; these colours are used for nothing else
GROUPS = {"never": (INK, "X", "never awake"), "awake": ("#a6a6a6", "o", "awake, but no regular picks"),
          "learned": ("#a4286a", "D", "learned to pick")}
SETTINGS = {"scene": "scene", "episode_limit": "episode length", "lr": "learning rate", "feature_dim": "network size",
            "stddev_schedule": "noise schedule"}                               # Plot 16: named if the runs differ in them
# Plot 19: the settings of DrM's formulas; the lines of the targets, the one of the baseline first
REACTION_KEYS = ("dormant_temp", "target_lambda", "lambda_temp", "perturb_rate", "min_perturb_factor", "max_perturb_factor")
TARGET_LINES = ({"color": INK, "lw": 1.5}, {"color": INK2, "lw": 1.2, "dashes": DASH},
                {"color": INK2, "lw": 1.4, "dashes": (1, 1.6)})


# ------------------------------------------------------------------------------------------------------ shared by the plots
def target_line(ax, target: float) -> None:
    """DrM's target for β as a dashed line."""
    ax.axhline(target, color=INK2, lw=1, dashes=DASH, zorder=1.5)


def name_target(ax, target: float) -> None:
    """The name of the dashed line, at its right end or else at its left end. Draw it last."""
    write_free(ax, f"DrM's target {target:g}", [(x, target, below) for x in (1, 0) for below in (0, 1)])


def episode_lines(ctx, ax, curves, plot: str, until: int) -> list[np.ndarray]:
    """β of every training episode up to a step: one point per episode, drawn at the middle of the episode."""
    values = []
    for rank in reversed(range(len(curves))):
        c = curves[rank]
        t = c.run.train[(c.run.train.step <= until) & c.run.train.beta.notna()]
        steps, beta = (t.step - t.length / 2).to_numpy(float), t.beta.to_numpy(float)
        ax.plot(steps, beta, color=c.color, lw=1.1 if c.key == "repeat" else 1.5, marker=c.marker or None, mec="white",
                ms=(2.9, 3.6, 4.2)[rank], mew=0.3, zorder=5 - 0.5 * rank, solid_joinstyle="round")
        ctx.log(plot, "beta_per_episode", c.key, {"middle_of_the_episode": steps, "beta": beta})
        values.append(beta)
    return values


# ------------------------------------------------------------------------------------------------------ plot 7
def plot07(ctx) -> None:
    """DrM's four signals of the runs of experiment 2: the dormant ratio β and what DrM makes of it: noise σ, weight on
    exploitation λ, and the share α of the old weights that is kept at a perturbation."""
    curves = runs_only(ctx.roles.exp2())
    run = curves[0].run
    note = note_lines(
        f"{scenes_and_seeds(curves)} β, σ, λ: one point = the mean of one block of {steps_text(run.block_size)} steps.",
        f"α: one marker = one perturbation. {TAU_NOTE}", harder_text(run), side_text(curves))
    page = page_for(ctx, 3.87, note)
    titles = ("β: dormant ratio of the actor, at the run's own τ", "σ: exploration noise", "λ: weight on exploitation",
              "α: share of the old weights kept at a perturbation")
    axs = [page.axes((0.55, 4.30)[i % 2], (0.80, 2.55)[i // 2], 2.75, 1.32, title) for i, title in enumerate(titles)]
    for i, ax in enumerate(axs):
        step_axis(ax, run.steps, i > 1)
    beta_panel(ctx, page, axs[0], curves)
    sigma_panel(ctx, page, axs[1], curves)
    lambda_panel(ctx, page, axs[2], curves)
    alpha_panel(ctx, axs[3], curves)
    for c in curves:
        ctx.log("plot07", "awakening_step", c.key, c.run.awaken)
    page.legend(key_line(c) for c in curves)
    page.note(note)
    page.save("plot07_drm_signals.png")


def beta_panel(ctx, page, ax, curves) -> None:
    """The dormant ratio, and the target of every run (dashed)."""
    values = ctx.block_panel(page, ax, curves, lambda r: r.block("beta"), "plot07", "beta", RATIO)
    targets = sorted({c.run.target for c in curves})
    ticks = nice_ticks(values + [[1.02 * t for t in targets]], bins=4, floor=0.1)
    y_axis(ax, ticks)
    line = 0.12 / (ax.get_position().height * page.height) * ticks[-1]           # the height of a name on the y-axis
    for target, y in zip(targets, spread(targets, line)):
        target_line(ax, target)
        ax.annotate(f"target {target:g}", (1, y), xycoords=("axes fraction", "data"), xytext=(4, 0), va="center",
                    textcoords="offset points", fontsize=7.5, color=INK2, annotation_clip=False)


def noise_schedule(run: Run) -> tuple[np.ndarray, np.ndarray] | None:
    """The fixed part of DrM's exploration noise: a straight line that starts at the awakening."""
    m = re.fullmatch(r"linear\(([^,]+),([^,]+),([^)]+)\)", str(run.cfg.get("stddev_schedule", "")).replace(" ", ""))
    if run.cfg.get("stddev_type") != "awake" or m is None or run.awaken is None:
        return None
    start, end, length = (float(v) for v in m.groups())
    return np.array([run.awaken, run.awaken + length, max(run.steps, run.awaken + length)]), np.array([start, end, end])


def sigma_panel(ctx, page, ax, curves) -> None:
    """The exploration noise, and DrM's fixed noise schedule (dashed): the noise is never below it."""
    ctx.block_panel(page, ax, curves, lambda r: r.block("sigma"), "plot07", "sigma", RATIO)
    y_axis(ax, FIFTHS, top=1.02)
    line = noise_schedule(curves[0].run)
    if line is not None:
        ax.plot(*line, color=INK2, lw=1, dashes=DASH, zorder=1.5)
        write_free(ax, "dashed: fixed noise schedule of the baseline", [(1, y, 1) for y in (1.0, 0.8, 0.6, 0.4)])


def lambda_panel(ctx, page, ax, curves) -> None:
    """The weight on exploitation."""
    ctx.block_panel(page, ax, curves, lambda r: r.block("lambda"), "plot07", "lambda", RATIO)
    lambda_axis(ax, curves[0].run)


def lambda_axis(ax, run: Run) -> None:
    """The y-axis for λ: from 0 to its largest possible value, the setting target_lambda (0.6)."""
    most = float(run.cfg["target_lambda"])
    y_axis(ax, [round(most * i / 3, 3) for i in range(4)], top=1.08 * most)


def alpha_panel(ctx, ax, curves) -> None:
    """The share of the old weights that is kept: one marker per perturbation."""
    for i, c in reversed(list(enumerate(curves))):
        if c.run.alpha is None:
            ctx.remarks.append(f"Plot 7: no alpha for {c.run.name} (no events.csv)")
            continue
        steps, alpha = c.run.alpha
        ax.plot(steps + side(c, 1.45), alpha, ls="", marker=c.marker, ms=mark_size(c, i, 4.2), color=c.color, mec="white",
                mew=0.4, zorder=5 - 0.5 * i)
        ctx.log("plot07", "alpha", c.key, {"step": steps, "alpha": alpha, "mean": alpha.mean() if len(alpha) else None})
    y_axis(ax, FIFTHS, top=1.02)


# ------------------------------------------------------------------------------------------------------ plot 14
def plot14(ctx) -> None:
    """The dormant ratio and the picks of the same runs (DrM paper, Figures 2 and 11). Left: β in the first 50,000 steps, one
    point per episode, with a triangle where DrM awakens. Right: β over the whole training and, below it, how much is picked
    at the same steps."""
    curves = ctx.exp1("Plot 14")
    run = curves[0].run
    note = note_lines(
        f"{scenes_and_seeds(curves)} β is measured on the run's own training data, threshold {run.threshold:g}.",
        f"Left: one point = the mean of one training episode; the training starts at step {run.cfg['num_seed_frames']:,}.",
        f"Right: one point = one block of {steps_text(run.block_size)} steps = {episodes_text([c.run for c in curves])}.",
        "Awakening = the first single update with β below the target; the mean of an episode can cross the line later.",
        order_of_events(ctx, curves))
    page = page_for(ctx, 3.41, note)
    first = page.axes(0.55, 0.80, 1.75, 1.15, f"β in the first {FIRST_STEPS:,} steps")
    whole = page.axes(2.75, 0.80, 4.30, 1.15, "β, whole training")
    ratio_panels(ctx, page, first, whole, curves)
    picks_panels(ctx, page, curves, "plot14", ("train",), (2.75,), 2.36, 4.30, 1.05)
    picks = page.fig.axes[-1]
    picks.set_ylabel("")                                     # as in the panel above, the title says what is on the y-axis
    harder = "; the scenes get harder" if run.full_difficulty else ""
    picks.set_title(f"Ripe fruits picked in training (%){harder}" if run.random else
                    f"Ripe picks per training episode (of {FIXED_RIPE})", loc="left", pad=4)
    events_table(ctx, page.axes(0.55, 2.56, 1.75, 0.85, "Step of the two events"), curves)
    page.legend([key_line(c) for c in curves] + [Line2D([], [], ls="", marker="^", ms=5, color=INK2, label="awakening")])
    page.note(note)
    page.save("plot14_ratio_and_picks.png")


def ratio_panels(ctx, page, first, whole, curves) -> None:
    """The two panels with β, on the same y-axis: the first steps and the whole training."""
    run = curves[0].run
    values = episode_lines(ctx, first, curves, "plot14", FIRST_STEPS)
    values += ctx.block_panel(page, whole, curves, lambda r: r.block("beta"), "plot14", "beta", RATIO)
    step_axis(first, FIRST_STEPS)
    first.set_xticks([0, FIRST_STEPS // 2, FIRST_STEPS], [steps_text(v) for v in (0, FIRST_STEPS // 2, FIRST_STEPS)])
    step_axis(whole, run.steps, False)
    most = max(np.nanmax(v) for v in values)
    for ax in (first, whole):
        y_axis(ax, FIFTHS[:4] if most <= FIFTHS[3] else FIFTHS)
        target_line(ax, run.target)
    first.set_ylabel("dormant ratio β", labelpad=3)
    for rank, c in reversed(list(enumerate(curves))):        # the lower triangles are larger: equal steps stay visible
        step = c.run.awaken
        if step is not None:
            ax = first if step <= FIRST_STEPS else whole
            ax.plot([step], [run.target], ls="", marker=TIP_UP, ms=10 + 4 * rank, color=c.color, mec="white", mew=0.4,
                    zorder=7 - 0.5 * rank, clip_on=False)
    full_difficulty_line(whole, run, text=True)
    name_target(whole, run.target)


def events_table(ctx, ax, curves) -> None:
    """The steps of the awakening and of the first ripe pick of every run, as a small table under the left panel."""
    ax.axis("off")
    ax.set(xlim=(0, 1.75), ylim=(0.85, 0))                   # inches from the top left corner
    for x, name in ((0.90, "awakening"), (1.75, "first ripe pick")):
        ax.text(x, 0.10, name, ha="right", va="center", fontsize=7.5, color=INK2)
    for i, c in enumerate(curves):
        y = 0.30 + 0.17 * i
        ax.plot([0.03, 0.23], [y, y], color=c.color, lw=1.6 if c.marker else 1.1)
        ax.plot([0.13], [y], ls="", marker=c.marker or None, ms=4.2, color=c.color, mec="white", mew=0.4)
        for x, name, step in ((0.90, "awakening_step", c.run.awaken), (1.75, "first_ripe_pick_step", c.run.first_pick())):
            text = f"{step:,}" if step is not None else "never" if c.run.done else "not yet"
            ax.text(x, y, text, ha="right", va="center", fontsize=7.5, color=INK)
            ctx.log("plot14", name, c.key, step)


def order_of_events(ctx, curves) -> str:
    """The last sentences of the note: when β falls, when the first ripe fruit is picked, and whether β then stays low. They
    only say what is true for the runs in the figure."""
    never = [c.label for c in curves if c.run.awaken is None]
    if never:
        what = "never falls" if all(c.run.done for c in curves if c.run.awaken is None) else "has not fallen yet"
        return f"β {what} below the target{' (' + ', '.join(never) + ')' if len(curves) > 1 else ''}."
    fall, picks, high = [], [], []
    for c in curves:
        t = c.run.train[c.run.train.beta.notna()]
        early = max(FIRST_STEPS, c.run.awaken + c.run.limit)
        above = t.step[t.beta >= c.run.target]               # the ends of the episodes that are not below the target
        fall.append(int(max(c.run.awaken, *above[above <= early])))
        if c.run.first_pick() is not None:
            picks.append((fall[-1], c.run.first_pick()))
        again = int((above > early).sum())
        if again:
            high.append(f"{again:,} of {int((t.step > early).sum()):,} ({c.label})")
        ctx.log("plot14", "beta_has_fallen_at_step", c.key, fall[-1])
        ctx.log("plot14", "later_episodes_above_the_target", c.key, again)
    text = f"β falls below the target within the first {max(fall):,} steps"
    before = bool(picks) and all(a < b for a, b in picks)
    if before:
        text += f", {'long ' if all(5 * a <= b for a, b in picks) else ''}before the first ripe pick"
    text += f". Later it is above the target again in these numbers of episodes: {', '.join(high)}." if high else \
        ", and then stays low: below the target in every later episode."
    none = " There is no ripe pick." if all(c.run.done for c in curves) else " There is no ripe pick yet."
    return text + (" This is an order in time, not a cause." if before else "" if picks else none)


# ------------------------------------------------------------------------------------------------------ plot 15
def plot15(ctx, fixed: Run, random: Run) -> None:
    """Does the dormant ratio behave differently when the scenes are random (DrM paper, Figure 19)? One run in the fixed
    scene (dark) and one in random scenes (blue) with the same reward, seed and settings, one value per training episode."""
    curves = [Curve("fixed_scene", fixed, FIXED_COLOR, "", "fixed scene"),
              Curve("random_scenes", random, STYLE["shared"][0], "", "random scenes")]
    last = min(fixed.last_step, random.last_step)
    late = {}
    for c in curves:
        t = c.run.train[(c.run.train.step > last / 2) & (c.run.train.step <= last)]
        late[c.key] = float(t.beta.mean())
        ctx.log("plot15", "run", c.key, c.run.name)
        ctx.log("plot15", "awakening_step", c.key, c.run.awaken)
        ctx.log("plot15", "mean_beta_of_the_second_half", c.key, late[c.key])
    ctx.log("plot15", "last_common_step", last)
    note = note_lines(
        f"{fixed.scenes_text} and {random.scenes_text[0].lower()}{random.scenes_text[1:]}, seed {fixed.seed}.",
        f"One value per training episode, up to the last step that both runs have ({last:,}). The two runs have the same",
        "reward, seed, episode length, threshold, target and encoder. Mean β of the second half of these steps:",
        f"{late['fixed_scene']:.3f} (fixed scene) and {late['random_scenes']:.3f} (random scenes).",
        "One run each, so a small gap can be chance.", harder_text(random).replace("training", "random", 1))
    page = page_for(ctx, 2.35, note)
    ax = page.axes(0.55, 0.80, 6.50, 1.55, "β in every training episode")
    values = episode_lines(ctx, ax, curves, "plot15", last)
    step_axis(ax, int(np.ceil(last / 1000)) * 1000)
    y_axis(ax, nice_ticks(values, bins=5, floor=0.4))
    ax.set_ylabel("dormant ratio β", labelpad=3)
    target_line(ax, fixed.target)
    if random.full_difficulty < last:
        full_difficulty_line(ax, random, text=True)
    name_target(ax, fixed.target)
    page.legend(Line2D([], [], color=c.color, lw=1.6, label=c.label) for c in curves)
    page.note(note)
    page.save("plot15_fixed_and_random_scenes.png")


# ------------------------------------------------------------------------------------------------------ plot 16
def group_of(run: Run) -> str:
    """Which group an earlier run belongs to (GROUPS)."""
    if run.learned_to_pick:
        return "learned"
    return "awake" if run.awaken else "never"


def reward_name(run: Run) -> str:
    """"potential_v3pro" -> "v3pro"."""
    return str(run.cfg.get("reward_mode")).replace("potential_", "")


def at_the_end(run: Run) -> tuple[float, float]:
    """β and the ripe picks per episode in the last 100K steps of a run."""
    t = run.train[run.train.step > run.last_step - LAST_STEPS]
    return float(t.beta.mean()), float(t.ripe.mean())


def plot16(ctx, runs: list[Run]) -> None:
    """The earlier runs in fixed scenes (DrM paper, Figure 11). Left: β over the training, one line per run. Right: β and the
    picks at the end of each run. The colours are the groups: never awake, awake without regular picks, learned to pick."""
    if not runs:
        raise NotDrawable(f"no earlier run in a fixed scene with {OLD_RUN:,} steps or more")
    members = {g: [r for r in runs if group_of(r) == g] for g in GROUPS}
    note = earlier_note(runs, members)
    page = page_for(ctx, 2.50, note)
    left = page.axes(0.55, 0.80, 4.25, 1.70, "β over the training, one line per run")
    right = page.axes(5.25, 0.80, 1.80, 1.70, f"Last {steps_text(LAST_STEPS)} steps of each run")
    for rank, group in ((2, "awake"), (1, "never"), (0, "learned")):
        for r in members[group]:
            earlier_run(ctx, page, left, right, r, group, rank)
    for ax in (left, right):
        y_axis(ax, FIFTHS, labels=ax is left)
        target_line(ax, runs[0].target)
    step_axis(left, int(np.ceil(max(r.last_step for r in runs) / 500_000)) * 500_000)
    left.set_ylabel("dormant ratio β", labelpad=3)
    name_target(left, runs[0].target)
    never = [(at_the_end(r)[0], reward_name(r)) for r in members["never"]]
    for y, (_, name) in zip(spread([beta for beta, _ in never], 0.075), never):
        right.text(0.25, y, f"{name} reward", va="center", fontsize=7.5, color=INK2)
    right.set_xlim(-0.15, FIXED_RIPE)
    right.set_xticks(range(FIXED_RIPE + 1))
    right.set_xlabel(f"ripe picks per episode (of {FIXED_RIPE})", labelpad=2)
    right.grid(axis="y", color=GRID, lw=0.75)
    page.legend(Line2D([], [], color=color, marker=marker, lw=1.6, ms=4.6, mec="white", mew=0.4,
                       label=f"{text} ({len(members[g])} run{'s' if len(members[g]) != 1 else ''})")
                for g, (color, marker, text) in GROUPS.items() if members[g])
    page.note(note)
    page.save("plot16_earlier_runs.png")


def earlier_run(ctx, page, left, right, run: Run, group: str, rank: int) -> None:
    """One earlier run: its line in the left panel (finished blocks) and its point in the right one."""
    color, marker, _ = GROUPS[group]
    s, (beta, picks) = run.block("beta"), at_the_end(run)
    s = s._replace(value=np.where(s.finished, s.value, np.nan))
    draw_series(page, left, run.middle, s, color, marker, rank, RATIO)
    right.plot([picks], [beta], ls="", marker=marker, ms=6, color=color, mec="white", mew=0.6, clip_on=False,
               zorder=5 - rank)
    ctx.log("plot16", run.name, {
        "reward": run.cfg.get("reward_mode"), "group": group, "awakening_step": run.awaken, "last_step": run.last_step,
        "beta_per_block": s.value, "beta_last_100K_steps": beta, "ripe_picks_per_episode_last_100K_steps": picks})


def earlier_note(runs, members) -> str:
    """The note of Plot 16: what the groups are, and in what else the runs differ."""
    seeds = ", ".join(map(str, sorted({r.seed for r in runs})))
    learned = members["learned"]
    below = len(members["awake"]) + len(learned)
    order = "" if any(r.awaken is None for r in learned) else \
        (f"No run learned to pick while β stayed above the target; {below} runs got below it, and {len(learned)} of them "
         "learned.")
    rewards = "; ".join(f"{GROUPS[g][2]}: {', '.join(dict.fromkeys(map(reward_name, rs)))}"
                        for g, rs in members.items() if rs)
    other = [name for key, name in SETTINGS.items() if len({str(r.cfg.get(key)) for r in runs}) > 1]
    return note_lines(
        f"Fixed scenes, seed {seeds}: {len(runs)} earlier runs with {steps_text(OLD_RUN)} steps or more.",
        f"One point = one finished block of {steps_text(runs[0].block_size)} steps.",
        "Awake: β was below the target at least once.",
        "Learned to pick: at least half of the training episodes have a ripe pick in each of the last two finished blocks.",
        order,
        f"This does not show a cause, because the groups also have different rewards ({rewards})"
        + (f", and the runs differ in {', '.join(other)}." if other else "."))


# ------------------------------------------------------------------------------------------------------ plot 19
def reactions(run: Run) -> dict:
    """What DrM makes of β: its three formulas (DrM/agents/drm_mv.py) with the settings of a run."""
    c = run.cfg
    return {"sigma": lambda b, target: 1 / (1 + np.exp(-c["dormant_temp"] * (b - target))),
            "lambda": lambda b, target: c["target_lambda"] / (1 + np.exp(c["lambda_temp"] * (b - target))),
            "alpha": lambda b, target: np.clip(1 - c["perturb_rate"] * b, c["min_perturb_factor"], c["max_perturb_factor"])}


def common_blocks(runs, n: int) -> list[int]:
    """The last n blocks that are finished in all these runs."""
    blocks = np.nonzero(np.logical_and.reduce([r.finished("train", r.last_step) for r in runs]))[0][-n:]
    if not len(blocks):
        raise NotDrawable("no finished block yet")
    return [int(b) for b in blocks]


def reaction_points(ctx) -> tuple[list[tuple[Curve, float]], list[int]]:
    """The markers of Plot 19 (run, β) and the blocks that β is the mean of: every run of experiment 2 at its own threshold.
    Before experiment 2: the baseline at its threshold and the same network measured at 0.1."""
    base, mode = ctx.roles.baseline, ctx.roles.mode
    if base is None:
        raise NotDrawable(f"the baseline of experiment 2 is missing ({ctx.roles.missing[mode]})")
    if ctx.roles.variants:
        curves = runs_only(ctx.roles.exp2())
        blocks = common_blocks([c.run for c in curves], 2)
        return [(c, float(c.run.block("beta").value[blocks].mean())) for c in curves], blocks
    blocks, tau = common_blocks([base], 2), OTHER_TAUS[0]
    points = [(Curve("baseline", base, *STYLE[mode], f"baseline, β at its threshold τ {base.threshold:g}"),
               float(base.block("beta").value[blocks].mean()))]
    larger = float(np.mean([base.beta_at(tau, [b]) for b in blocks]))
    if np.isfinite(larger):
        name = f"the same network measured at τ {tau:g}"
        points.append((Curve(f"same_network_at_{tau:g}", base, TAU_COLOR[tau], VARIANT_STYLE[mode][0][1], name), larger))
    else:
        ctx.remarks.append(f"Plot 19: only one marker, no dormant ratio measured at {tau:g} "
                           f"({base.no_dormancy or 'not in dormancy.csv'})")
    return points, blocks


def plot19(ctx) -> None:
    """How DrM reacts to the dormant ratio β (DrM paper, Figures 3 and 4): the lowest exploration noise σ, the weight on
    exploitation λ and the share α of the old weights that a perturbation keeps, as lines over β. The markers show where the
    runs are on these lines."""
    points, blocks = reaction_points(ctx)
    curves, run = [c for c, _ in points], points[0][0].run
    targets = list(dict.fromkeys(c.run.target for c in curves))                     # the one of the baseline first
    steps = blocks_text(run, blocks[0], blocks[-1])
    larger = "The second marker shows what DrM would react to with the larger threshold, if the network stayed the same."
    note = note_lines(
        f"{scenes_and_seeds(curves)} Lines: DrM's formulas with the settings of the runs. Markers:",
        f"each run at its mean β of steps {steps}, measured at its own threshold. {TAU_NOTE}" if ctx.roles.variants else
        f"the mean β of steps {steps}. {larger if len(points) > 1 else ''}",
        "σ: the noise is never below this line; DrM's fixed noise schedule can keep it higher, mostly early in training.",
        "α does not depend on the target: one line for all runs." if len(targets) > 1 else "")
    y = 0.80 if len(targets) == 1 else 0.96
    page = page_for(ctx, y + 1.30, note)
    sigma = page.axes(0.55, y, 1.80, 1.30, "σ: lowest exploration noise")
    lam = page.axes(2.90, y, 1.80, 1.30, "λ: weight on exploitation")
    alpha = page.axes(5.25, y, 1.80, 1.30, "α: share of the old weights kept")
    reaction_panel(ctx, sigma, "sigma", points, targets)
    reaction_panel(ctx, lam, "lambda", points, targets)
    reaction_panel(ctx, alpha, "alpha", points, targets[:1])                        # α does not depend on the target
    y_axis(sigma, FIFTHS, top=1.02)
    lambda_axis(lam, run)
    y_axis(alpha, FIFTHS, top=1.02)
    ctx.log("plot19", "mean_of_steps", steps)
    ctx.log("plot19", "settings", {k: run.cfg[k] for k in REACTION_KEYS})
    page.legend(Line2D([], [], ls="", marker=c.marker, ms=5.5, color=c.color, mec="white", mew=0.5, label=c.label)
                for c in curves)
    if len(targets) > 1:
        page.legend([Line2D([], [], **line, label=f"DrM with target {t:g}")
                     for t, line in zip(targets, TARGET_LINES)], y=0.54)
    page.note(note)
    page.save("plot19_drm_reactions.png")


def reaction_panel(ctx, ax, key: str, points, targets) -> None:
    """One formula of DrM over β: one line per target, and every run at its β on the line of its own target."""
    formula = reactions(points[0][0].run)[key]
    end = 0.5 if max(beta for _, beta in points) <= 0.5 else 1.0
    betas = np.linspace(0, end, 501)
    for target, line in zip(targets, TARGET_LINES):
        ax.plot(betas, formula(betas, target), zorder=2, **line)
    for rank, (c, beta) in reversed(list(enumerate(points))):
        value = float(formula(beta, c.run.target))
        ax.plot([beta], [value], ls="", marker=c.marker, ms=5.8 + 1.2 * rank, color=c.color, mec="white", mew=0.6,
                zorder=5 - rank, clip_on=False)
        ctx.log("plot19", "beta", c.key, beta)
        ctx.log("plot19", key, c.key, value)
    ax.set_xlim(0, end)
    ax.set_xticks(np.arange(0, end + 0.01, end / 5).round(1))
    ax.set_xlabel("dormant ratio β", labelpad=2)
    ax.grid(axis="y", color=GRID, lw=0.75)
