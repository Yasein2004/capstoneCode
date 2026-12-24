"""Tests of the trained networks: Plots 5 and 12 (test in training scenes) and Plot 13 (final test in new scenes, with 1 to 4
ripe and 0 to 5 unripe fruits). The tables use the intervals and the paired difference of this module too."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patheffects import Normal, Stroke
from matplotlib.transforms import offset_copy

from .context import runs_only, scenes_and_seeds
from .roles import LABELS, differences
from .runs import NotDrawable, Run, Seeds, full_test, singles
from .style import GREY, GRID, INK, LEARN_W, LEARN_X, LINE, STYLE, Curve, Page, note_lines, steps_text, y_axis

DRAWS = 10_000                               # random sets of trials for one interval
FEW = 3                                      # with fewer trials with a ripe pick there is no interval of the picks
MOST = 4                                     # compare_final_tests: more runs cannot be told apart in one figure
ONE_NETWORK = "Thin lines: 95% interval for these trials of one trained network, not for other seeds."
BARS = ("at_least_1", "at_least_2", "at_least_3", "all_ripe", "unripe_pick")   # Plots 5 and 12: trials with ...
# Equal in all tests of one figure
SAME_TEST = ("seed", "trials", "checkpoint_step", "ripe fruits in the scenes")
SAME_FINAL = ("seed", "trials", "steps_per_ripe", "scene_config_sha256", "MuJoCo version")


# ------------------------------------------------------------------------------------------------------ intervals
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% interval of k trials out of n (Wilson), from 0 to 1."""
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def share(k: int, n: int) -> list[float]:
    """k trials out of n in %, and the 95% interval."""
    return [100.0 * v for v in (k / n, *wilson(k, n))]


def resampled(values, weights) -> tuple[float, float, float]:
    """Sum of the values / sum of the weights over all trials, and its 95% interval from 10,000 random sets of the trials
    (always the same sets). Whole trials are drawn, because the fruits of one scene are not independent. The interval is nan
    if fewer than 3 trials have a value other than 0: it would be much too narrow."""
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    low = high = math.nan
    if np.count_nonzero(values) >= FEW:
        draw = np.random.default_rng(0).integers(len(values), size=(DRAWS, len(values)))
        low, high = np.percentile(values[draw].sum(axis=1) / weights[draw].sum(axis=1), (2.5, 97.5))
    return float(values.sum() / weights.sum()), float(low), float(high)


def no_interval(picked, present) -> bool:
    """Fewer than 3 trials with a ripe pick, or fewer than 3 with a ripe fruit left: the interval would be much too narrow."""
    picked, present = np.asarray(picked), np.asarray(present)
    return min(np.count_nonzero(picked), np.count_nonzero(picked < present)) < FEW


def fruit_share(picked, present) -> tuple[float, float, float]:
    """Ripe fruits picked / ripe fruits in the scenes (%) over all trials, and the 95% interval (nan: see no_interval)."""
    value, *ends = (100.0 * v for v in resampled(picked, present))
    return (value, math.nan, math.nan) if no_interval(picked, present) else (value, *ends)


def picked_share(rows: pd.DataFrame) -> tuple[float, float, float] | list[float]:
    """The same for trials of the final test. With 1 ripe fruit in every trial it is the success rate, with its interval."""
    if (rows.ripe == 1).all():
        return share(int(rows.ripe_picked.sum()), len(rows))
    return fruit_share(rows.ripe_picked, rows.ripe)


def per_trial(values) -> tuple[float, float, float]:
    """Mean per trial, and the 95% interval (nan: too few trials with a value other than 0)."""
    return resampled(values, np.ones(len(values)))


def paired_difference(test_a: dict, test_b: dict) -> tuple[float, float, float]:
    """Ripe fruits per trial of test a minus test b (Run.test) in the same scenes, and the 95% interval (nan: too few trials
    differ). A scene is drawn for both tests together, so easy and hard scenes do not make the interval wider."""
    if test_a["seed"] != test_b["seed"] or test_a["present"] != test_b["present"]:
        raise NotDrawable("the two tests were not made in the same scenes")
    return per_trial(np.subtract(test_a["picked"], test_b["picked"]))


# ------------------------------------------------------------------------------------------------------ which tests
def with_test(ctx, curves: list[Curve], plot: str, why) -> list[Curve]:
    """The runs that have a test; `why(run)` = "" or the reason why a run has none, which is remarked. A mean over the seeds
    uses only the seeds that are tested in every encoder mode, and at least two of them."""
    keep, gone = [], []
    for c in curves:
        several = isinstance(c.run, Seeds)
        gone += [f"{c.label}{f', seed {r.seed}' if several else ''}: {why(r)}" for r in singles(c.run) if why(r)]
        runs = [r for r in singles(c.run) if not why(r)]
        if runs:
            keep.append(c._replace(run=Seeds(runs) if several else runs[0]))
    if keep and all(isinstance(c.run, Seeds) for c in keep):
        seeds = set.intersection(*(set(c.run.seeds) for c in keep))
        keep = [c._replace(run=Seeds([r for r in c.run.runs if r.seed in seeds])) for c in keep if len(seeds) > 1]
    if not keep:
        raise NotDrawable("; ".join(gone))
    if gone:
        ctx.remarks.append(f"{plot}: drawn without {'; '.join(gone)}")
    return keep


def with_test_exp2(ctx, plot: str, why) -> list[Curve]:
    """Experiment 2: the baseline, at least one variant, and all equal runs together as one grey entry."""
    curves = ctx.roles.exp2()
    if all(why(v) for v in ctx.roles.variants):
        raise NotDrawable("; ".join(f"variant {i + 1}: {why(v)}" for i, v in enumerate(ctx.roles.variants)))
    equal = [c for c in curves if c.key.startswith("equal")]
    together = [equal[0]._replace(key="equal_runs", run=Seeds([c.run for c in equal]))] if equal else []
    return with_test(ctx, runs_only(curves) + together, plot, why)


def same_test(runs: list[Run], settings, keys) -> None:
    """One figure compares runs in the same test. `settings(run)` returns the values that belong to `keys`."""
    lines = differences(runs, "test", settings, keys)
    if lines:
        raise NotDrawable("these tests cannot be drawn together:\n" + "\n".join(lines))


def is_mean(curves: list[Curve]) -> bool:
    """The figure shows means over the seeds, not single runs."""
    return isinstance(curves[0].run, Seeds)


def logged(run, each: list) -> list | dict:
    """For numbers.json: value and interval of one run, or the mean and the value of every run."""
    values = [e[0] for e in each]
    return list(each[0]) if len(each) == 1 else {"mean": float(np.mean(values)), "seeds": run.seeds, "values": values}


def log_runs(ctx, plot: str, curves: list[Curve]) -> None:
    """Which runs stand behind every entry of the legend."""
    for c in curves:
        ctx.log(plot, "legend", c.key, {"label": c.label, "runs": [r.name for r in singles(c.run)]})


def equal_text(curves: list[Curve]) -> list[str]:
    """The sentence about the grey entry of experiment 2."""
    n = [len(c.run.runs) for c in curves if c.key == "equal_runs"]
    return ["Grey: one more run with the settings of the baseline." if k == 1 else
            f"Grey: mean of {k} more runs with the settings of the baseline, dots: the single runs." for k in n]


# ------------------------------------------------------------------------------------------------------ plots 5 and 12
def bar_axes(page: Page, top: float, random: bool) -> dict:
    """The panels of Plots 5 and 12. Returns the place of every bar: its panel and its middle on the x-axis."""
    def panel(x: float, w: float, title: str, *bars: str):
        ax = page.axes(x, top, w, 1.5, title)
        y_axis(ax, range(0, 101, 25), labels=x < 1, top=103)
        ax.grid(axis="y", color=GRID, lw=0.75)
        ax.tick_params(axis="x", length=0, pad=13)
        ax.set_xlim(-0.55, len(bars) - 0.45)
        ax.set_xticks(range(len(bars)), bars)
        return ax

    a = panel(0.55, 3.35 if random else 4.90, "Trials with at least this many ripe picks", "at least 1", "at least 2",
              "at least 3", "all ripe" if random else "all 4")
    a.set_ylabel("trials (%)", labelpad=3)
    b = panel(6.06 if random else 5.85, 0.99 if random else 1.20, "Unripe pick", "1 or more")
    places = {**{key: (a, x) for x, key in enumerate(BARS[:4])}, BARS[4]: (b, 0)}
    if random:
        places["ripe_fruits"] = panel(4.28, 1.42, "Ripe fruits picked", "% of all ripe fruits"), 0
    return places


def bars_of(test: dict) -> dict:
    """The bars of one test: the number under each bar, and its height with the 95% interval (%)."""
    bars = {key: (str(k), share(k, test["trials"])) for key, k in zip(BARS, (*test["at_least"], test["with_unripe"]))}
    fruits = fruit_share(test["picked"], test["present"])
    return {**bars, "ripe_fruits": (percent_text(fruits[0]), fruits)}


def bar_figure(ctx, curves: list[Curve], plot: str, name: str, own_noise: bool = False) -> None:
    """Trials with at least 1, 2, 3 and all ripe picks, and with an unripe pick. Random scenes: also the ripe fruits picked
    in % of all ripe fruits. own_noise: the legend shows the exploration noise of every run in its test."""
    runs = [r for c in curves for r in singles(c.run)]
    same_test(runs, lambda r: {**r.test, "ripe fruits in the scenes": r.test["present"]}, SAME_TEST)
    note, extra = bar_note(curves, own_noise), 0.14 if own_noise else 0.0
    page = Page(ctx, 2.77 + extra + LINE * (note.count("\n") + 1))
    places, pitch = bar_axes(page, 0.80 + extra, runs[0].random), min(0.36, 0.80 / len(curves))
    for i, c in enumerate(curves):
        found = [bars_of(r.test) for r in singles(c.run)]
        for key, (ax, x) in places.items():
            each = [f[key][1] for f in found]
            if len(found) == 1:
                number = found[0][key][0]
            else:                                              # a mean over the seeds has a number, the grey bar has none
                number = percent_text(np.mean([e[0] for e in each])) if is_mean(curves) else ""
            bar(ax, x + (i - (len(curves) - 1) / 2) * pitch, 0.83 * pitch, c.color, each, number)
            ctx.log(plot, "percent_and_95", key, c.key, logged(c.run, each))
        for r in singles(c.run):
            test = {k: v for k, v in r.test.items() if v is not None}          # random scenes: no noise, so no sigma
            ctx.log(plot, "tests", r.name, {**test, "ripe_fruits_picked": sum(test["picked"]),
                                            "ripe_fruits_in_the_scenes": sum(test["present"])})
    ctx.log(plot, "ripe_fruits_per_scene", float(np.mean(runs[0].test["present"])))
    log_runs(ctx, plot, curves)
    page.legend((Patch(color=c.color, label=noise_label(c) if own_noise else c.label) for c in curves), y=0.37 + extra / 2,
                handleheight=0.9, handlelength=1.1, columnspacing=1.3)
    page.note(note)
    page.save(name)


def bar(ax, x: float, width: float, color: str, each: list, number: str) -> None:
    """One bar with a number under it. `each` = value, low and high end of every run. One run: the thin line is its interval.
    Several runs: the bar is their mean, every run is a dot."""
    values = [e[0] for e in each]
    if any(values):                                            # no bar for 0: the number and the thin line show it
        ax.bar(x, np.mean(values), width=width, color=color, zorder=2)
    if len(each) == 1:
        ax.plot([x, x], each[0][1:], color=INK, lw=1.0, zorder=3, solid_capstyle="butt",         # visible on dark bars too
                path_effects=[Stroke(linewidth=2.2, foreground="white"), Normal()])
    else:
        ax.plot(x + np.linspace(-0.28, 0.28, len(values)) * width, values, ls="", marker="o", ms=3.2, mfc="white", mec=INK,
                mew=0.8, zorder=4, clip_on=False)
    ax.annotate(number, (x, 0), xytext=(0, -3), textcoords="offset points", ha="center", va="top", fontsize=7.5, color=INK,
                annotation_clip=False)


def percent_text(v: float) -> str:
    """27% or, below 1%, 0.5%."""
    return f"{v:.1f}%" if 0 < v < 1 else f"{v:.0f}%"


def noise_label(c: Curve) -> str:
    """The name of a run and the exploration noise of its test (fixed scene)."""
    sigma = sorted({f"{r.test['sigma']:.2f}" for r in singles(c.run)})
    return f"{c.label}\ntested with noise σ {sigma[0]}{f' to {sigma[-1]}' if len(sigma) > 1 else ''}"


def bar_note(curves: list[Curve], own_noise: bool) -> str:
    """Which scenes and seed, what was tested, what the marks mean, and which runs have too few picks for an interval."""
    random, mean, test = curves[0].run.random, is_mean(curves), singles(curves[0].run)[0].test
    n = f"{test['trials']} trials{' per seed' if mean else ''}"
    text = [scenes_and_seeds(runs_only(curves))]
    if random:
        text.append(f"Test with {n}, without exploration noise: each in another random scene of the training kind, the same "
                    f"{test['trials']} scenes for every run ({np.mean(test['present']):.0f} ripe fruits per scene on "
                    f"average).")
    elif own_noise:
        text.append(f"Test with {n} in the training scene, every run with its own exploration noise: a gap can also come "
                    f"from the noise.")
    else:
        text.append(f"Test with {n} in the training scene, with exploration noise.")
    text.append(f"All {'ripe' if random else 4} = success.")
    if mean:
        text.append("Bars and numbers: mean of the seeds in %. Dots: the single seeds.")
    else:
        text.append(f"Numbers under the bars: trials out of {test['trials']}{', or % of all ripe fruits' if random else ''}. "
                    f"{ONE_NETWORK}")
    text += equal_text(curves)
    one = {c.label: singles(c.run)[0].test for c in curves if len(singles(c.run)) == 1}
    few = [f"{name}, {sum(t['picked'])} of {sum(t['present'])} ripe fruits" for name, t in one.items()
           if random and no_interval(t["picked"], t["present"])]
    if few:
        text.append(f"No interval with fewer than {FEW} trials with a ripe pick, or with a ripe fruit left: {'; '.join(few)}.")
    return note_lines(*text)


NO_TEST = lambda run: "" if run.test else run.no_test  # noqa: E731


def plot05(ctx) -> None:
    """Test in training scenes, experiment 1: what the trained networks reach in scenes like those of their training."""
    bar_figure(ctx, with_test(ctx, ctx.exp1("Plot 5"), "Plot 5", NO_TEST), "plot05", "plot05_test.png")


def plot12(ctx) -> None:
    """Test in training scenes, experiment 2. In the fixed scene every run is tested with its own exploration noise, which
    follows from its threshold and target."""
    curves = with_test_exp2(ctx, "Plot 12", NO_TEST)
    bar_figure(ctx, curves, "plot12", "plot12_test.png", own_noise=not curves[0].run.random)


# ------------------------------------------------------------------------------------------------------ plot 13
def finished_cells(final: dict) -> pd.DataFrame:
    """The trials of a final test, without a combination of ripe and unripe fruits that is not complete."""
    return final["rows"].groupby(["ripe", "unripe"]).filter(lambda g: len(g) >= final["settings"]["trials"])


def no_final(run: Run) -> str:
    """Why a run has no point in Plot 13; "" if it has one."""
    if run.final is None:
        return run.no_final
    return "" if len(finished_cells(run.final)) else f"its final test has only {run.final['state']}"


def final_settings(run: Run) -> dict:
    """The settings of a final test. Another version of the simulator MuJoCo means other physics."""
    s = run.final["settings"]
    return {**s, "MuJoCo version": s.get("environment", {}).get("versions", {}).get("mujoco", "not recorded")}


def right_titles(ripe: list[int], unripe: list[int]) -> list[str]:
    """The titles of the right column of Plot 13. With 1 ripe fruit alone there is none: every number of the column would
    repeat the success rate."""
    if ripe == [1]:
        return []
    return ["Ripe fruits picked (%)"] + ["Trials with an unripe pick (%)"] * (len(ripe) > 2 and unripe[-1] > 0)


def final_axes(page: Page, top: float, ripe: list[int], unripe: list[int]) -> tuple[list, list]:
    """The panels of Plot 13: one per number of ripe fruits, and the right column."""
    place = lambda row, col, title, width: page.axes(LEARN_X[col], top + 1.80 * row, width, 1.3, title)  # noqa: E731
    left = [place(i // 2, i % 2, f"{r} ripe fruit{'s' * (r > 1)}", LEARN_W if len(ripe) > 1 else 4.04)
            for i, r in enumerate(ripe)]
    right = [place(i, 2, t, LEARN_W) for i, t in enumerate(right_titles(ripe, unripe))]
    for i, ax in enumerate(left):
        y_axis(ax, range(0, 101, 25), labels=i % 2 == 0, top=103)
        ax.set_ylabel("" if i % 2 else "success rate (%)", labelpad=3)
        ax.set_xlabel("unripe fruits in the scene" if i + 2 >= len(ripe) else "", labelpad=2)
        ax.set_xticks(unripe)
        ax.set_xlim(unripe[0] - 0.55, unripe[-1] + 0.55)
    for i, ax in enumerate(right):
        y_axis(ax, range(0, 101, 25), top=103)
        ax.set_xlabel("ripe fruits in the scene" if i == len(right) - 1 else "", labelpad=2)
        ax.set_xticks(ripe)
        ax.set_xlim(ripe[0] - 0.55, ripe[-1] + 0.55)
    for ax in left + right:
        ax.grid(axis="y", color=GRID, lw=0.75)
    return left, right


def final_points(ax, i: int, n: int, c: Curve, tables: list[pd.DataFrame], by: str, value) -> dict:
    """The points of run i of n in one panel, beside those of the other runs: one per number of fruits (column `by`) that all
    tables have. value(trials) = value, low and high end. Returns the numbers for numbers.json."""
    groups = [dict(list(t.groupby(by))) for t in tables]
    found = {int(k): [value(g[k]) for g in groups] for k in sorted(set.intersection(*map(set, groups)))}
    x = np.array(list(found)) + (i - (n - 1) / 2) * 0.72 / max(n, 3)
    mark = dict(ls="", marker=c.marker or "D", color=c.color, mec="white", mew=0.4, clip_on=False)
    if len(tables) == 1:
        ax.vlines(x, [e[0][1] for e in found.values()], [e[0][2] for e in found.values()], color=c.color, lw=1.0, zorder=3)
    else:                                                      # every seed is a dot beside the mean, on the outer side
        beside = offset_copy(ax.transData, ax.figure, 4.0 if 2 * i >= n else -4.0, 0, units="points")
        for j in range(len(tables)):
            dot = {**mark, "marker": "o", "ms": 2.6, "mew": 0.3}
            ax.plot(x, [e[j][0] for e in found.values()], transform=beside, zorder=3, **dot)
    ax.plot(x, [np.mean([v[0] for v in e]) for e in found.values()], ms=4.4 if c.marker else 3.8, zorder=4, **mark)
    return {f"{k} {by}": logged(c.run, e) for k, e in found.items()}


def final_panels(left: list, right: list, ripe: list[int], unripe: list[int], trials: int) -> list[tuple]:
    """What every panel shows: axes, name in numbers.json, column of its x-axis, its trials, and the value of some trials."""
    def whole(t: pd.DataFrame) -> pd.DataFrame:
        """Only the numbers of ripe fruits with all numbers of unripe fruits: with the easy scenes only, a point of the right
        column would be too high."""
        return t.groupby("ripe").filter(lambda g: len(g) == len(unripe) * trials)

    panels = [(ax, f"success_rate_percent_{r}_ripe", "unripe", lambda t, r=r: t[t.ripe == r],
               lambda g: share(int(g.success.sum()), len(g))) for ax, r in zip(left, ripe)]
    more = [("ripe_fruits_picked_percent", "ripe", whole, picked_share),
            ("trials_with_an_unripe_pick_percent", "ripe", lambda t: whole(t).query("unripe > 0"),
             lambda g: share(int((g.unripe_grasped > 0).sum()), len(g)))]
    return panels + [(ax, *m) for ax, m in zip(right, more)]


def final_figure(ctx, curves: list[Curve], plot: str, name: str, any_runs: bool = False) -> None:
    """Success rate against the number of unripe fruits, one panel per number of ripe fruits (Fig. 7 of the Fruit Gym
    paper). Right column, all numbers of unripe fruits together: ripe fruits picked (of all ripe fruits), and trials with an
    unripe pick (of the trials with unripe fruits). any_runs: runs with different training, one line per run in the legend."""
    runs = [r for c in curves for r in singles(c.run)]
    same_test(runs, final_settings, SAME_FINAL if any_runs else (*SAME_FINAL, "checkpoint_step"))
    tables = {id(r): finished_cells(r.final) for r in runs}
    ripe, unripe = (sorted({int(v) for t in tables.values() for v in t[k]}) for k in ("ripe", "unripe"))
    note = final_note(curves, any_runs, len(right_titles(ripe, unripe)))
    more = 0.165 * (len(curves) - 1) if any_runs else 0.0
    page = Page(ctx, 0.77 + more + 1.80 * ((len(ripe) + 1) // 2) + LINE * (note.count("\n") + 1))
    left, right = final_axes(page, 0.80 + more, ripe, unripe)
    for ax, key, by, choose, value in final_panels(left, right, ripe, unripe, runs[0].final["settings"]["trials"]):
        for i, c in enumerate(curves):
            chosen = [choose(tables[id(r)]) for r in singles(c.run)]
            ctx.log(plot, key, c.key, final_points(ax, i, len(curves), c, chosen, by, value))
    log_runs(ctx, plot, curves)
    for r in runs:
        log_trials(ctx, plot, r, tables[id(r)])
    marks = [Line2D([], [], ls="", marker=c.marker or "D", ms=5 if c.marker else 4.4, color=c.color, mec="white", mew=0.4,
                    label=c.label) for c in curves]
    for i, row in enumerate([[m] for m in marks] if any_runs else [marks]):
        page.legend(row, y=0.37 + 0.165 * i, handlelength=0.8)
    page.note(note)
    page.save(name)


def final_note(curves: list[Curve], any_runs: bool, right: int) -> str:
    """Which scenes and seed, what is new for these networks in the final test, what the marks mean, and unfinished tests.
    right: number of panels in the right column."""
    runs, mean = [r for c in curves for r in singles(c.run)], is_mean(curves)
    setting, fixed = runs[0].final["settings"], [not r.random for r in runs]
    if all(fixed):
        known = "The 5 backgrounds are new to these networks too: in training they saw only the background campus."
    elif any(fixed):
        known = ("The 5 backgrounds are new to the runs of the fixed scene, which saw only the background campus; the other "
                 "runs know them from their training.")
    else:
        known = "The 5 backgrounds were also in the training."
    few = [c.label for c in curves for r in singles(c.run) if len(singles(c.run)) == 1
           and any(no_interval(g.ripe_picked, g.ripe) for n, g in finished_cells(r.final).groupby("ripe") if n > 1)]
    text = [] if any_runs else [scenes_and_seeds(runs_only(curves))]
    text += [f"Final test in new scenes, the same for every run, without exploration noise: one berry per plant, no leaves. No "
             f"network was trained on such scenes. {known}",
             f"One point = {setting['trials']} trials{' per seed' if mean else ''}"
             + ("; right column: all numbers of unripe fruits together, " if right else "")
             + (".", "in % of all ripe fruits.",
                "above in % of all ripe fruits, below in % of the trials with unripe fruits.")[right],
             f"Success = all ripe fruits picked within {setting['steps_per_ripe']} steps per ripe fruit, even if an unripe "
             f"fruit was picked too.",
             "Large marks: mean of the seeds. Small dots: the single seeds (equal ones cover each other)." if mean else
             ONE_NETWORK, *equal_text(curves)]
    if few and right:
        text.append(f"Ripe fruits picked: no interval with fewer than {FEW} trials with a ripe pick, or with a ripe fruit left "
                    f"({', '.join(few)}).")
    unfinished = [f"{c.label} ({r.final['state']})" for c in curves for r in singles(c.run) if r.final["state"]]
    if unfinished:
        text.append(f"Test not finished: {', '.join(unfinished)}.")
    part = [c.label for c in curves for r in singles(c.run) if not full_test(r.final["settings"])]
    if 0 < len(part) < len(runs):                              # else the panels show it
        text.append(f"Only a part of this test was played: {', '.join(dict.fromkeys(part))}.")
    return note_lines(*text)


def log_trials(ctx, plot: str, run: Run, rows: pd.DataFrame) -> None:
    """The counts of one final test for numbers.json: per number of ripe and unripe fruits, and per background."""
    def count(g: pd.DataFrame) -> dict:
        return {"trials": len(g), "successes": int(g.success.sum()), "ripe_picks": int(g.ripe_picked.sum()),
                "successes_without_an_unripe_pick": int(g.success_clean.sum()),
                "trials_with_an_unripe_pick": int((g.unripe_grasped > 0).sum())}

    s = run.final["settings"]
    ctx.log(plot, "tests", run.name, {"folder": run.final["folder"], "unfinished": run.final["state"],
                                      **{k: s[k] for k in ("trials", "seed", "steps_per_ripe", "checkpoint_step")}})
    for (r, u), g in rows.groupby(["ripe", "unripe"]):
        ctx.log(plot, "counts", run.name, f"{r} ripe", f"{u} unripe", count(g))
    for background, g in rows.dropna(subset=["background"]).groupby("background"):
        ctx.log(plot, "counts_per_background", run.name, str(background), {**count(g), "ripe_fruits": int(g.ripe.sum())})


def plot13(ctx) -> None:
    """Final test in new scenes: one figure for experiment 1 and one for experiment 2."""
    figures = [("experiment 1", lambda: with_test(ctx, ctx.exp1("Plot 13"), "Plot 13", no_final), "plot13",
                "plot13_final_test.png")]
    if ctx.roles.variants:
        figures.append(("experiment 2", lambda: with_test_exp2(ctx, "Plot 13, experiment 2", no_final), "plot13_exp2",
                        "plot13_final_test_exp2.png"))
    reasons = []
    for experiment, curves, plot, name in figures:             # one of the two may exist without the other
        try:
            final_figure(ctx, curves(), plot, name)
        except NotDrawable as reason:
            reasons.append(f"{experiment}: {reason}")
    if reasons:
        raise NotDrawable("; ".join(reasons))


def compare_final_tests(ctx, runs: list[Run]) -> None:
    """Plot 13 for any runs (--final-test RUN RUN ...), also from different kinds of scenes: all play the same test."""
    if len({r.simulated for r in runs}) > 1:
        raise NotDrawable("simulated and real runs must not be drawn together")
    if len(runs) > MOST:
        raise NotDrawable(f"{len(runs)} runs are too many for one figure; choose at most {MOST}")
    curves = with_test(ctx, [Curve(f"run_{i + 1}", r, "", "", r.name) for i, r in enumerate(runs)], "Plot 13", no_final)
    runs = [c.run for c in curves]
    curves = [Curve(c.key, c.run, *style, label) for c, style, label in zip(curves, run_styles(runs), run_labels(runs))]
    final_figure(ctx, curves, "plot13_compared", "plot13_final_test_compared.png", any_runs=True)


def run_labels(runs: list[Run]) -> list[str]:
    """One line per run: training scenes, encoder, seed and steps; the reward, threshold and target only if they differ."""
    more = [(f"reward {r.cfg.get('reward_mode')}", f"τ {r.threshold:g}", f"target {r.target:g}") for r in runs]
    differ = [len(set(column)) > 1 for column in zip(*more)]
    labels = [", ".join([r.scenes_text, LABELS["separate" if r.separate else "shared"], f"seed {r.seed}",
                         f"{steps_text(r.final['settings']['checkpoint_step'])} steps"]
                        + [m for m, d in zip(own, differ) if d]) for r, own in zip(runs, more)]
    return [f"{t}, run {r.name[:15]}" if labels.count(t) > 1 else t for t, r in zip(labels, runs)]


def run_styles(runs: list[Run]) -> list[tuple[str, str]]:
    """Colour and marker by the training: random scenes in the colours of the two encoder modes, the fixed scene in black and
    grey. A second run with the same kind of training gets a free colour."""
    own = {(True, False): STYLE["shared"], (True, True): STYLE["separate"],               # random scenes, separate encoders
           (False, False): (INK, "D"), (False, True): (GREY, "^")}
    free = [("#00b894", "s"), ("#f2a600", "v"), ("#6a4ce2", "D")]
    return [own.pop((r.random, r.separate), None) or free.pop(0) for r in runs]
