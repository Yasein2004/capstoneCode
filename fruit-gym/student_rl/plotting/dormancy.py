"""Dormant units of the networks: Plots 3 and 4 (experiment 1), Plots 6, 8, 10 and 11 (experiment 2).

Every run measures its networks on two kinds of inputs, and each has one job:
  own training data     how dormant is a network while it trains? The solid lines of Plot 3, and Plot 4.
  the same 512 inputs   are the networks of two runs different? The dashed lines of Plot 3, and Plots 6, 8, 10 and 11.
Without common 512 inputs, Plot 3 has no dashed lines, Plots 6, 10 and 11 use the own training data and say so, and Plot 8
is not drawn: only the 512 inputs are measured right before and after a perturbation.
"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .context import TAU_NOTE, harder_text, runs_only, scenes_and_seeds, side_text
from .runs import JUMP_PARTS, OTHER_TAUS, OWN, PARTS, REF_TAU, SAME, NotDrawable, Run, singles
from .style import (DASH, GRID, GRID_W, GRID_X, HEAT_COLORS, HEAT_EDGES, INK, INK2, TAU_COLOR, Curve, Page, blocks_text,
                    draw_series, keys, mark_size, nice_ticks, note_lines, page_for, side, spread, step_axis, step_ticks,
                    steps_text, y_axis)

INPUTS = {OWN: "each run's own training data", SAME: "the same 512 inputs for all runs"}
OTHER_DATA = "A gap between two runs can also come from different training data."
ROW = 0.165                                  # inches between two rows of the legend, as in Page.legend
KEY = "#a0a0a0"                              # Plot 3: the grey of the two entries that explain the lines; no run has it

# The 22 layers of Plot 4: every layer that ends in a ReLU
_CONV = [(f"conv{i}", f"conv {i}") for i in (1, 2, 3, 4)]
LAYERS = (("Encoder\ncamera 1", [("encoder", "cam0", a, b) for a, b in _CONV]),
          ("Encoder\ncamera 2", [("encoder", "cam1", a, b) for a, b in _CONV]),
          ("Actor", [("actor", "state_mlp", "state_mlp.0", "arm state"), ("actor", "fusion", "fusion.0", "fusion"),
                     ("actor", "policy", "policy.0", "head layer 1"), ("actor", "policy", "policy.1", "head layer 2")]),
          ("Critic", [("critic", "state_mlp", "state_mlp.0", "arm state"), ("critic", "fusion", "fusion.0", "fusion"),
                      ("critic", "q1", "q1.0", "Q1 layer 1"), ("critic", "q1", "q1.1", "Q1 layer 2"),
                      ("critic", "q2", "q2.0", "Q2 layer 1"), ("critic", "q2", "q2.1", "Q2 layer 2")]),
          ("Value\nfunction", [("value", "state_mlp", "state_mlp.0", "arm state"), ("value", "fusion", "fusion.0", "fusion"),
                     ("value", "v", "v.0", "head layer 1"), ("value", "v", "v.1", "head layer 2")]))
ROW_H, GROUP_GAP = 0.142, 0.07               # Plot 4: height of one layer and gap between two networks (inches)
MAP_H = sum(len(rows) for _, rows in LAYERS) * ROW_H + (len(LAYERS) - 1) * GROUP_GAP

# Plot 11: no line is moved to the side (on a steep line that looks like a gap); each is thinner than the one below it
LOOKS = {"baseline": dict(lw=4.0, ms=6.2, zorder=3.0), "variant_1": dict(lw=2.1, ms=4.4, zorder=3.4),
         "variant_2": dict(lw=0.9, ms=2.9, zorder=3.8)}
EQUAL_LOOK = dict(lw=0.9, zorder=3.6)
RINGS = {"baseline": 11.5, "variant_1": 11.5, "variant_2": 7.5}     # size of the open marker at the own training threshold


# ------------------------------------------------------------------------------------------------------ runs and inputs
def no_dormancy(run) -> str:
    """Why a run has no dormancy data; "" if it has."""
    return "" if run.dorm else run.no_dormancy


def measured_on(ctx, plot: str) -> str:
    """The inputs of Plots 6, 10 and 11 and of Table 2. All use the same ones, or their numbers would not fit together."""
    runs = [r for r in (ctx.roles.baseline, *ctx.roles.variants) if r is not None and r.dorm]
    return ctx.source([Curve("", r, "", "", "") for r in runs], plot)


def equal_runs(ctx, plot: str, main: list[Curve], source: str, blocks=()) -> list[Curve]:
    """The grey lines of Plots 10 and 11. They are an extra: a run from before the dormancy log is left out, and so is one
    with other inputs or one that has not finished these blocks yet."""
    grey, keep = [c for c in ctx.roles.exp2() if c.key.startswith("equal")], []
    for c in (c for c in grey if c.run.has_log):
        why = no_dormancy(c.run)
        if not why and source == SAME and not ctx.roles.found.same_inputs([main[0].run, c.run]):
            why = "it did not measure the same 512 inputs"
        if not why and not c.run.measured(source)[list(blocks)].all():
            why = "it has not finished these blocks yet"
        if why:
            ctx.remarks.append(f"{plot}: drawn without the equal run {c.run.name}: {why}")
        else:
            keep.append(c._replace(label="_" if keep else grey[0].label))      # one entry in the legend for all of them
    return keep


def unfinished(run, source: str) -> bool:
    """The last block with dormancy data is not finished."""
    s = run.dormancy("actor", "all", REF_TAU, source=source)
    return s is not None and bool((np.isfinite(s.value) & ~s.finished).any())


# ------------------------------------------------------------------------------------------------------ words
def inputs_text(curves: list[Curve]) -> tuple[str, str]:
    """What the 512 inputs show: words in brackets, and a warning if the training has other scenes. Both are empty if the run
    folder does not say it. (Files from before 23 December 2026 have no randomize_domain: they show the fixed scene.)"""
    run = singles(curves[0].run)[0]
    made = run.inputs().get("source_config") or {}
    if "scene" not in made:
        return "", ""
    random = bool(made.get("randomize_domain"))
    scene = made["scene"] if random else made["scene"].removesuffix("_natural")      # only their random scenes differ
    shown = "random scenes" if random else "the fixed scene"
    if (random, scene) == (run.random, run.scene):
        return f" ({shown}, as in the training)", ""
    if random == run.random:
        return "", f"The 512 inputs show {'other random scenes' if random else 'another fixed scene'} than the training."
    several = sum(len(singles(c.run)) for c in curves) > 1
    return "", f"The 512 inputs show {shown}, which {'these runs never see' if several else 'this run never sees'}."


def chance_text(curves: list[Curve]) -> str:
    """How far equal runs differ, or that this is not known yet."""
    if len(runs_only(curves)) < len(curves):
        return "Grey: other runs with the settings of the baseline; they show how far equal runs differ by chance."
    return "One run per setting: a gap between two lines can also be chance."


# ------------------------------------------------------------------------------------------------------ plots 3 and 10
def legend(page: Page, *rows: list) -> None:
    """One or two rows: the runs, and what the lines mean. "block not finished" stands in the last row."""
    hollow = page.hollow
    for i, handles in enumerate(rows):
        page.hollow = hollow and i == len(rows) - 1
        page.legend(handles, y=0.37 + ROW * i)


def six_panels(ctx, page: Page, curves, plot: str, source: str, top: float) -> tuple[list, list]:
    """Dormant units (%) of the six network parts, one line per run. Returns the panels and the values in them."""
    axs, values = [], []
    for i, (key, (net, part), _) in enumerate(PARTS):
        row, col = divmod(i, 3)
        ax = page.axes(GRID_X[col], top + 2.06 * row, GRID_W, 1.63, ctx.title(key))
        step_axis(ax, curves[0].run.steps, row == 1)
        axs.append(ax)
        values.append(ctx.block_panel(page, ax, curves, lambda r: r.dormancy(net, part, REF_TAU, source=source), plot,
                                      f"dormant_percent_{key}", limits=(0, 100)))
    return axs, values


def share_row_axis(axs, values) -> None:
    """One y-axis per row of panels, taken from the data."""
    for row in (0, 1):
        ticks = nice_ticks([v for vs in values[3 * row:3 * row + 3] for v in vs])
        for col in range(3):
            y_axis(axs[3 * row + col], ticks, labels=col == 0)
        axs[3 * row].set_ylabel("dormant units (%)", labelpad=3)


def dashed_lines(ctx, axs, values, curves) -> None:
    """The panels of Plot 3 measured on the same 512 inputs: thin dashed lines, for several seeds only their mean."""
    for ax, panel, (key, (net, part), _) in zip(axs, values, PARTS):
        for c in curves:
            s = c.run.dormancy(net, part, REF_TAU, source=SAME)
            ax.plot(c.run.middle, s.value, color=c.color, lw=1.0, dashes=DASH, zorder=2, clip_on=False)
            panel.append(s.value)
            ctx.log("plot03", f"dormant_percent_{key}_same_inputs", c.key, s.value)


def plot03_note(curves, both: bool, hidden: bool) -> str:
    """`both`: with the dashed lines. `hidden`: in the encoder panels they lie behind the solid ones."""
    run, (shown, warning) = curves[0].run, inputs_text(curves)
    point = f"One point = one block of {steps_text(run.block_size)} steps, threshold τ {REF_TAU:g}."
    if not both:
        return note_lines(scenes_and_seeds(curves), point, f"Measured on {INPUTS[OWN]}.", harder_text(run),
                          OTHER_DATA if len(curves) > 1 else "")
    mean = ", only the mean" if len(singles(run)) > 1 else ""
    compare = "Compare runs with the dashed lines: same inputs. A gap that only the solid lines show can come from " \
              "different training data." if len(curves) > 1 else ""
    return note_lines(scenes_and_seeds(curves), point, f"Solid: {INPUTS[OWN]}.", harder_text(run),
                      f"Dashed: {INPUTS[SAME]}{shown}{mean}.", warning, compare,
                      "In the encoder panels the dashed lines lie behind the solid ones (numbers: Table 1)." if hidden else "")


def plot03(ctx) -> None:
    """Dormancy of the six network parts, experiment 1. Solid: on each run's own training data. Dashed and thin: on the same
    512 inputs for all runs, so that a gap between two runs is a gap between their networks."""
    curves = [c for c in ctx.exp1("Plot 3") if c.key != "repeat" or c.run.has_log]     # old runs have no dormancy log
    curves = ctx.available(curves, "Plot 3", no_dormancy)
    both, rows = ctx.roles.found.same_inputs([c.run for c in curves]), [keys(curves)]
    if both:
        lines = [Line2D([], [], color=KEY, lw=1.5, label="own training data"),
                 Line2D([], [], color=KEY, lw=1.0, dashes=DASH, label="the same 512 inputs")]
        rows = [*rows, lines] if len(rows[0]) > 2 or ctx.roles.mean else [rows[0] + lines]
    else:
        ctx.remarks.append("Plot 3: without dashed lines, because the runs did not measure the same 512 inputs")
    ctx.log("plot03", "measured_on", {"dormant_percent": INPUTS[OWN], "same_inputs": INPUTS[SAME] if both else None})
    encoder = [c.run.dormancy(net, part, REF_TAU, source=s) for c in curves for s in (OWN, SAME)[:1 + both]
               for key, (net, part), _ in PARTS if key.startswith("camera")]
    hidden = both and all(np.nanmax(s.value, initial=0.0) < 2 for s in encoder if s)      # %: two lines in one line's width
    note, top = plot03_note(curves, both, hidden), 0.80 + ROW * (len(rows) - 1)
    page = page_for(ctx, top + 3.69, note)
    axs, values = six_panels(ctx, page, curves, "plot03", OWN, top)
    if both:
        dashed_lines(ctx, axs, values, curves)
    share_row_axis(axs, values)
    legend(page, *rows)
    page.note(note)
    page.save("plot03_dormancy_parts.png")


def plot10(ctx) -> None:
    """Dormancy of the six network parts, experiment 2: all runs measured with the same threshold on the same inputs."""
    main, source = ctx.available(runs_only(ctx.roles.exp2()), "Plot 10", no_dormancy), measured_on(ctx, "Plot 10")
    curves = main + equal_runs(ctx, "Plot 10", main, source)
    ctx.log("plot10", "measured_on", INPUTS[source])
    ctx.log("plot10", "runs", {c.key: c.run.name for c in curves})
    shown, warning = inputs_text(curves) if source == SAME else ("", OTHER_DATA)
    note = note_lines(scenes_and_seeds(curves), f"One point = one block of {steps_text(curves[0].run.block_size)} steps, "
                      f"measured on {INPUTS[source]}{shown}, measuring threshold τ {REF_TAU:g}.", warning,
                      chance_text(curves), TAU_NOTE, side_text(curves))
    names = keys(curves)
    full = len(names) > 3 and any(unfinished(c.run, source) for c in curves)   # "block not finished" needs a second row
    top = 0.80 + ROW * full
    page = page_for(ctx, top + 3.69, note)
    share_row_axis(*six_panels(ctx, page, curves, "plot10", source, top))
    page.legend(names)
    page.note(note)
    page.save("plot10_dormancy_common.png")


# ------------------------------------------------------------------------------------------------------ plot 4
def heat_map(ctx, page: Page, c: Curve, x: float, y: float, names: bool) -> None:
    """The map of one run: a row per layer, a column per block, and the value of the last block as a number."""
    run, w = c.run, 2.28
    cmap, norm = ListedColormap(HEAT_COLORS), BoundaryNorm(HEAT_EDGES, len(HEAT_COLORS))
    page.text(x, y - 0.12, c.label[0].upper() + c.label[1:], fontsize=8.5, fontweight="semibold", color=INK)
    page.text(x + w + 0.30, y - 0.06, "last\nblock", ha="right", va="bottom", linespacing=0.95)
    for t, name in zip(*step_ticks(run.steps)):
        page.text(x + w * t / (run.n_blocks * run.block_size), y + MAP_H + 0.03, name, ha="center", va="top")
    page.text(x + w / 2, y + MAP_H + 0.17, "environment steps", ha="center", va="top", fontsize=8)
    for group, rows in LAYERS:
        ax = page.axes(x, y, w, len(rows) * ROW_H)
        m = np.full((len(rows), run.n_blocks), np.nan)
        for i, (net, part, layer, name) in enumerate(rows):
            s, yy = run.dormancy(net, part, REF_TAU, layer, OWN), y + (i + 0.5) * ROW_H
            if names:
                page.text(x - 0.06, yy, name, ha="right")
            if s is None or not np.isfinite(s.value).any():
                page.text(x + w / 2, yy, "no data", ha="center")
                continue
            m[i] = s.value
            page.text(x + w + 0.30, yy, f"{s.value[np.isfinite(s.value)][-1]:.0f}%", ha="right", color=INK)
            ctx.log("plot04", c.key, f"{net}/{part}/{layer}", s.value)
        ax.pcolormesh(np.arange(run.n_blocks + 1), np.arange(len(rows) + 1), np.ma.masked_invalid(m), cmap=cmap, norm=norm,
                      edgecolors="white", linewidth=0.6)
        ax.invert_yaxis()
        ax.axis("off")
        if names:
            page.text(0.10, y + (1 if "\n" in group else 0.5) * ROW_H, group, fontsize=8, fontweight="semibold", color=INK,
                      linespacing=1.0)
        y += len(rows) * ROW_H + GROUP_GAP


def heat_key(page: Page) -> None:
    """What the greys of the map mean."""
    page.text(0.10, 0.40, "dormant units in the layer (%):", fontsize=8, color=INK)
    for i, (color, low, high) in enumerate(zip(HEAT_COLORS, HEAT_EDGES, HEAT_EDGES[1:])):
        ax = page.axes(2.02 + 0.72 * i, 0.34, 0.14, 0.12)
        ax.axis("off")
        ax.add_patch(Rectangle((0, 0), 1, 1, color=color, transform=ax.transAxes))
        page.text(2.02 + 0.72 * i + 0.18, 0.40, f"over {low}" if high == 100 else f"{low} to {high}")


def plot04(ctx) -> None:
    """Dormancy layer by layer: dormant units (%) of all 22 ReLU layers in every block, one map per encoder mode, measured on
    each run's own training data."""
    curves = ctx.available([c for c in ctx.exp1("Plot 4") if c.key != "repeat"], "Plot 4", no_dormancy)
    run, top, still = curves[0].run, 0.98, [c.label for c in curves if unfinished(c.run, OWN)]
    ctx.log("plot04", "measured_on", INPUTS[OWN])
    note = note_lines(scenes_and_seeds(curves), f"One cell = one block of {steps_text(run.block_size)} steps, measured on "
                      f"{INPUTS[OWN]}, threshold τ {REF_TAU:g}.", harder_text(run),
                      f"Last block not finished: {', '.join(still)}." if still else "")
    page = page_for(ctx, top + MAP_H, note)
    for c, x in zip(curves, (1.50, 4.42)):
        heat_map(ctx, page, c, x, top, names=c is curves[0])
    heat_key(page)
    page.note(note, x=0.10)
    page.save("plot04_dormancy_layers.png")


# ------------------------------------------------------------------------------------------------------ plot 6
def ratio_panel(ctx, page: Page, ax, run: Run, key: str, lines: dict) -> None:
    """A panel of Plot 6: one line per measuring threshold, with the last value beside its last point."""
    ax.axhline(1, color=INK2, lw=1, dashes=DASH, zorder=1.5)
    last, ends = 0, []
    for tau, s in lines.items():
        draw_series(page, ax, run.middle, s, TAU_COLOR[tau], "o", 0)
        last = np.nonzero(np.isfinite(s.value))[0][-1]
        ends.append(s.value[last])
        ctx.log("plot06", f"ratio_{key}", f"{tau:g}", s.value)
        ctx.log("plot06", f"printed_last_value_{key}", f"{tau:g}", ends[-1])
    for v, y in zip(ends, spread(ends, 0.09 * np.diff(ax.get_ylim())[0])):
        ax.annotate(f"{v:.2f}", (run.middle[last], y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=7.5,
                    color=INK, annotation_clip=False, bbox=dict(fc="white", ec="none", pad=0.6))


def count_panel(ctx, ax, run: Run, key: str, net: str, part: str, source: str, block: int) -> None:
    """A panel of Plot 6 without lines: too few units are dormant for a ratio, so it says how many were in one block."""
    counts = {tau: run.pooled(net, part, tau, [block], source)[1] for tau in (REF_TAU, OTHER_TAUS[0])}
    _, units, measurements = run.dorm[(source, net, part, "all", REF_TAU)][block]
    ax.grid(False)
    ax.text(0.5, 0.5, f"dormant {'filters' if net == 'encoder' else 'units'} of {units / measurements:,.0f}:\n"
            + ", ".join(f"{round(n, 1):g} at τ {tau:g}" for tau, n in counts.items()), ha="center", va="center",
            transform=ax.transAxes, fontsize=7.5, color=INK, linespacing=1.4)
    ctx.log("plot06", f"dormant_units_{key}", {"steps": blocks_text(run, block), "units": units / measurements,
                                               **{f"{tau:g}": n for tau, n in counts.items()}})


def plot06_note(ctx, curves, source: str, found: dict) -> str:
    run, few = curves[0].run, f"fewer than {ctx.min_units:g} dormant units at τ {REF_TAU:g}"
    shown, warning = inputs_text(curves) if source == SAME else ("", "")
    inputs = f"the same 512 inputs{shown}" if source == SAME else "its own training data"
    gaps = any((np.isnan(s.value) & (s.count > 0)).any() for lines in found.values() for s in lines.values())
    return note_lines(
        scenes_and_seeds(curves), f"Only one run: {'separate encoders' if run.separate else 'shared encoder'}, trained with "
        f"τ {run.threshold:g}. The same network and {inputs}, measured with four thresholds.", warning,
        "Flat line: the other threshold only multiplies the number of dormant units.",
        "The printed values belong to the last points.", f"No point: {few}." if gaps else "",
        "" if all(found.values()) else f"Panel without lines: {few}; the numbers are the means of the last finished block.")


def plot06(ctx) -> None:
    """Only amplified? One network, measured with other thresholds and divided by its value at 0.025. A flat line means that
    the other threshold only multiplies the number of dormant units. A part with too few dormant units shows their number."""
    roles, run = ctx.roles, ctx.roles.baseline
    if roles.mean:
        raise NotDrawable("it shows one run: see the folders of the single seeds")
    if run is None or not run.dorm:
        raise NotDrawable(f"the baseline is missing ({roles.missing[roles.mode] if run is None else run.no_dormancy})")
    source, found = measured_on(ctx, "Plot 6"), {}
    block = ctx.last_blocks([run], 1, source)[0]
    for key, (net, part), _ in PARTS:
        ratios = {tau: run.ratio(net, part, tau, ctx.min_units, source) for tau in OTHER_TAUS}
        found[key] = {tau: s for tau, s in ratios.items() if s is not None and np.isfinite(s.value).any()}
    for name, value in (("run", run.name), ("measured_on", INPUTS[source]),
                        ("smallest_mean_number_of_dormant_units", ctx.min_units)):
        ctx.log("plot06", name, value)
    note = plot06_note(ctx, [Curve("baseline", run, "", "", "")], source, found)
    page = page_for(ctx, 3.77, note)
    ticks = nice_ticks([s.value for lines in found.values() for s in lines.values()], bins=4, floor=2.0)
    for i, (key, (net, part), _) in enumerate(PARTS):
        row, col = divmod(i, 3)
        ax = page.axes(GRID_X[col], 0.80 + 1.70 * row, 1.84, 1.27, ctx.title(key))
        step_axis(ax, run.steps, row == 1)
        y_axis(ax, ticks, labels=col == 0)
        if col == 0:
            ax.set_ylabel(f"dormant units,\nrelative to τ {REF_TAU:g}", labelpad=3)
        if found[key]:
            ratio_panel(ctx, page, ax, run, key, found[key])
        else:
            count_panel(ctx, ax, run, key, net, part, source, block)
    lines = [Line2D([], [], color=TAU_COLOR[t], lw=1.6, marker="o", ms=4, mec="white", mew=0.4, label=f"τ {t:g}")
             for t in OTHER_TAUS]
    page.legend(lines + [Line2D([], [], color=INK2, lw=1, dashes=DASH, label=f"τ {REF_TAU:g} itself (= 1)")],
                lead="measuring threshold:")
    page.note(note)
    page.save("plot06_amplified.png")


# ------------------------------------------------------------------------------------------------------ plot 8
def course_after(ctx, ax, c: Curve, rank: int, key: str, last: list) -> np.ndarray:
    """Top row of Plot 8: the change in the 5,000 updates after a perturbation, median over the perturbations `last`."""
    t = c.run.jumps[key].loc[last]
    mid = t.median(axis=0)[t.notna().sum(axis=0) >= max(1, len(last) / 2)]
    x, y = mid.index.to_numpy(float), mid.to_numpy(float)
    ax.plot(np.r_[-250, 0, x], np.r_[0, 0, y], color=c.color, lw=1.6, zorder=5 - 0.5 * rank, solid_joinstyle="round")
    marks = np.isin(x, np.arange(500 + 250 * rank, 5000, 1000))               # other places for each run: equal lines
    ax.plot(x[marks], y[marks], ls="", marker=c.marker, ms=4.2, color=c.color, mec="white", mew=0.4, zorder=6 - 0.5 * rank)
    ctx.log("plot08", f"course_{key}", c.key, {"updates": x, "median_change_points": y})
    return y


def right_after(ctx, ax, c: Curve, rank: int, key: str, last: list) -> np.ndarray:
    """Bottom row of Plot 8: the change right after every perturbation, one marker each."""
    now = c.run.jumps[key][0.0].dropna()
    ax.plot(now.index + side(c, 1.8), now, ls="", marker=c.marker, ms=mark_size(c, rank, 3.8), color=c.color, mec="white",
            mew=0.4, zorder=5 - 0.5 * rank, clip_on=False)
    ctx.log("plot08", f"right_after_{key}", c.key, {"step": now.index.to_numpy(), "change_points": now.to_numpy(),
                                                    "median": now.median(), "median_last": now.reindex(last).median()})
    return now.to_numpy()


def perturbation_axes(rows, values, steps: int) -> None:
    """The axes of Plot 8: one y-axis for both rows; updates on top, steps at the bottom."""
    ticks = nice_ticks(values + [[0.0]], low=None, bins=5, floor=1.0)
    gap, low = ticks[1] - ticks[0], min(np.nanmin(v) for v in values)
    room = ticks[0] - gap / 2 if low < ticks[0] + gap / 4 else None           # no marker on the lower border
    for axs in rows:
        for col, ax in enumerate(axs):
            y_axis(ax, ticks, labels=col == 0, bottom=room)
            ax.grid(axis="y", color=GRID, lw=0.75)
            ax.axhline(0, color=INK2, lw=1, dashes=DASH, zorder=1.5)
        axs[0].set_ylabel("change of dormant units\n(percentage points)", labelpad=3)
    for top, bottom in zip(*rows):
        top.set_xlim(-250, 5000)
        top.set_xticks([0, 2500, 5000], ["0", "2,500", "5,000"])
        top.set_xlabel("updates since the perturbation", labelpad=2)
        step_axis(bottom, steps)
        bottom.set_xlabel("step of the perturbation", labelpad=2)


def plot08(ctx) -> None:
    """What a perturbation does to the actor, critic Q1 and the value function. Top: the change of the dormant units over the
    updates after it, median over the second half of the perturbations. Bottom: the change right after each perturbation."""
    curves = ctx.available(runs_only(ctx.roles.exp2()), "Plot 8", lambda r: "" if len(r.jumps) == len(JUMP_PARTS) else
                           no_dormancy(r) or "no measurements around the perturbations")
    if not ctx.roles.found.same_inputs([c.run for c in curves]):
        raise NotDrawable("the runs did not measure the same 512 inputs")
    common = sorted(set.intersection(*(set(c.run.jumps["actor"].index) for c in curves)))
    last = common[len(common) // 2:]
    if not last:
        raise NotDrawable("the runs have no perturbation in common yet")
    ctx.log("plot08", "perturbations_in_the_median", last)
    shown, warning = inputs_text(curves)
    note = note_lines(scenes_and_seeds(curves), f"0 = the value just before the perturbation. Measured on {INPUTS[SAME]}"
                      f"{shown}, measuring threshold τ {REF_TAU:g}.", warning, TAU_NOTE,
                      side_text(curves, "In the lower row the"))
    page, rows, values = page_for(ctx, 4.25, note), ([], []), []
    for col, key in enumerate(JUMP_PARTS):
        for axs, y, draw in zip(rows, (1.02, 3.08), (course_after, right_after)):
            axs.append(page.axes(GRID_X[col], y, GRID_W, 1.17, ctx.title(key)))
            values += [draw(ctx, axs[-1], c, rank, key, last) for rank, c in enumerate(curves)]
    perturbation_axes(rows, values, curves[0].run.steps)
    name = f"median of the last {len(last)} perturbations, {steps_text(last[0])} to {steps_text(last[-1])}" \
        if len(last) > 1 else f"only the perturbation at step {steps_text(last[0])}"
    page.text(0.55, 0.70, f"Change over time after a perturbation ({name})", fontsize=8, color=INK)
    page.text(0.55, 2.76, "Change right after each perturbation (one marker = one perturbation)", fontsize=8, color=INK)
    page.legend(keys(curves))
    page.note(note)
    page.save("plot08_perturbation.png")


# ------------------------------------------------------------------------------------------------------ plot 11
def threshold_panel(ctx, ax, curves, key: str, net: str, part: str, taus: list, blocks: list, source: str) -> list:
    """A panel of Plot 11: dormant units (%) of one network part at every measuring threshold, one line per run, with a large
    open marker at the run's own training threshold. Returns the values."""
    x, values = np.arange(len(taus)), []
    for c in curves:
        y = np.array([c.run.pooled(net, part, t, blocks, source)[0] for t in taus])
        ok, look = np.isfinite(y), LOOKS.get(c.key, EQUAL_LOOK)
        ax.plot(x[ok], y[ok], color=c.color, marker=c.marker or None, mec="white", mew=0.4, clip_on=False,
                solid_joinstyle="round", **look)
        if c.key in RINGS:
            own = taus.index(c.run.threshold)
            ax.plot(x[own], y[own], ls="", marker=c.marker, ms=RINGS[c.key], mfc="none", mec=c.color, mew=1.4,
                    zorder=look["zorder"] + 3, clip_on=False)
        ctx.log("plot11", f"dormant_percent_{key}", c.key, dict(zip((f"{t:g}" for t in taus), y)))
        values.append(y)
    ax.set_xlim(-0.35, len(taus) - 0.65)
    ax.set_xticks(x, [f"{t:g}" for t in taus])
    ax.grid(axis="y", color=GRID, lw=0.75)
    return values


def plot11_note(curves, source: str, blocks: list, steps: str) -> str:
    shown, warning = inputs_text(curves) if source == SAME else ("", "")
    return note_lines(
        scenes_and_seeds(curves), f"One line = one network, measured with four thresholds on {INPUTS[source]}{shown}, "
        f"{'last two blocks' if len(blocks) > 1 else 'the only block'} that every run has finished ({steps}).", warning,
        "Lines on top of each other: equally dormant networks, the larger threshold only gives a larger number. Lines "
        f"apart: different networks{'' if source == SAME else ' or different training data'}.", chance_text(curves),
        TAU_NOTE, "The lines have different widths only to keep equal lines visible.")


def plot11(ctx) -> None:
    """Larger threshold or another network? Every line is one trained network, measured with four thresholds. Lines on top
    of each other: equally dormant networks, and a larger training threshold only moves the open marker to the right."""
    main, source = ctx.available(runs_only(ctx.roles.exp2()), "Plot 11", no_dormancy), measured_on(ctx, "Plot 11")
    blocks = ctx.last_blocks([c.run for c in main], 2, source)
    curves, steps = main + equal_runs(ctx, "Plot 11", main, source, blocks), blocks_text(main[0].run, blocks[0], blocks[-1])
    taus = sorted({REF_TAU, *OTHER_TAUS} | {c.run.threshold for c in curves})
    for name, value in (("measured_on", INPUTS[source]), ("blocks", steps), ("measuring_thresholds", taus),
                        ("runs", {c.key: c.run.name for c in curves})):
        ctx.log("plot11", name, value)
    note = plot11_note(curves, source, blocks, steps)
    page, axs, values = page_for(ctx, 3.85 + ROW, note), [], []
    for i, (key, (net, part), _) in enumerate(PARTS):
        row, col = divmod(i, 3)
        axs.append(page.axes(GRID_X[col], 0.80 + ROW + 1.78 * row, GRID_W, 1.27, ctx.title(key)))
        values.append(threshold_panel(ctx, axs[-1], curves, key, net, part, taus, blocks, source))
        if row == 1:
            axs[-1].set_xlabel("measuring threshold τ", labelpad=2)
    share_row_axis(axs, values)
    lines = [Line2D([], [], color=c.color, marker=c.marker or None, mec="white", mew=0.4, label=c.label,
                    **LOOKS.get(c.key, EQUAL_LOOK)) for c in curves if c.label != "_"]
    legend(page, lines, [Line2D([], [], ls="", marker="o", ms=8.0, mfc="none", mec=INK2, mew=1.4,
                                label="large open marker: the run's own training threshold")])
    page.note(note)
    page.save("plot11_threshold_curves.png")
