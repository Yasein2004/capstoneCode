"""Tables 1 and 2, the rule that chooses the encoder of experiment 2, and a target for a second threshold variant.

A column of a table is a run, or all seeds of one encoder mode, with its groups of rows: {group: {row: Cell}}. Every group
comes from one small function that gets the runs of the column. A value that is missing is a text that says why.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np

from .context import harder_text, runs_only, scenes_and_seeds
from .dormancy import INPUTS, measured_on
from .roles import LABELS, differences
from .runs import (FINAL_RIPE, FINAL_UNRIPE, HALF, OTHER_TAUS, OWN, PARTS, REF_TAU, SAME, TEST_TRIALS, NotDrawable, Run,
                   Seeds, Series, full_test, singles)
from .style import GREY, SIM_TEXT, Curve, blocks_text, steps_text
from .trials import SAME_FINAL, final_settings, fruit_share, paired_difference

MARGIN = 0.5                                 # Table 1: the score of separate must be so much higher ...
LEARNED = 0.5                                # ... and one of the modes needs so many ripe picks per trial
STEADY = 1.25                                # Table 2: a factor is steady if its largest / smallest value is not above this
INSIDE = (0.8, 1.25)                         # Table 2: two real runs with equal settings differed by a factor of up to 1.25
RULE = ("Rule, fixed before any result: score of a run = ripe picks minus unripe picks per trial, mean of the "
        f"{TEST_TRIALS} trials of its test in training scenes. Score of a mode = mean of its runs (seeds that both modes "
        "have; a repeated run counts as one more shared run). The separate encoders go on if their score is at least "
        f"{MARGIN:g} higher ({MARGIN * TEST_TRIALS:g} fruits in {TEST_TRIALS} trials). In every other case the shared "
        "encoder goes on, because it is the default; also if neither mode reaches "
        f"{LEARNED:g} ripe picks per trial. This rule chooses the setting of experiment 2. It does not show that one "
        "encoder is better: with two equally good modes it would still choose separate in up to about 1 of 3 cases with one "
        "seed and 1 of 4 with three (assumption: equal runs differ by 0.3 to 1.0 ripe picks per trial).")
FROM_BLOCK = ("From block = the first block of 100K steps from which it holds in every block until the end. Learned to pick = "
              "at least half of the training episodes have a ripe pick in each of the last two finished blocks.")
NO_TEST, NOT_FINISHED, NO_DATA, FEW = "no test yet", "not finished", "no data", "too few dormant units"
NOT_FULL = "not the full test"
FINAL, TEST = "Final test in new scenes", "Test in training scenes"


# ------------------------------------------------------------------------------------------------------ cells
class Cell(NamedTuple):
    """One cell: its text, the exact values behind it for numbers.json (one per run of the column), and what a range over
    several runs needs: the number of every run and the function that writes it."""
    text: str
    values: list | dict
    numbers: list = []
    write: Callable[[float], str] = str


def number(digits: int = 2) -> Callable[[float], str]:
    """A function that writes a number with this many digits and a real minus sign."""
    return lambda v: f"{round(float(v), digits) + 0.0:,.{digits}f}".replace("-", "\u2212")


def mean_text(numbers: list, write) -> str:
    """The mean over the seeds, or "no mean" while a seed has no value."""
    return "no mean" if any(isinstance(v, str) for v in numbers) else write(np.mean(numbers))


def cell(numbers: list, write=number(), one: str = "", values: list | None = None) -> Cell:
    """One run: its number, or the text `one`. Several seeds: "mean (value | value | value)", in the order of the seeds."""
    words = [v if isinstance(v, str) else write(v) for v in numbers]
    if len(words) == 1 or isinstance(numbers[0], str) and len(set(words)) == 1:
        text = one or words[0]
    else:
        text = f"{mean_text(numbers, write)} ({' | '.join(words)})"
    return Cell(text, values or numbers, numbers, write)


def trials(pairs: list) -> Cell:
    """k of n trials: "96 of 180 (53%)". Several seeds: in percent, "52% (53% | 55% | 48%)"."""
    percent, first = [p if isinstance(p, str) else 100 * p[0] / p[1] for p in pairs], pairs[0]
    one = "" if isinstance(first, str) else f"{first[0]} of {first[1]} ({percent[0]:.0f}%)"
    return cell(percent, "{:.0f}%".format, one, pairs)


def interval(triples: list, write, reason: str) -> Cell:
    """A value with its 95% interval: "0.43 [0.10 to 0.77]", or with the reason why it has none: "1.0 (2 of 200 fruits)".
    Several seeds: only the values, their mean has no interval."""
    first, one = triples[0], ""
    if not isinstance(first, str):
        value, *ends = (write(v) if np.isfinite(v) else "" for v in first)
        one = f"{value} [{' to '.join(ends)}]" if all(ends) else f"{value} ({reason})"
    return cell([t if isinstance(t, str) else t[0] for t in triples], write, one, triples)


def lowest_to_highest(c: Cell) -> Cell:
    """The same cell for equal runs: "37% to 51%"."""
    found = [v for v in c.numbers if not isinstance(v, str)]
    if not found:
        return c
    low, high = c.write(min(found)), c.write(max(found))
    more = "" if len(found) == len(c.numbers) else f" ({len(found)} of {len(c.numbers)} runs)"
    return c._replace(text=(low if low == high else f"{low} to {high}") + more)


def yes_no(values: list, what: str) -> Cell:
    """"yes" or "no". Several runs: "2 of 3 seeds" (`what` = seeds). A text in `values`: the training is not finished."""
    if len(values) == 1:
        return Cell(values[0] if isinstance(values[0], str) else "yes" if values[0] else "no", values)
    waiting = sum(isinstance(v, str) for v in values)
    more = f" ({waiting} not finished)" if waiting else ""
    return Cell(f"{sum(v is True for v in values)} of {len(values)} {what}{more}", values)


# ------------------------------------------------------------------------------------------------------ the rule of Table 1
def score(test: dict) -> float:
    """Ripe picks minus unripe picks per trial, mean over the trials of a test in training scenes."""
    return float(np.mean(np.subtract(test["picked"], test["unripe"])))


def no_score(run: Run) -> str:
    """Why a run has no score yet; "" if it has one."""
    if not run.done:
        return f"the training is at step {run.last_step:,} of {run.steps:,}"
    if run.test is None:
        return "no test in training scenes yet"
    step = run.test["checkpoint_step"]
    return f"its test used the checkpoint at step {step:,}, not the end of the training" if step < run.end else ""


def decide(found) -> dict:
    """Which encoder goes on to experiment 2, over all seeds (RULE). encoder: "shared", "separate", or None = not decided
    yet; text: the answer with the reason; scores: of every run and of both modes."""
    both = {r.seed for r in found.shared} & {r.seed for r in found.separate}
    runs = {"shared": [r for r in (*found.shared, *found.repeat) if r.seed in both],
            "separate": [r for r in found.separate if r.seed in both]}
    name = lambda r: f"seed {r.seed}" + ", repeated run" * (r in found.repeat)  # noqa: E731
    waiting = [f"no run with {text}" for mode, text in (("shared", "the shared encoder"), ("separate", "separate encoders"))
               if not getattr(found, mode)] or ["the two encoder modes have no seed in common"] * (not both)
    for mode in runs:
        waiting += [f"{LABELS[mode]}, {name(r)}: {no_score(r)}" for r in runs[mode] if no_score(r)]
    if waiting:
        hint = " (--repeat none leaves the repeated run out)" if any("repeated run" in w for w in waiting) else ""
        return {"encoder": None, "text": f"Not decided yet: {'; '.join(waiting)}{hint}.", "scores": {}}
    mean = {mode: float(np.mean([score(r.test) for r in rs])) for mode, rs in runs.items()}
    more, write = mean["separate"] - mean["shared"], number()
    gap = f" Separate minus shared: {number(1)(more * TEST_TRIALS)} fruits in {TEST_TRIALS} trials; " \
          f"{MARGIN * TEST_TRIALS:g} are needed."
    if max(np.mean([np.mean(r.test["picked"]) for r in rs]) for rs in runs.values()) < LEARNED - 1e-9:
        encoder, gap = "shared", ""
        answer = f"Neither mode learned to pick (less than {LEARNED:g} ripe picks per trial); the shared encoder stays."
    elif more >= MARGIN - 1e-9:
        encoder, answer = "separate", "The separate encoders go on."
    else:
        encoder, answer = "shared", "The shared encoder goes on."
    each = ", ".join(f"{LABELS[mode]} {write(mean[mode])} ({' | '.join(f'{name(r)}: {write(score(r.test))}' for r in rs)})"
                     for mode, rs in runs.items())
    text = f"{answer} Scores (ripe minus unripe picks per trial): {each}.{gap}".replace("\u2212", "-")     # for the console
    return {"encoder": encoder, "text": text,
            "scores": {**mean, "runs": {r.name: score(r.test) for rs in runs.values() for r in rs}}}


# ------------------------------------------------------------------------------------------------------ rows: tests
def final_trials(run: Run, ripe: int | None = None):
    """The trials of the final test with this number of ripe fruits, or why they are missing. None: all 24 combinations of
    the full test; a test with fewer fruits is easier, so its mean must not stand beside that of a full one."""
    if run.final is None or ripe not in (None, *run.final["settings"]["ripe"]):
        return NO_TEST
    plan, rows = run.final["settings"], run.final["rows"]
    if ripe is None and not full_test(plan):
        return NOT_FULL
    numbers, unripe = (FINAL_RIPE, FINAL_UNRIPE) if ripe is None else ([ripe], plan["unripe"])
    rows = rows[rows.ripe.isin(numbers) & rows.unripe.isin(unripe)]
    return rows if len(rows) >= len(numbers) * len(unripe) * plan["trials"] else NOT_FINISHED


def final_test_rows(runs: list[Run]) -> dict[str, Cell]:
    """The final test: trials in which every ripe fruit was picked, trials with an unripe pick, how many ripe fruits were
    reached per trial, and the ripe fruits picked in %, the last three over all trials together."""
    def count(rows, column: str, unripe: int):
        """(k, n): in k of the n trials with `unripe` or more unripe fruits, `column` is above 0."""
        if isinstance(rows, str):
            return rows
        rows = rows[rows.unripe >= unripe]
        return (int((rows[column] > 0).sum()), len(rows)) if len(rows) else NO_TEST

    table = {f"{n} ripe fruit{'s' * (n > 1)}: trials solved": trials([count(final_trials(r, n), "success", 0) for r in runs])
             for n in (1, 2, 3, 4)}
    table["1 ripe fruit: solved without an unripe pick"] = trials([count(final_trials(r, 1), "success_clean", 0) for r in runs])
    table["trials with an unripe pick"] = trials([count(final_trials(r), "unripe_grasped", 1) for r in runs])
    every = [final_trials(r) for r in runs]
    table["ripe stems between the open fingers per trial (all numbers of fruits)"] = cell([
        t if isinstance(t, str) else NO_DATA if t.stems_reached.isna().any() else float(t.stems_reached.mean()) for t in every])
    first = "" if isinstance(every[0], str) else f"{int(every[0].ripe_picked.sum())} of {int(every[0].ripe.sum())} fruits"
    table["ripe fruits picked (%), all numbers of fruits"] = interval(
        [t if isinstance(t, str) else fruit_share(t.ripe_picked, t.ripe) for t in every], number(1), first)
    return table


def test_rows(runs: list[Run]) -> dict[str, Cell]:
    """The test in training scenes."""
    get = lambda value: [value(r.test) if r.test else NO_TEST for r in runs]  # noqa: E731
    table = {"ripe picks per trial": cell(get(lambda t: float(np.mean(t["picked"])))),
             "unripe picks per trial": cell(get(lambda t: float(np.mean(t["unripe"])))),
             "score (ripe minus unripe picks per trial)": cell(get(score))}
    if runs[0].random:
        percent = get(lambda t: fruit_share(t["picked"], t["present"]))
        fruits = get(lambda t: f"{sum(t['picked'])} of {sum(t['present'])} fruits")
        table["ripe fruits picked (%)"] = interval(percent, number(1), fruits[0])
    for i, what in enumerate(("at least 1 ripe pick", "at least 2 ripe picks", "at least 3 ripe picks",
                              "all ripe fruits picked")):
        table[f"trials with {what}"] = trials(get(lambda t: (t["at_least"][i], t["trials"])))
    return table


def same_trials(runs: list[Run], other: list[Run]) -> Cell:
    """Ripe picks per trial of `runs` minus those of `other`, for random scenes: all runs are tested in the same scenes, so
    they can be compared trial by trial."""
    def pair(a: dict | None, b: dict | None):
        if not a or not b:
            return NO_TEST
        return paired_difference(a, b) if a["present"] == b["present"] else "not the same scenes"

    return interval([pair(a.test, b.test) for a, b in zip(runs, other)], number(), "too few trials differ")


# ------------------------------------------------------------------------------------------------------ rows: training
def last_block(run: Run, s: Series | None):
    """The value of the last block of the training, or why there is none."""
    if s is None or not s.finished[-1] or not np.isfinite(s.value[-1]):
        return NO_DATA if run.done else NOT_FINISHED
    return float(s.value[-1])


def evaluation_rows(runs: list[Run]) -> dict[str, Cell]:
    """The evaluations of the last two blocks, all their episodes together."""
    def last_two(run: Run, table, value):
        if not run.done or len(run.eval) and run.eval.step.max() < run.end:          # the last one comes after the training
            return NOT_FINISHED
        if table is None or not len(run.eval):
            return NO_DATA
        return float(value(table[table.step > (run.n_blocks - 2) * run.block_size]))

    rows = {"ripe picks per episode": cell([last_two(r, r.eval, lambda t: t.ripe.mean()) for r in runs])}
    if runs[0].random:
        rows["ripe fruits picked (%)"] = cell([
            last_two(r, None if r.scenes is None else r.scenes[r.scenes.split == "eval"],
                     lambda t: 100 * t.ripe_picked.sum() / t.ripe.sum()) for r in runs], number(1))
    return rows


def first_pick(run: Run):
    """Steps from the start of an episode to its first ripe pick: median of the last block."""
    if not run.done:
        return NOT_FINISHED
    steps = run.steps_to_first_pick(run.n_blocks - 1)
    return steps if np.isfinite(steps) else "no ripe pick" if (run.path / "picks.csv").is_file() else NO_DATA


def training_rows(runs: list[Run]) -> dict[str, Cell]:
    """The training episodes of the last block."""
    last = lambda get, write: cell([last_block(r, get(r)) for r in runs], write)  # noqa: E731
    per_100 = lambda s: s._replace(value=100 * s.value)  # noqa: E731
    picking = lambda r: r.reward_part("picking") if r.reward_has_parts else None  # noqa: E731
    percent = {"ripe fruits picked (%)": last(lambda r: None if r.scenes is None else r.fruit_share("train"), number(1))
               } if runs[0].random else {}
    return {"ripe picks per episode": last(lambda r: r.block("ripe"), number(2)), **percent,
            "unripe picks per 100 episodes": last(lambda r: per_100(r.block("unripe")), number(1)),
            "cumulative reward (median)": last(lambda r: r.block("reward", "median"), number(0)),
            "reward from picking (median)": last(picking, number(0)),
            "steps until the first ripe pick (median of the episodes with one)":
                cell([first_pick(r) for r in runs], number(0))}


def learning_rows(runs: list[Run], what: str = "seeds") -> dict[str, Cell]:
    """From which block on half of the training episodes have at least 1, 2, 3 ripe picks; and: did the run learn to pick?"""
    waiting = lambda r: f"not yet (at {steps_text(r.last_step)})"  # noqa: E731

    def from_block(run: Run, k: int) -> str:
        block = run.half_from(k)
        if block is not None:
            return blocks_text(run, block)
        return waiting(run) if not run.done else "not until the end" if (run.at_least(k).value >= HALF).any() else "never"

    rows = {}
    for k in (1, 2, 3):
        blocks = [from_block(r, k) for r in runs]
        rows[f"at least {k} ripe pick{'s' * (k > 1)} in half of the episodes, from block"] = Cell(" | ".join(blocks), blocks)
    learned = [True if r.learned_to_pick else False if r.done else waiting(r) for r in runs]
    return {**rows, "learned to pick": yes_no(learned, what)}


# ------------------------------------------------------------------------------------------------------ rows: DrM
def parts(ctx) -> list[tuple[str, str, str]]:
    """The six network parts: name in a table, network and part in dormancy.csv."""
    titles = [(ctx.title(key), net, part) for key, (net, part), _ in PARTS]
    return [(title[0].lower() + title[1:], net, part) for title, net, part in titles]


def dormancy_rows(ctx, runs: list[Run], same_inputs: bool) -> dict[str, Cell]:
    """Dormant units (%) of the last block: "7.3 (same inputs 12.1)", or "7.3 (7.1 | 7.5 | 7.3); same inputs 12.1"."""
    rows, write = {}, number(1)
    for name, net, part in [*parts(ctx), ("whole encoder", "encoder", "all")]:
        own, same = ([last_block(r, r.dormancy(net, part, REF_TAU, source=source)) for r in runs] for source in (OWN, SAME))
        rows[name] = c = cell(own, write)
        if same_inputs and not any(isinstance(v, str) for v in own + same):
            more = f"same inputs {mean_text(same, write)}"
            rows[name] = Cell(f"{c.text} ({more})" if len(runs) == 1 else f"{c.text}; {more}",
                              {"own_training_data": own, "same_512_inputs": same})
    return rows


def signal(runs: list[Run], column: str) -> Cell:
    """beta, sigma or lambda: the mean of the last block."""
    return cell([last_block(r, r.block(column)) for r in runs], number(3))


def signal_rows(runs: list[Run]) -> dict[str, Cell]:
    """DrM's four signals."""
    alpha = [float(np.mean(r.alpha[1])) if r.alpha and len(r.alpha[1]) else NO_DATA for r in runs]
    return {"awakening (step)": cell(["not awake" if r.awaken is None else r.awaken for r in runs], number(0)),
            "dormant ratio β, last block": signal(runs, "beta"),
            "exploration noise σ, last block": signal(runs, "sigma"),
            "weight on exploitation λ, last block": signal(runs, "lambda"),
            "share of the old weights kept α, mean of all perturbations": cell(alpha, number(3))}


def larger_threshold(ctx, base: Run, tau: float, net: str, part: str, source: str) -> Cell:
    """The baseline measured at the threshold of a variant / the baseline measured at 0.025, smallest to largest block from
    the second one on: one network, two measuring thresholds."""
    if abs(tau - REF_TAU) < 1e-9:
        return Cell("1 (same threshold)", [1.0])
    s = base.ratio(net, part, tau, ctx.min_units, source)
    if s is None or not s.finished[1:].any():
        return Cell(NO_DATA if s is None else NOT_FINISHED, [])
    v = s.value[1:][s.finished[1:] & np.isfinite(s.value[1:])]
    if not len(v):
        return Cell(FEW, [])
    low, high = float(v.min()), float(v.max())
    return Cell(f"{low:.2f} to {high:.2f}, {'steady' if high / low <= STEADY else 'changes'}", [low, high])


def of_training(ctx, base: Run, run: Run, equal: list[Run], net: str, part: str, blocks: list[int], source: str) -> Cell:
    """A variant / the baseline, both measured at the threshold of the variant: two networks, one measuring threshold.
    Inside: equal runs can differ as much (INSIDE, or from the lowest to the highest equal run)."""
    at = lambda r: r.pooled(net, part, run.threshold, blocks, source)  # noqa: E731
    percent, units = at(base)
    if units < ctx.min_units:
        return Cell(FEW, [])
    factor, others = at(run)[0] / percent, [at(r)[0] / percent for r in equal if r.measured(source)[blocks].all()]
    low, high = min([INSIDE[0], *others]), max([INSIDE[1], *others])
    return Cell(f"{factor:.2f}, {'inside' if low <= factor <= high else 'outside'}",
                {"factor": factor, "inside_from": low, "inside_to": high, "equal_runs": others})


def factor_groups(ctx, base: Run, run: Run, equal: list[Run], source: str) -> dict[str, dict[str, Cell]]:
    """What the threshold of a variant did: to the number of dormant units (one network), and to the network."""
    logged = base.dorm and run.dorm
    try:
        blocks = ctx.last_blocks([base, run], 2, source) if logged else []
    except NotDrawable:                                                # no finished block yet
        blocks = []
    missing = Cell(NOT_FINISHED if logged else NO_DATA, [])
    trained = {"last two finished blocks": Cell(blocks_text(run, blocks[0], blocks[-1]), blocks) if blocks else missing}
    for name, net, part in parts(ctx):
        trained[name] = of_training(ctx, base, run, equal, net, part, blocks, source) if blocks else missing
    beta = NO_DATA if base.done else NOT_FINISHED
    if base.measured(OWN)[-1]:
        beta = base.beta_at(run.threshold, [base.n_blocks - 1])
    return {
        f"Factor of the larger threshold: baseline at this τ / baseline at τ {REF_TAU:g}":
            {name: larger_threshold(ctx, base, run.threshold, net, part, source) for name, net, part in parts(ctx)},
        "Factor of the training: this run / baseline, both at this τ": trained,
        "Dormant ratio β of the baseline, measured at this τ": {"own training data, last block": cell([beta], number(3))}}


def equal_factors(ctx, base: Run, variant: Run, equal: list[Run], source: str) -> dict[str, dict[str, Cell]]:
    """The two factors for the runs with the baseline's settings, lowest to highest: is the factor of the larger threshold the
    same in every one of them, and how far do their networks differ by chance (the baseline itself is 1)?"""
    def span(values: list) -> Cell:
        return Cell(f"{min(values):.2f} to {max(values):.2f}", values) if values else Cell(FEW, [])

    (larger, rows), (trained, cells), _ = factor_groups(ctx, base, variant, equal, source).items()
    every = {name: [larger_threshold(ctx, r, variant.threshold, net, part, source) for r in (base, *equal)]
             for name, net, part in parts(ctx)}
    return {larger: {name: span([v for c in every[name] for v in c.values]) for name in rows},
            trained: {name: span([1.0, *cells[name].values["equal_runs"]]) if isinstance(cells[name].values, dict) else
                      Cell(cells[name].text, []) for name in rows}}


# ------------------------------------------------------------------------------------------------------ files
TEX = str.maketrans({"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "$": r"\$", "{": r"\{",
                     "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "|": "$|$", "<": "$<$", ">": "$>$",
                     "\u2212": "$-$", "\u00a0": "~", "α": r"$\alpha$", "β": r"$\beta$", "λ": r"$\lambda$",
                     "σ": r"$\sigma$", "τ": r"$\tau$"})


def tex(text: str) -> str:
    """A text for LaTeX: special characters, Greek letters, a long dash in 100K-200K, no line break inside "τ 0.1"."""
    text = re.sub(r"(?<=[τt]) (?=0\.)", "\u00a0", text)
    return re.sub(r"(?<![a-z])-(?![a-z])", "--", text).translate(TEX)


def head(c: Curve) -> str:
    """The head of a column; for the mean of several seeds also the order of their values."""
    mean = isinstance(c.run, Seeds) and c.key != "equal"
    return f"{c.label}: mean (seed {' | '.join(map(str, c.run.seeds))})" if mean else c.label


def write_table(ctx, name: str, title: str, columns: list[tuple[Curve, dict]], notes: list[str], factor_notes=()) -> None:
    """<name>.csv for a spreadsheet and, for real runs, thesis/<name>.tex; every cell also goes to numbers.json. The groups
    with factors and their notes get a second file <name>_factors.tex, because one page cannot hold them all."""
    heads, notes, groups = [head(c) for c, _ in columns], [n for n in notes if n], {}
    for _, column in columns:                                          # all rows, in the order in which they come first
        for group, rows in column.items():
            groups.setdefault(group, {}).update(dict.fromkeys(rows))
    lines = []                                                         # label and texts of a row; no texts: a group heading
    for group, rows in groups.items():
        lines.append((group, []))
        for row in rows:
            cells = {c.key: column[group][row] for c, column in columns if row in column.get(group, {})}
            lines.append((row, [cells[c.key].text if c.key in cells else "-" for c, _ in columns]))
            ctx.log(name, "rows", group, row, {k: {"text": c.text, "values": c.values} for k, c in cells.items()})
    ctx.log(name, "columns", {c.key: h for (c, _), h in zip(columns, heads)})
    with (ctx.out / f"{name}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([f"{title} ({SIM_TEXT})" if ctx.simulated else title, *heads])
        w.writerows([label, *(texts or [""] * len(heads))] for label, texts in lines)
        w.writerows([[], *([note] for note in (*notes, *factor_notes))])
    ctx.written.append(f"{name}.csv")
    ctx.captions.append((f"{name}.csv", "\n".join((*notes, *factor_notes))))
    if ctx.simulated:
        return
    (ctx.out / "thesis").mkdir(exist_ok=True)
    cut = next((i for i, (label, texts) in enumerate(lines) if not texts and label.startswith("Factor")), len(lines))
    for stem, part, comments in ((name, lines[:cut], notes), (f"{name}_factors", lines[cut:], (notes[0], *factor_notes))):
        if part:
            write_tex(ctx.out / "thesis" / f"{stem}.tex", title, heads, part,
                      [*(f"{c.label}: {c.run.name}" for c, _ in columns), *comments])
            ctx.written.append(f"thesis/{stem}.tex")


def write_tex(path: Path, title: str, heads: list[str], lines: list[tuple[str, list[str]]], comments: list[str]) -> None:
    """The table for the thesis, as wide as the text. The caption is written in the thesis."""
    n = len(heads)
    first, left = max(0.30, 0.55 - 0.07 * n), r">{\raggedright\arraybackslash}p"   # first: width of the labels (of the text)
    use = rf"Use: \input{{{path.stem}}} inside a table environment, e.g. with \footnotesize. Packages: booktabs, array"
    path.write_text("\n".join([
        *(f"% {c}" for c in (title, use, *comments)),
        rf"\begin{{tabular}}{{@{{}}{left}{{{first:.3f}\linewidth}}*{{{n}}}{{{left}"
        rf"{{\dimexpr {(1 - first) / n:.3f}\linewidth-2\tabcolsep}}}}@{{}}}}",
        r"\toprule", " & ".join(["", *map(tex, heads)]) + r"\\", r"\midrule",
        *(" & ".join(map(tex, (label, *texts))) + r"\\" if texts else
          rf"\addlinespace \multicolumn{{{n + 1}}}{{@{{}}l@{{}}}}{{\textit{{{tex(label)}}}}}\\" for label, texts in lines),
        r"\bottomrule", r"\end{tabular}", ""]), encoding="utf-8")


# ------------------------------------------------------------------------------------------------------ the two tables
def test_notes(ctx, columns: list[tuple[Curve, dict]], table: str) -> list[str]:
    """What the rows of the two tests mean, as far as there are tests; a remark if the final tests are not the same test."""
    runs, notes = [r for c, _ in columns for r in singles(c.run)], []
    final, test = [r.final["settings"] for r in runs if r.final], [r.test for r in runs if r.test]
    if differences([r for r in runs if r.final], "", final_settings, SAME_FINAL):
        ctx.remarks.append(f"{table}: do not compare the final tests, their settings differ ({', '.join(SAME_FINAL)})")
    if final:
        notes.append(f"Final test: {final[0]['trials']} trials for every number of ripe and unripe fruits, always in new "
                     "scenes, the same for every run. Solved = every ripe fruit picked. Unripe picks: of the trials with "
                     "unripe fruits.")
    if test:
        where = ("in new scenes of the training kind, the same for every run, without exploration noise" if runs[0].random else
                 "in the fixed scene, with the exploration noise that the run had at the end")
        notes.append(f"Test in training scenes: {test[0]['trials']} trials {where}.")
    if any("[" in c.text for _, groups in columns for group in (FINAL, TEST) for c in groups[group].values()):
        notes.append("[x to y] = 95% interval for these trials of one trained network, not for other seeds.")
    return notes


def table1(ctx, decision: dict) -> None:
    """Which encoder goes on? One column per run, or one per encoder mode with the mean of its seeds."""
    curves = ctx.exp1("Table 1")
    runs, run = {c.key: singles(c.run) for c in curves}, curves[0].run
    logged = [r for rs in runs.values() for r in rs if r.dorm]
    same_inputs = bool(logged) and ctx.roles.found.same_inputs(logged)
    if logged and not same_inputs:
        ctx.remarks.append("Table 1: dormant units only on own training data, because the runs have no common 512 inputs")
    if ctx.roles.variants and decision["encoder"] not in (None, ctx.roles.mode):
        ctx.remarks.append(f"Table 1: the rule chooses the {LABELS[decision['encoder']]}, but the runs of experiment 2 have "
                           f"the {LABELS[ctx.roles.mode]}")
    two, one = (blocks_text(run, max(run.n_blocks - n, 0), run.n_blocks - 1) for n in (2, 1))
    columns = []
    for c in curves:
        rs, test = runs[c.key], test_rows(runs[c.key])
        if run.random and c.key != "shared" and "shared" in runs:
            test["ripe picks per trial, minus shared on the same trials"] = same_trials(rs, runs["shared"])
        speed = [ms if np.isfinite(ms := r.update_ms()) else NO_DATA for r in rs]
        columns.append((c, {
            FINAL: final_test_rows(rs), TEST: test, f"Evaluations of the last two blocks ({two})": evaluation_rows(rs),
            f"Training, last block ({one})": training_rows(rs), "Learning in training": learning_rows(rs),
            f"Dormant units (%), last block ({one})": dormancy_rows(ctx, rs, same_inputs),
            "DrM's signals and speed": {
                "dormant ratio β, last block": signal(rs, "beta"), "exploration noise σ, last block": signal(rs, "sigma"),
                "time per update (ms), median": cell(speed, number(1))}}))
    write_table(ctx, "table1", "Table 1: Which encoder goes on?", columns, [
        scenes_and_seeds(curves), *test_notes(ctx, columns, "Table 1"),
        "Evaluations: without exploration noise" + (f", always the same {run.eval_episodes} scenes." if run.random else "."),
        FROM_BLOCK, harder_text(run),
        f"Dormant units: measured on {INPUTS[OWN]}, threshold τ {REF_TAU:g}; same inputs = measured on {INPUTS[SAME]}. "
        "Whole encoder = the filters of the shared encoder over both cameras together, or the filters of both separate "
        "encoders.",
        RULE, f"Result over all seeds: {decision['text']}"])


def table2(ctx) -> None:
    """What did the threshold do? The baseline, the variants, and how far all runs with the baseline's settings differ."""
    curves = ctx.roles.exp2()
    main, equal = runs_only(curves), [c.run for c in curves if c.key.startswith("equal")]
    base, source = main[0].run, measured_on(ctx, "Table 2")
    known = [r for r in equal if r.dorm and (source == OWN or ctx.roles.found.same_inputs([base, r]))]
    two, one = (blocks_text(base, max(base.n_blocks - n, 0), base.n_blocks - 1) for n in (2, 1))

    def groups(runs: list[Run]) -> dict[str, dict[str, Cell]]:
        test = test_rows(runs)
        if base.random and runs != [base]:
            test["ripe picks per trial, minus baseline on the same trials"] = same_trials(runs, [base] * len(runs))
        return {"DrM's signals": signal_rows(runs), FINAL: final_test_rows(runs), TEST: test,
                f"Evaluations of the last two blocks ({two})": evaluation_rows(runs),
                f"Training, last block ({one})": training_rows(runs), "Learning in training": learning_rows(runs, "runs")}

    columns, chance = [(main[0], groups([base]))], []
    columns += [(c, {**groups([c.run]), **factor_groups(ctx, base, c.run, known, source)}) for c in main[1:]]
    if equal:
        every = Seeds([base, *equal])
        label = f"equal runs (chance): lowest to highest of {len(every.runs)}"
        table = {group: {name: lowest_to_highest(c) for name, c in rows.items()}
                 for group, rows in groups(every.runs).items()}
        if known and len({c.run.threshold for c in main[1:]}) == 1:
            table |= equal_factors(ctx, base, main[1].run, known, source)
        columns.append((Curve("equal", every, GREY, "", label), table))
        names = ", ".join("repeated run" if r in ctx.roles.found.repeat else f"seed {r.seed}" for r in equal)
        chance = [f"Equal runs = the baseline and the other runs with its settings ({names}): this is how much runs differ "
                  "by chance."]
        ctx.log("table2", "equal_runs", [r.name for r in every.runs])
    write_table(ctx, "table2", "Table 2: What did the threshold do?", columns, [
        scenes_and_seeds(main), *test_notes(ctx, columns, "Table 2"), *chance, FROM_BLOCK, harder_text(base)], [
        f"This τ = the training threshold of the run in this column. The factors are measured on {INPUTS[source]}.",
        "Factor of the larger threshold: smallest to largest block of 100K steps, from the second block on. Steady = "
        f"largest / smallest is not above {STEADY:g}: the larger threshold only amplifies the number.",
        f"Factor of the training: inside = between {INSIDE[0]:g} and {INSIDE[1]:g}"
        + ", or between the lowest and the highest equal run" * bool(equal) + ": equal runs can differ as much.",
        f"Too few dormant units = fewer than {ctx.min_units:g} on average."])


def second_target(ctx) -> str:
    """A target for a second variant at threshold 0.1 that keeps sigma and lambda close to the baseline: the baseline's
    target + (its beta measured at 0.1 - its beta at its own threshold), both on its own training data. "" if unknown."""
    run, tau = ctx.roles.baseline, OTHER_TAUS[0]
    if run is None or ctx.roles.mean:
        return ""
    blocks = np.nonzero(run.measured(OWN))[0][-2:]
    own, high = run.beta_at(run.threshold, blocks), run.beta_at(tau, blocks)
    if not np.isfinite([own, high]).all():
        return ""
    target, steps = run.target + high - own, blocks_text(run, blocks[0], blocks[-1])
    ctx.numbers["target_for_a_second_variant"] = {"training_threshold": tau, "target": target, "steps": steps,
                                                  "beta_of_the_baseline": {f"{run.threshold:g}": own, f"{tau:g}": high}}
    return (f"target for a second variant at training threshold {tau:g}: {run.target:g} + ({high:.3f} - {own:.3f}) = "
            f"{target:.2f} (beta of the baseline measured at {tau:g} and at {run.threshold:g}, steps {steps})")
