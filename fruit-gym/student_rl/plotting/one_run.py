"""One page for one run, also while it trains (make_plots.py --run RUN), and the same progress as a few lines of text."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

from .context import Context, episodes_text, per_block, scenes_and_seeds, success_text
from .learning import NORMAL, full_difficulty_line
from .runs import FIXED_RIPE, Run
from .signals import lambda_axis, noise_schedule
from .style import (DASH, GREY, INK, INK2, LINE, Curve, Page, draw_series, half_line, key_line, nice_ticks, note_lines,
                    step_axis, steps_text, write_free, y_axis)

PLOT = "one_run"                                  # the key in numbers.json
PANEL_W, PANEL_H = 1.78, 1.3                      # inches
ROW = 0.17                                        # inches: a row of names between the title of a panel and the panel
FEW = 5                                           # a point of one look needs at least this many episodes
STOP_STEP, STOP_EPISODES, STOP_PICKS = 500_000, 100, 10     # random scenes: when to stop a trial run (student_rl/README.md)
EXPERIMENT = "  (not for the runs of experiments 1 and 2: there a run that does not learn is a result, let it finish)"
TRAINING = Curve("training", None, GREY, "o", "training")
EVALUATION = Curve("evaluation", None, INK, "s", "evaluation")
AT_LEAST = tuple(Curve(k, None, GREY, m, f"at least {k}") for k, m in zip((1, 2, 3), "os^"))
LOOKS = {1: Curve("random_look", None, GREY, "o", "random look"), 0: Curve("normal_look", None, NORMAL, "D", "normal look")}


# ------------------------------------------------------------------------------------------------------ the page
def one_run_page(out: Path, run: Run, read_at: datetime) -> Context:
    """Six small plots of one loaded run: what it picks, in how many episodes it picks 1, 2 and 3 fruits, the reward, the
    dormant ratio with DrM's target, the exploration noise, and the ripe stems that get between the open fingers."""
    ctx = Context(out, None, simulated=run.simulated)
    ctx.out.mkdir(parents=True, exist_ok=True)
    note, head, looks = page_note(run), banner(run, read_at), has_scenes(run)
    page = Page(ctx, 4.35 + LINE * (note.count("\n") + 1), head, "#fbe3b6")
    panels = (("Ripe fruits picked" if looks else "Ripe picks", run.full_difficulty > 0, picks_panel),
              ("At least 1 / 2 / 3 ripe picks", True, at_least_panel),
              ("Cumulative reward in training", False, reward_panel),
              ("β: dormant ratio of the actor", False, beta_panel),
              ("σ: exploration noise", False, sigma_panel),
              ("Ripe stems between open fingers", looks, stems_panel) if has_stems(run) else
              ("λ: weight on exploitation", False, lambda_panel))
    for i, (title, row, draw_panel) in enumerate(panels):
        ax = panel_axes(page, i, title, row)
        step_axis(ax, run.steps, i > 2)
        draw_panel(ctx, page, ax, run)
    log_run(ctx, run, head)
    page.legend([key_line(TRAINING), key_line(EVALUATION)])
    page.note(note)
    page.save(f"one_run_{run.name}.png", thesis=False)
    return ctx


def has_scenes(run: Run) -> bool:
    """Random scenes with a scenes.csv: only then the ripe fruits in the scenes and the look of the scenes are known."""
    return run.random and run.scenes is not None and bool((run.scenes.split == "train").any())


def has_stems(run: Run) -> bool:
    """The reward has a term for ripe stems between the open fingers (only potential_v3pro)."""
    return bool(run.train.r_ready.notna().any())


def banner(run: Run, read_at: datetime) -> str:
    """Which run, how far it is, and when its last row was written: an old last row means that the run has ended."""
    written = datetime.fromtimestamp((run.path / "train.csv").stat().st_mtime)
    same_day = written.date() == read_at.date()
    row, read = (f"{t:%H:%M}" if same_day else f"{t.day} {t:%b %H:%M}" for t in (written, read_at))
    start = "SIMULATED EXAMPLE DATA: " if run.simulated else ""
    state = "finished, step" if run.done else "step"
    rest = f": {state} {run.last_step:,} of {steps_text(run.steps)}, last row {row}, read {read}"
    room = 135 - len(start) - len(rest)                      # letters that fit; a long name keeps its date and its end
    return start + (run.name if len(run.name) <= room else f"{run.name[:15]}...{run.name[18 - room:]}") + rest


def page_note(run: Run) -> str:
    """One line each: the run, what a point is, the measures of the upper row, the last panel."""
    curves = [TRAINING._replace(run=run)]
    awake = "" if run.train.beta.isna().all() else \
        f"DrM awakened at step {run.awaken:,}." if run.awaken else f"DrM {'never awoke' if run.done else 'is not awake yet'}."
    lines = [[scenes_and_seeds(curves), success_text(curves), awake],
             [f"One point = one block of {steps_text(run.block_size)} steps: {episodes_text([run])}, or",
              evaluations_text(run)]]
    reward = f"Cumulative reward of an episode{', with its shaping' * run.with_shaping}: median of the block."
    fingers = "Between open fingers: a stem closer than 3 cm counts partly" if has_stems(run) else ""
    if has_scenes(run):
        lines += [["Ripe fruits picked (%): of all ripe fruits in the scenes",
                   f"({run.ripe_per_scene('train'):.0f} per scene on average).", reward],
                  [fingers and f"{fingers}; at least {FEW} episodes per point. "
                               "Look = background, light, table and plant colours."]]
    else:
        lines.append([reward, fingers and f"{fingers}."])
    return "\n".join(note_lines(*line) for line in lines if any(line))


def evaluations_text(run: Run) -> str:
    """What the evaluations of one block are."""
    n = per_block(run)[1]
    if not has_scenes(run):
        return f"{n * run.eval_episodes} evaluation episodes without exploration noise."
    last = run.eval.step[(run.eval.step - 1) // run.block_size == run.n_blocks - 1]
    end = f"; the last point: {' and '.join(steps_text(round(s, -4)) for s in last)} together" if len(last) > n else ""
    return (f"{'one evaluation' if n == 1 else f'{n} evaluations'} (always the same {run.eval_episodes} fully random "
            f"scenes, without exploration noise{end}).")


def log_run(ctx, run: Run, head: str) -> None:
    """The numbers that belong to the whole page."""
    s, (k, n) = run.at_least(1), run.successes()
    for name, value in (("banner", head), ("progress", progress(run)), ("training_episodes", n), ("successes", k),
                        ("evaluations", len(run.eval)), ("awakening_step", run.awaken), ("target", run.target),
                        ("noise_schedule_steps_and_values", noise_schedule(run)),
                        ("full_difficulty_from_step", run.full_difficulty or None),
                        ("ripe_fruits_per_training_scene", run.ripe_per_scene("train") if has_scenes(run) else None),
                        ("block_middle_steps", run.middle), ("block_finished", s.finished), ("episodes_per_block", s.count)):
        ctx.log(PLOT, name, value)


# ------------------------------------------------------------------------------------------------------ parts of a panel
def panel_axes(page, i: int, title: str, row: bool):
    """Panel 0 to 5 of the page. `row`: with place for names between the title and the panel, where no line crosses them."""
    space = ROW * row
    ax = page.axes((0.55, 2.86, 5.17)[i % 3], 0.80 + 1.78 * (i // 3) + space, PANEL_W, PANEL_H - space)
    ax.set_title(title, loc="left", pad=4 + 72 * space)
    return ax


def draw(ctx, page, ax, run: Run, name: str, lines) -> list[np.ndarray]:
    """One line for every (Curve, Series), the first on top. Returns the values that the axis must hold."""
    for rank, (c, s) in reversed(list(enumerate(lines))):
        if np.isfinite(s.value).any():
            draw_series(page, ax, run.middle if s.x is None else s.x, s, c.color, c.marker, rank)
        ctx.log(PLOT, name, c.key, s.value)
        if s.x is not None:
            ctx.log(PLOT, f"{name}_steps", c.key, s.x)
    values = [s.value for _, s in lines]
    if not np.isfinite(values).any():
        ax.text(0.37, 0.5, "no value yet", ha="center", va="center", fontsize=7.5, color=INK2, transform=ax.transAxes,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    return values


def key_row(ax, curves) -> None:
    """The names of a panel's lines in the row above it."""
    ax.legend(handles=[key_line(c) for c in curves], loc="lower left", bbox_to_anchor=(0.01, 1.025), ncol=len(curves),
              fontsize=7.5, labelcolor=INK, frameon=False, handlelength=1.0, handletextpad=0.35, columnspacing=0.7,
              borderpad=0, borderaxespad=0)


# ------------------------------------------------------------------------------------------------------ the panels
def picks_panel(ctx, page, ax, run: Run) -> None:
    """How much is picked in training and in evaluation: ripe picks per episode; random scenes: % of the ripe fruits."""
    if run.full_difficulty:
        full_difficulty_line(ax, run)
        x = min(run.full_difficulty, run.steps)
        ax.text(x, 1.045, "full difficulty from here on" if x < run.steps else "the scenes get harder until the end",
                transform=ax.get_xaxis_transform(), fontsize=7.5, color=INK2, ha="right" if x > 0.6 * run.steps else "left")
    if has_scenes(run):
        lines = [(TRAINING, run.picks("train")), (EVALUATION, run.picks("eval"))]
        percent_axis(ctx, ax, run, draw(ctx, page, ax, run, "ripe_fruits_picked_percent", lines))
    else:
        lines = [(TRAINING, run.block("ripe")), (EVALUATION, run.evaluation("ripe"))]
        draw(ctx, page, ax, run, "ripe_picks_per_episode", lines)
        y_axis(ax, range(5), top=4.1)
        ax.set_ylabel("ripe picks per episode" + ("" if run.random else f" (of {FIXED_RIPE})"), labelpad=3)


def percent_axis(ctx, ax, run: Run, values) -> None:
    """% of the ripe fruits, with dashed lines where every training episode has 1, 2 or 3 ripe picks. The first of them is
    always inside the axis."""
    one = 100.0 / run.ripe_per_scene("train")
    ctx.log(PLOT, "one_pick_per_episode_percent", one)
    ticks = nice_ticks(values, bins=5, floor=1.2 * one)
    y_axis(ax, ticks)
    ax.set_ylabel("ripe fruits picked (%)", labelpad=3)
    lines = [k * one for k in (1, 2, 3) if k * one < ticks[-1]]
    for y in lines:
        ax.axhline(y, color=INK2, lw=0.9, dashes=DASH, zorder=1.5)
    for k, y in enumerate(lines, start=1):
        free = (1 - y / ticks[-1]) * (PANEL_H - ROW) > 0.15                      # inches above the line, else only below it
        write_free(ax, f"{k} per episode", [(x, y, below) for below in ((0, 1) if free else (1,)) for x in (0, 0.5, 1)])


def at_least_panel(ctx, page, ax, run: Run) -> None:
    """In how many of the training episodes at least 1, 2 and 3 ripe fruits were picked."""
    draw(ctx, page, ax, run, "episodes_with_at_least_percent", [(c, run.at_least(c.key)) for c in AT_LEAST])
    y_axis(ax, range(0, 101, 25), top=103)
    ax.set_ylabel("training episodes (%)", labelpad=3)
    half_line(ax)
    key_row(ax, AT_LEAST)
    full_difficulty_line(ax, run)


def reward_panel(ctx, page, ax, run: Run) -> None:
    """The cumulative reward of a training episode; the axis is at least 100 high, so that small changes look small."""
    values = draw(ctx, page, ax, run, "cumulative_reward", [(TRAINING, run.block("reward", how="median"))])
    y_axis(ax, nice_ticks(values, low=None, bins=5, floor=100))
    full_difficulty_line(ax, run)


def beta_panel(ctx, page, ax, run: Run) -> None:
    """The dormant ratio of the actor, which steers DrM, and the target."""
    values = draw(ctx, page, ax, run, "beta", [(TRAINING, run.block("beta"))])
    y_axis(ax, nice_ticks([*values, [1.02 * run.target]], floor=0.1))
    ax.axhline(run.target, color=INK2, lw=1, dashes=DASH, zorder=1.5)
    write_free(ax, f"DrM's target {run.target:g}", [(x, run.target, below) for below in (0, 1) for x in (1, 0, 0.5)])


def sigma_panel(ctx, page, ax, run: Run) -> None:
    """The exploration noise, and DrM's fixed noise schedule: the noise is never below it."""
    draw(ctx, page, ax, run, "sigma", [(TRAINING, run.block("sigma"))])
    y_axis(ax, (0, 0.2, 0.4, 0.6, 0.8, 1), top=1.02)
    line = noise_schedule(run)
    if line is not None:
        ax.plot(*line, color=INK2, lw=1, dashes=DASH, zorder=1.5)
        write_free(ax, "dashed: fixed noise schedule", [(1, 1, 1), (0, 0, 0)])


def lambda_panel(ctx, page, ax, run: Run) -> None:
    """DrM's weight on exploitation, for a reward without the term of stems_panel."""
    draw(ctx, page, ax, run, "lambda", [(TRAINING, run.block("lambda"))])
    lambda_axis(ax, run)


def stems_panel(ctx, page, ax, run: Run) -> None:
    """How many ripe stems get between the open fingers per training episode; in random scenes one line per look."""
    lines = [(TRAINING, run.reached())]
    if has_scenes(run):
        lines = [(c, run.reached(lambda d, look=look: d.random_look == look)) for look, c in LOOKS.items()]
        for c, s in lines:
            ctx.log(PLOT, "episodes_per_block_and_look", c.key, s.count)
        lines = [(c, s._replace(value=np.where(s.count >= FEW, s.value, np.nan))) for c, s in lines]
        key_row(ax, LOOKS.values())
    y_axis(ax, nice_ticks(draw(ctx, page, ax, run, "ripe_stems_between_open_fingers", lines)))
    ax.set_ylabel("per training episode", labelpad=3)
    full_difficulty_line(ax, run)


# ------------------------------------------------------------------------------------------------------ text
def progress(run: Run) -> list[str]:
    """The state of a loaded run in a few lines for the terminal (only plain letters, so that every terminal shows them)."""
    t, last = run.train, run.train.tail(STOP_EPISODES)
    when = f"in the last {STOP_EPISODES} episodes" if len(t) > STOP_EPISODES else "so far"
    lines = [f"{run.name}: {run.scenes_text}, seed {run.seed}",
             f"{'finished: ' if run.done else ''}step {run.last_step:,} of {run.steps:,}, training episodes: {len(t):,}",
             f"ripe picks {when}: {int(last.ripe.sum())}, in {int((last.ripe >= 1).sum())} episodes{share_of_last(run)}; "
             f"unripe picks: {int(last.unripe.sum())}"]
    if len(run.eval):
        e = run.eval.iloc[-1]
        lines.append(f"evaluations: {len(run.eval)}; the last one (step {int(e.step):,}): ripe picks per episode {e.ripe:g}"
                     + share_of_last(run, "eval"))
    else:
        first = run.period["eval"] - int(run.cfg.get("eval_offset_frames", 0))
        lines.append(f"evaluations: none yet, the first one is at step {first:,}")
    beta = t.beta.dropna()
    if len(beta):
        awake = f"awake since step {run.awaken:,}" if run.awaken else "not awake yet"
        lines.append(f"dormant ratio of the actor in the last episode: {beta.iloc[-1]:.3f} "
                     f"(DrM's target {run.target:g}; {awake})")
        lines.append(f"time per network update: {run.update_ms():.0f} ms (median)")
    else:
        lines.append(f"no network update yet, the first one is at step {int(run.cfg['num_seed_frames']):,}")
    return lines + stop_rule(run) + [f"note: {n}" for n in run.notes]          # e.g. why no dormancy is measured any more


def share_of_last(run: Run, split: str = "train") -> str:
    """Random scenes: the ripe picks of the last training episodes, or of the last evaluation (split "eval"), as % of the
    ripe fruits in their scenes."""
    if not has_scenes(run):
        return ""
    d = run.scenes[run.scenes.split == split]
    d = d[d.step == run.eval.step.iloc[-1]] if split == "eval" else d.tail(STOP_EPISODES)
    return f" ({100 * d.ripe_picked.sum() / d.ripe.sum():.1f}% of the ripe fruits)" if d.ripe.sum() else ""


def stop_rule(run: Run) -> list[str]:
    """Random scenes: the check of student_rl/README.md at step 500,000: does the run learn to pick at all? It is meant for a
    single trial run; in the experiments a run that does not learn is a result."""
    if not run.kind.startswith("random") or run.done or run.steps <= STOP_STEP:
        return []
    t = run.train[run.train.step <= STOP_STEP].tail(STOP_EPISODES)
    hits = int((t.ripe >= 1).sum())
    if run.last_step < STOP_STEP:
        return [f"rule for a trial run in random scenes: at step {STOP_STEP:,} stop it if fewer than {STOP_PICKS} of the last "
                f"{STOP_EPISODES} episodes have a ripe pick (now: {hits} of {len(t)})", EXPERIMENT]
    first = f"rule for a trial run in random scenes: at step {STOP_STEP:,}, {hits} of the last {len(t)} episodes had a ripe pick"
    return [f"{first}: go on"] if hits >= STOP_PICKS else [f"{first}: fewer than {STOP_PICKS}, stop it", EXPERIMENT]
