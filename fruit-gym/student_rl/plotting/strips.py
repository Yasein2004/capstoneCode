"""Plot 17, pictures of the behaviour: what the robot does in three evaluations of one training.

The counterpart of the right half of Figure 2 of the DrM paper, but with another message. In the paper the rows go from a
high to a low dormant ratio. Our agents awaken before the first video, so the dormant ratio is about the same in all rows:
the rows show how the behaviour changes while it stays the same.
One row = one evaluation, with pictures at the same times of the episode in every row. Only one episode of an evaluation is
filmed (videos/eval_step*.mp4), so the ripe picks of a row are those of this episode, not the mean of the evaluation.

WHICH EVALUATIONS: three, by a fixed rule and never by eye. They are taken in this order until there are three different
ones, and drawn in the order of the training:
  1. the first evaluation   2. the first one with a ripe pick   3. the last one
  4. the one in the middle (needed as long as there is no pick, or if the first pick is in the first or the last one)
"""
from __future__ import annotations

import re
import textwrap
from pathlib import Path

import numpy as np

from .runs import FIXED_RIPE, NotDrawable, Run, Seeds, read_csv
from .style import GRID, INK, INK2, WIDTH, Page, key_line

# The pictures of a row, in steps of the episode: start, 5, 10 and 25 s. In the evaluations of the run 20261219_193228
# (fixed scene) the first ripe pick typically came after 4.5 s, the second after 8 s and the third after 10 to 25 s, so every
# picture can show one ripe pick more. Only four, because they must be large: a berry is 8 pixels wide in the videos.
TIMES = (0, 100, 200, 500)
STEPS_PER_SECOND = 20                        # of the arm; a video has one picture per step
FILMED = 0                                   # the trainer films the first episode of an evaluation
GRIPPER_SEED = 100_000                       # the random scene of this evaluation seed starts with two plants at the gripper
# The shown part of a picture of 480 x 360: left, right, top, bottom. The camera never moves, so one part fits all scenes: it
# has the gripper from its start to the plants, without the line of text at the top of the videos.
CROP = (50, 350, 50, 290)
MARGIN, LEFT, GAP = 0.10, 1.32, 0.035        # inches: edge of the page, first picture of a row, white gap between pictures
NEARLY_THE_SAME = 0.05                       # largest difference of the dormant ratio between the rows


# ------------------------------------------------------------------------------------------------------ data
def videos(run: Run) -> dict[int, Path]:
    """Training step -> video of the evaluation at that step."""
    found = {p: re.fullmatch(r"eval_step(\d+)", p.stem) for p in (run.path / "videos").glob("*.mp4")}
    return {int(m[1]): p for p, m in found.items() if m}


def filmed_picks(run: Run) -> dict[int, tuple[int, int]]:
    """Training step of an evaluation -> ripe picks and ripe fruits of its filmed episode."""
    if run.scenes is not None:                                     # random scenes: scenes.csv has every single episode
        d = run.scenes[(run.scenes.split == "eval") & (run.scenes.episode == FILMED)]
        return {int(s): (int(p), int(r)) for s, p, r in zip(d.step, d.ripe_picked, d.ripe)}
    if run.random or run.eval_episodes > 1:                        # eval.csv has only the mean of the episodes
        raise NotDrawable("no scenes.csv, which has the picks of the filmed episode")
    return {int(s): (int(p), FIXED_RIPE) for s, p in zip(run.eval.step, run.eval.ripe)}


def choose(picks: dict[int, int]) -> list[tuple[int, str]]:
    """Three evaluations (training step, why this one) by the rule at the top of this file. `picks`: training step -> ripe
    picks of the filmed episode."""
    steps = sorted(picks)
    wanted = [(steps[0], "first evaluation")]
    wanted += [(s, "first evaluation\nwith a ripe pick") for s in steps if picks[s] > 0][:1]
    wanted += [(steps[-1], "last evaluation"), (steps[len(steps) // 2], "evaluation\nin the middle")]
    chosen: dict[int, str] = {}
    for step, why in wanted:
        if len(chosen) < 3:
            chosen.setdefault(step, why)
    return sorted(chosen.items())


def pick_steps(run: Run, step: int, picks: int) -> list[int] | None:
    """The steps of the filmed episode at which it picked its ripe fruits. None: not known (a run from before picks.csv)."""
    path = run.path / "picks.csv"
    if not path.is_file():
        return None
    p = read_csv(path, ("split", "step", "episode", "t", "kind"))
    t = p.t[(p.split == "eval") & (p.step == step) & (p.episode == FILMED) & (p.kind == "ripe")]
    return sorted(int(v) for v in t) if len(t) == picks else None


def pictures(path: Path) -> tuple[dict[int, np.ndarray], int]:
    """The pictures of a video at TIMES, cropped, and the last step that was read. Picture i of a video is the state after
    step i of the episode, picture 0 its start. An episode that ended early has no pictures of the later times."""
    try:
        import cv2                                                 # only here: all other plots work without OpenCV
    except ImportError:
        raise NotDrawable("OpenCV is not installed (pip install opencv-python)") from None
    video, found, i = cv2.VideoCapture(str(path)), {}, 0
    while i <= max(TIMES) and video.grab():
        if i in TIMES:
            frame = video.retrieve()[1]
            height, width = frame.shape[:2]
            left, right = (round(v * width / 480) for v in CROP[:2])
            top, bottom = (round(v * height / 360) for v in CROP[2:])
            found[i] = frame[top:bottom, left:right, ::-1]         # OpenCV has the colours in the order blue, green, red
        i += 1
    video.release()
    if not found:
        raise NotDrawable(f"{path.name} cannot be read (without this file another evaluation is taken)")
    return found, i - 1


# ------------------------------------------------------------------------------------------------------ drawing
def note(run: Run, betas: list[float]) -> str:
    """What a row is, what the numbers are, and what the figure shows. `betas`: the dormant ratios of the rows."""
    which = ""
    if run.eval_episodes > 1:
        which = f": its filmed episode (number {FILMED + 1} of {run.eval_episodes}), always the same scene"
    lines = [f"{run.scenes_text}, seed {run.seed}.",
             f"One row = one evaluation during the training, without exploration noise{which}.",
             f"Ripe picks at the left: in the whole episode (at most {run.period['train'] / STEPS_PER_SECOND:g}\u00a0s).",
             "Dormant ratio β of the actor: mean of the last training episode before the evaluation (DrM's target: "
             f"{run.target:g})."]
    if run.random and run.cfg.get("eval_seed") == GRIPPER_SEED:
        lines.append("The filmed scene starts with two plants at the gripper: red berries at the fingers are not picks.")
    if len(betas) > 1:
        lines.append("The rows show how the behaviour changes while the dormant ratio stays nearly the same."
                     if np.ptp(betas) <= NEARLY_THE_SAME else
                     "The rows are chosen by the ripe picks, not by the dormant ratio.")
    return textwrap.fill(" ".join(lines), 150)


def strips(ctx, run: Run, name: str, curve=None) -> None:
    """The figure of one run. With `curve`, its colour, marker and label stand on top as in the other plots."""
    if isinstance(run, Seeds):
        raise NotDrawable("the pictures belong to single runs: see the folders of the seeds")
    files = videos(run)
    if not files:
        raise NotDrawable("no evaluation videos")
    picks = {step: v for step, v in filmed_picks(run).items() if step in files}
    if not picks:
        raise NotDrawable("no video of a finished evaluation")
    beta = run.train[run.train.beta.notna()].set_index("step").beta
    rows = []
    for step, why in choose({s: n for s, (n, _) in picks.items()}):
        before = beta[beta.index <= step]
        rows.append({"step": step, "why": why, "video": files[step].name, "ripe_picks": picks[step][0],
                     "ripe_fruits": picks[step][1], "dormant_ratio": float(before.iloc[-1]) if len(before) else np.nan,
                     "steps_of_the_picks": pick_steps(run, step, picks[step][0])})
    films = [pictures(files[r["step"]]) for r in rows]
    known = all(r["steps_of_the_picks"] is not None for r in rows)  # else no picks under the pictures of any row

    text = note(run, [r["dormant_ratio"] for r in rows])
    w = (WIDTH - MARGIN - LEFT + GAP) / len(TIMES) - GAP
    h = w * (CROP[3] - CROP[2]) / (CROP[1] - CROP[0])
    y, pitch = 0.74 if curve else 0.46, h + (0.25 if known else 0.11)
    page = Page(ctx, y + len(rows) * pitch + 0.10 + 0.13 * (text.count("\n") + 1))
    if curve:
        page.fig.legend(handles=[key_line(curve)], bbox_to_anchor=(MARGIN / WIDTH, 1 - (0.37 - page.shift) / page.height),
                        loc="center left", frameon=False, borderpad=0, borderaxespad=0, fontsize=8, labelcolor=INK,
                        handlelength=1.6, handletextpad=0.5)
    middle = [LEFT + i * (w + GAP) + w / 2 for i in range(len(TIMES))]
    for x, t in zip(middle, TIMES):
        page.text(x, y - 0.10, f"after {t / STEPS_PER_SECOND:g} s" if t else "start", ha="center", fontsize=8, color=INK)
    for r, (found, last) in zip(rows, films):
        at = y + 0.08                                              # the lines at the left of the row
        page.text(MARGIN, at, f"Step {r['step']:,}", fontsize=8.5, fontweight="semibold", color=INK)
        for line in r["why"].split("\n"):
            at += 0.15
            page.text(MARGIN, at, line)
        ratio = f"dormant ratio β {r['dormant_ratio']:.2f}" if np.isfinite(r["dormant_ratio"]) else "no dormant ratio"
        for line in (ratio, f"ripe picks {r['ripe_picks']} of {r['ripe_fruits']}"):
            at += 0.18
            page.text(MARGIN, at, line, fontsize=8, color=INK)
        for x, t in zip(middle, TIMES):
            ax = page.axes(x - w / 2, y, w, h)
            ax.set(xticks=[], yticks=[], facecolor=GRID)
            ax.spines[:].set_visible(False)
            if t in found:
                ax.imshow(found[t])
            else:
                ax.text(0.5, 0.5, f"episode over\nafter {last / STEPS_PER_SECOND:g} s", ha="center", va="center",
                        fontsize=7.5, color=INK2, transform=ax.transAxes)
            if known:
                n = sum(s <= t for s in r["steps_of_the_picks"])
                look = dict(color=INK, fontweight="semibold") if n else {}
                page.text(x, y + h + 0.09, f"{n or 'no'} ripe pick{'s' * (n > 1)}", ha="center", **look)
        y += pitch
    page.note(text, x=MARGIN)
    ctx.log("plot17", name, {"run": run.name, "steps_of_the_pictures": TIMES, "rows": [
        {**r, "why": r["why"].replace("\n", " ")} for r in rows]})
    page.save(name)


def plot17(ctx) -> None:
    """Pictures of the behaviour (experiment 1, one figure per run that has evaluation videos)."""
    curves, gone = ctx.exp1("Plot 17"), []
    for c in curves:
        try:
            strips(ctx, c.run, f"plot17_strips_{c.key}.png", c)
        except NotDrawable as reason:
            gone.append(f"{c.label}: {reason}")
    if len(gone) == len(curves):
        raise NotDrawable("; ".join(gone) or "no run")
    if gone:
        ctx.remarks.append(f"Plot 17: drawn without {'; '.join(gone)}")
