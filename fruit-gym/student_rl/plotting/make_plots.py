r"""make_plots.py - the figures and tables of the DrM experiments, from the run folders.

    python fruit-gym/student_rl/plotting/make_plots.py                       everything that the runs in student_rl/runs allow
    python fruit-gym/student_rl/plotting/make_plots.py --run <run>           one page for one run, also while it trains
    python fruit-gym/student_rl/plotting/make_plots.py --final-test <run> <run> ...   the final tests of any runs side by side
    python fruit-gym/student_rl/plotting/make_plots.py --example             the same figures from simulated runs, to see them
    python fruit-gym/student_rl/plotting/make_plots.py --full-random-percent 80 --frames 5000000     how random the scenes of
                                                                             such a run will be (Plot 21); it needs no run

Figures, tables and numbers.json (every drawn number) go to student_rl/plots/. README.md in this folder explains every figure
and what may be concluded from it. The run folders are only read. It needs no GPU, so it can run next to a training.

HOW IT WORKS
  1. roles.py finds the runs and gives each one its part from its config.json: experiment 1 (one shared encoder, or one
     encoder per camera), experiment 2 (another dormancy threshold or target), repeated run. Runs with different scenes are
     never mixed: the figures use the scenes of the newest run with a dormancy log, or those of --scenes.
  2. It checks that the runs can be compared (training settings, reward, package versions). If not, it stops and says why.
  3. runs.py reads the log files and puts them into blocks of 100,000 steps, between two of DrM's perturbations.
  4. The figures are drawn. One that cannot be drawn yet is left out and listed with the reason at the end.
Folders: plots/<kind of scenes>/seed17/ (one per seed), .../mean_of_seeds/ (two or more seeds), plots/background/ (Plots 15 and
16), plots/one_run/, plots/final_test/, plots/easy_start/, plots/example/. A new call replaces the figures of the last one for the same kind of
scenes; files of your own stay.
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import json
import math
import re
import sys
import tempfile
import traceback
from datetime import datetime
from pathlib import Path

if __package__ in (None, ""):                                      # started as a file, from any folder
    sys.path[0] = str(Path(__file__).resolve().parents[2])
    __package__ = "student_rl.plotting"

import matplotlib.pyplot as plt
import numpy as np

from .context import Context
from .dormancy import plot03, plot04, plot06, plot08, plot10, plot11
from .easy_start_plan import draw_plan, plot21, planned
from .learning import plot01, plot02, plot09, plot18, plot20
from .one_run import one_run_page, progress
from .roles import Found, find_run, run_folders
from .runs import REF_TAU, NotDrawable, Run, Seeds, full_test, in_command, quoted, singles, stop
from .signals import plot07, plot14, plot15, plot16, plot19
from .strips import plot17
from .style import SIM_TEXT
from .tables import decide, no_score, second_target, table1, table2
from .trials import compare_final_tests, plot05, plot12, plot13

STUDENT_RL = Path(__file__).resolve().parents[1]
EXPERIMENT_1 = {"Plot 1": plot01, "Plot 2": plot02, "Plot 3": plot03, "Plot 4": plot04, "Plot 5": plot05, "Plot 13": plot13,
                "Plot 14": plot14, "Plot 17": plot17, "Plot 18": plot18, "Plot 20": plot20, "Plot 21": plot21}
EXPERIMENT_2 = {"Plot 6": plot06, "Plot 7": plot07, "Plot 8": plot08, "Plot 9": plot09, "Plot 10": plot10, "Plot 11": plot11,
                "Plot 12": plot12, "Plot 19": plot19, "Table 2": table2}
MEAN = ("Plot 1", "Plot 2", "Plot 3", "Plot 4", "Plot 5", "Plot 13", "Plot 20")      # these also exist as mean of the seeds


# ------------------------------------------------------------------------------------------------------ files
def plain(v):
    """Numbers for json: rounded, not-a-number becomes null."""
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [plain(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if v is None or isinstance(v, (str, Path)):
        return v if v is None else str(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return round(float(v), 5) if math.isfinite(v) else None


def write_json(path: Path, numbers: dict) -> None:
    path.write_text(json.dumps(plain(numbers), indent=1, ensure_ascii=False), encoding="utf-8")


def clear(folder: Path) -> None:
    """Delete the files that the last call wrote here (listed in numbers.json), so that no old figure stays."""
    path = folder / "numbers.json"
    if not path.is_file():
        return
    try:
        names = json.loads(path.read_text(encoding="utf-8")).get("files", [])
    except ValueError:                                             # cut off in the middle of a line: nothing is known
        names = []
    for name in names:
        old = (folder / name).resolve()
        if old.is_relative_to(folder.resolve()):
            try:
                old.unlink(missing_ok=True)
            except PermissionError:
                stop(f"{old} is open in another program. Close it and start again.")


def together(lines: list[str]) -> list[str]:
    """"Plot 1: no run" and "Plot 2: no run" become "Plots 1, 2: no run"."""
    plots: dict[str, list[str]] = {}
    for line in lines:
        match = re.fullmatch(r"Plot (\d+): (.*)", line, re.DOTALL)
        plots.setdefault(match[2] if match else line, []).extend([match[1]] if match else [])
    return [f"Plot{'s' * (len(n) > 1)} {', '.join(n)}: {text}" if n else text for text, n in plots.items()]


def summary(run) -> dict:
    if isinstance(run, Seeds):
        return {f"seed_{r.seed}": summary(r) for r in run.runs}
    return dict(folder=run.name, simulated=run.simulated, scenes=run.scenes_text, separate_encoders=run.separate,
                training_threshold=run.threshold, target=run.target, seed=run.seed, steps=run.steps, last_step=run.last_step,
                finished_blocks=run.finished_blocks(), training_episodes=len(run.train), evaluations=len(run.eval),
                resumed=run.resume_file or None,
                dormancy=run.no_dormancy or True, test=run.test["folder"] if run.test else run.no_test,
                final_test=run.final["folder"] if run.final else run.no_final, notes=run.notes)


class Folder:
    """One set of figures: draws them, keeps what was left out and why, and writes numbers.json and captions.txt."""

    def __init__(self, ctx: Context):
        self.ctx, self.left_out, self.failed = ctx, [], []
        ctx.out.mkdir(parents=True, exist_ok=True)
        clear(ctx.out)

    def draw(self, plots: dict) -> None:
        for name, make in plots.items():
            try:
                make(self.ctx)
            except NotDrawable as reason:
                self.left_out.append(f"{name}: {reason}")
            except Exception:                                      # one broken figure must not hide the others
                self.failed.append(f"{name}:\n{traceback.format_exc()}")
            finally:                                               # also after Ctrl+C: the next call knows what to replace
                plt.close("all")
                write_json(self.ctx.out / "numbers.json", {"files": [*self.ctx.written, "numbers.json"]})

    def write(self, **facts) -> None:
        ctx = self.ctx
        if ctx.captions and not ctx.simulated:                     # the notes, as material for the captions in the thesis
            text = "\n\n".join(f"{name}\n{note}" for name, note in ctx.captions)
            (ctx.out / "captions.txt").write_text(text + "\n", encoding="utf-8")
            ctx.written.append("captions.txt")
        ctx.remarks[:] = together(ctx.remarks)
        numbers = {"note": SIM_TEXT if ctx.simulated else "real data", "made": datetime.now().isoformat(timespec="seconds"),
                   "conventions": "One value per block of 100K steps, block j = steps (j*100K, (j+1)*100K], in the order of "
                                  "block_middle_steps; null = no value. Names with 'percent' are in percent; picks and "
                                  "stems are numbers of fruits. Values after the first `finished_blocks` (under runs) belong "
                                  "to a block that is not finished and can still change.",
                   "files": [*ctx.written, "numbers.json"], "not_drawn": self.left_out, "remarks": ctx.remarks, **facts,
                   **ctx.numbers}
        write_json(ctx.out / "numbers.json", numbers)

    def report(self) -> None:
        figures = [n for n in self.ctx.written if n.endswith(".png")]
        other = [n for n in self.ctx.written if "/" not in n and n not in figures]
        print(f"\n{self.ctx.out}\n  " + ", ".join([f"{len(figures)} figures", *other, "numbers.json"]))
        for title, lines in (("not drawn:", self.left_out), ("remarks:", self.ctx.remarks), ("FAILED:", self.failed)):
            if lines:
                print(f"  {title}\n    " + "\n    ".join(lines))


# ------------------------------------------------------------------------------------------------------ what is drawn
def experiments(found: Found, args, out: Path) -> list[Folder]:
    """Experiments 1 and 2: one folder per seed, and the mean of the seeds."""
    folders = []
    decision = decide(found)
    for old in (out / found.kind).glob("*/numbers.json"):          # also the seeds that this call does not draw
        clear(old.parent)
        for folder in (old.parent / "thesis", old.parent):         # with a file of the user in it, the folder stays
            if folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()
    for roles in found.views():
        roles.choose_baseline(args.baseline, decision["encoder"])
        ctx = Context(out / found.kind / roles.folder, roles, min_units=args.min_units)
        folder = Folder(ctx)
        plots = {k: v for k, v in EXPERIMENT_1.items() if k in MEAN} if roles.mean else dict(EXPERIMENT_1)
        folder.draw({**plots, "Table 1": lambda c: table1(c, decision)})
        advice = ""
        if roles.variants:
            folder.draw(EXPERIMENT_2)
        elif not roles.mean:
            folder.draw({"Plot 6": plot06} if found.variants else {"Plot 6": plot06, "Plot 19": plot19})
            have = ", ".join(map(str, sorted({v.seed for v in found.variants})))
            folder.left_out.append("the other figures of experiment 2: "
                                   + (f"its runs have only seed {have}" if have else roles.missing["variants"]))
        if roles.mean:
            ctx.remarks += [f"{'separate encoders' if r.separate else 'shared encoder'}: the mean ends early, because seed "
                            f"{r.seed} is only at step {r.last_step:,}" for g in roles.all() for r in singles(g) if not r.done]
        if not roles.mean and len(roles.variants) == bool(found.variants):               # a second variant can still be planned
            advice = second_target(ctx)
        ctx.remarks += found.remarks + [f"{one.name}: {n}" for r in roles.all() for one in singles(r) for n in one.notes]
        runs = {k: summary(r) for k, r in (("shared", roles.shared), ("separate", roles.separate), ("repeat", roles.repeat),
                                           *((f"variant_{i + 1}", v) for i, v in enumerate(roles.variants))) if r}
        folder.write(runs=runs, decision=decision, advice=advice, baseline_of_experiment_2=roles.mode,
                     block_middle_steps=roles.all()[0].middle, measuring_threshold=REF_TAU)
        folder.report()
        if advice:
            print(f"  {advice}")
        folders.append(folder)
    print(f"\nWhich encoder goes on? {decision['text']}")
    return folders


def background(found: Found, out: Path) -> Folder:
    """Plots 15 and 16: they use runs that are not part of the experiments."""
    ctx = Context(out / "background")
    folder = Folder(ctx)
    used: list[Run] = []

    def load(runs) -> list[Run]:
        for run in runs:
            if run not in used:
                used.append(run if hasattr(run, "train") else run.load())
        return list(runs)

    folder.draw({"Plot 15": lambda c: plot15(c, *load(found.scenes_pair())),
                 "Plot 16": lambda c: plot16(c, load(found.earlier()))})
    folder.write(runs=[summary(r) for r in used])
    folder.report()
    return folder


def final_command(run: Run) -> str:
    """The command that a finished run still needs for the full final test of its last checkpoint; "" if it has one. A
    finished test with only some of the 24 combinations (--ripe 1) does not count."""
    command = "python fruit-gym/student_rl/final_test.py"
    tests = [t for t in run.final_tests if full_test(t["settings"]) and t["settings"]["checkpoint_step"] >= run.end]
    if any(t["played"] >= t["planned"] for t in tests):
        return ""
    if not tests:
        return f"{command} --run {in_command(run.path)} --no-show"
    furthest = max(tests, key=lambda t: (t["played"], t["folder"]))
    return f"{command} --resume {in_command(run.path / 'evaluations' / furthest['folder'])} --no-show"


def tests_to_do(found: Found) -> dict[str, list[str]]:
    """The commands of the tests that finished runs still need, from the folder f_2."""
    finished = [r for r in found.all() if r.done and not r.simulated]
    return {"Test in training scenes (needed for the decision of Table 1)": [r.test_command for r in finished if no_score(r)],
            "Final test (8 to 13 hours each; a stopped one goes on with --resume)":
                [command for r in finished if (command := final_command(r))]}


def one_line(todo: dict[str, list[str]], typed: str = "") -> str:
    """All missing tests one after the other, and then this program again with the options that were typed; "" without any."""
    commands = [command for group in todo.values() for command in group]
    return "; ".join([*commands, f"python fruit-gym/student_rl/plotting/make_plots.py {typed}".rstrip()]) if commands else ""


def everything(args, out: Path) -> list[Folder]:
    """All figures and tables that the runs allow, the mean of the seeds first."""
    found, folders = Found(args), []
    for run in found.all():
        run.load()
    for line in found.unused:
        print(f"not used: {line}")
    if found.all():
        folders = experiments(found, args, out)[::-1]
    else:
        print("no run with a dormancy log and one full block of 100,000 steps yet: the figures of the two experiments cannot "
              "be drawn. A younger run has one page: --run RUN")
    if not all(r.simulated for r in found.runs):
        folders.append(background(found, out))
    todo = tests_to_do(found)
    for name, commands in todo.items():
        if commands:
            print(f"\nStill to do, from the folder f_2. {name}:\n  " + "\n  ".join(commands))
    if line := one_line(todo, args.typed):
        print("\nOr copy this one line into PowerShell: it runs them one after the other and then draws the plots again. Not "
              f"while a training or a test runs: they need the graphics card.\n  {line}")
    return folders


def example(args, out: Path) -> list[Folder]:
    """The same from simulated runs: three seeds, a repeated run, experiment 2 and both tests. Only the figures are kept."""
    from .example_data import write_examples

    with tempfile.TemporaryDirectory() as folder:
        write_examples(folder, "fixed" if args.scenes.startswith("fixed") else "random", (17, 18, 19), repeated=True)
        args.runs, args.scenes = Path(folder), "auto"
        return everything(args, out / "example")


def one_run(args, out: Path) -> list[Folder]:
    """One page for one run, and a few lines of text."""
    read_at = datetime.now()
    run = Run(find_run(args.run, run_folders(args.runs, young=True))).load()
    ctx = one_run_page(out / "one_run", run, read_at)
    page = ctx.out / ctx.written[0]
    write_json(page.with_suffix(".json"), ctx.numbers)
    print(f"{page}\n" + "\n".join(progress(run)))
    return []


def final_tests(args, out: Path) -> list[Folder]:
    """The final tests of the named runs side by side."""
    folders = run_folders(args.runs)
    runs = [Run(find_run(name, folders)).load() for name in args.final_test]
    folder = Folder(Context(out / "final_test", simulated=any(r.simulated for r in runs)))
    folder.draw({"Plot 13": lambda c: compare_final_tests(c, runs)})
    folder.write(runs=[summary(r) for r in runs])
    folder.report()
    return [folder]


def easy_start(args, out: Path) -> list[Folder]:
    """Plot 21 for a percentage and a length that are typed as for the training, before there is such a run."""
    percent, steps = args.full_random_percent, args.frames
    folder = Folder(Context(out / "easy_start" / f"{percent:g}_percent_of_{steps}_steps"))
    words = f"Random scenes, a run of {steps:,} steps with --full-random-percent {percent:g}."
    folder.draw({"Plot 21": lambda c: draw_plan(c, planned(percent, steps), words)})
    folder.write(note="calculated from the settings, no run", conventions="One value per 20 training episodes, at the steps in "
                 "'steps'. Names with 'percent' are in percent.")
    folder.report()
    return [folder]


def parse_args(argv):
    ap = argparse.ArgumentParser(description="Figures and tables of the DrM experiments (README.md in this folder).")
    ap.add_argument("--run", metavar="RUN", help="only one page for this run, also while it trains")
    ap.add_argument("--final-test", metavar="RUN", nargs="+",
                    help="only the final tests of these runs side by side; they may have been trained in different scenes")
    ap.add_argument("--example", action="store_true",
                    help="simulated runs instead of real ones (with --scenes fixed: in the fixed scene); go to plots/example")
    ap.add_argument("--full-random-percent", type=float, metavar="PERCENT",
                    help="only Plot 21: how random the training scenes are at every step of a run with this option of the "
                         "training. It is calculated, no run is needed")
    ap.add_argument("--frames", type=int, metavar="STEPS",
                    help="with --full-random-percent: the length of the run (default 5,000,000)")
    ap.add_argument("--runs", type=Path, default=STUDENT_RL / "runs",
                    help="folder of the run folders (default student_rl/runs)")
    ap.add_argument("--out", type=Path, default=STUDENT_RL / "plots",
                    help="folder for the figures (default student_rl/plots)")
    ap.add_argument("--scenes", default="auto",
                    help="the kind of scenes, e.g. fixed or random_x02_bush_natural (default: that of the newest run with a "
                         "dormancy log)")
    ap.add_argument("--shared", metavar="RUN", nargs="+",
                    help="the runs with one shared encoder, one per seed. If you name runs with --shared, --separate or "
                         "--variants, only the named runs are used")
    ap.add_argument("--separate", metavar="RUN", nargs="+", help="the runs with one encoder per camera, one per seed")
    ap.add_argument("--repeat", metavar="RUN", nargs="+",
                    help="a second run with the settings and the seed of the shared run (none: do not look for one)")
    ap.add_argument("--variants", metavar="RUN", nargs="+", help="the one or two runs of experiment 2")
    ap.add_argument("--baseline", choices=("auto", "shared", "separate"), default="auto",
                    help="the encoder of experiment 2 (default: that of its runs, else the decision of Table 1)")
    ap.add_argument("--allow", metavar="KEY", nargs="+", help="settings that may differ between the compared runs")
    ap.add_argument("--min-units", type=float, default=5.0,
                    help="Plot 6 and Table 2: a factor needs at least this many dormant units on average at 0.025 (default 5)")
    args = ap.parse_args(argv)
    if args.full_random_percent is None and args.frames is not None:
        ap.error("--frames needs --full-random-percent; the figures of a run take their length from the run")
    args.frames = 5_000_000 if args.frames is None else args.frames
    if args.full_random_percent is not None and not (0 < args.full_random_percent <= 100 and args.frames >= 100_000):
        ap.error("--full-random-percent: more than 0 and at most 100 (with 0 every training scene is fully random, there is "
                 "nothing to draw); --frames: at least 100,000")
    args.typed = " ".join(map(quoted, sys.argv[1:] if argv is None else argv))
    return args


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):                        # a redirected output has no Greek letters on Windows
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = parse_args(argv)
    draw = easy_start if args.full_random_percent is not None else example if args.example else one_run if args.run else \
        final_tests if args.final_test else everything
    try:
        folders = draw(args, args.out.resolve())
    except NotDrawable as reason:                                  # a named run whose first episode is not finished yet
        stop(str(reason))
    first = next((f.ctx.out / n for f in folders for n in f.ctx.written if n.endswith(".png")), None)
    if first:
        print(f"\nOpen first: {first}")
    return 1 if any(f.failed for f in folders) else 0


if __name__ == "__main__":
    sys.exit(main())
