"""scenes.csv: one row per episode of a randomised run, and a short progress report from it.
eval_episodes.csv: one row per evaluation episode of every run (eval.csv has only their means).

Every training episode of stage 2 has another scene, and the scenes get harder during the easy start
(student_rl/easy_start.py). The picks alone therefore do not show whether the agent learns: this file
says how hard each episode was. Evaluation episodes are always fully random; their rows (split "eval")
compare over the whole run.

    python fruit-gym/student_rl/scene_log.py fruit-gym/student_rl/runs/<run>      # the progress so far

The report only reads files of the run, so it can run next to the training.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

try:
    from . import easy_start
except ImportError:  # started as a script
    import easy_start

FILE = "scenes.csv"
COLUMNS = (
    "frame",               # training step at the end of the episode (split eval: step of the evaluation)
    "split", "episode",    # train: number of the training episode; eval: number within the evaluation
    "seed",                # reset seed of the scene
    "places",              # share of the full range of the places (easy start), 1 = fully random
    "random_look", "background",
    "fruit_plants", "berries", "ripe",                    # at the start of the episode
    "leaf_plants", "leaf_plants_hidden", "leaf_move_cm",  # the largest shift that uncovered the fruit
    "attempts",            # scenes drawn until one could be used
    "steps", "ripe_picked", "unripe_picked",
)
EVAL_FILE = "eval_episodes.csv"
EVAL_COLUMNS = (  # and then the sum of every reward term over the episode, named as in train.csv
    "frame", "episode", "seed",                           # step of the evaluation, number within it, reset seed
    "success", "ripe_picked", "unripe_picked",
    "episode_reward", "raw_episode_reward",               # without and with the shaping (student_rl/returns.py)
    "episode_length",
)


def scene_facts(env, seed: int) -> dict:
    """What the scene that `env` has just reset to looks like."""
    u = env.unwrapped
    # scenes without the easy start's options (multi_strawb.yaml) are always fully random
    stats = {"places": 1.0, "random_look": True, **getattr(u, "_last_reset_stats", {})}
    ripe, green = list(getattr(u, "red_blocks", [])), list(getattr(u, "green_blocks", []))
    plants = {int(u.model.body_rootid[u.fruit_instances[i].fruit_body]) for i in (*ripe, *green)}
    return {"seed": seed, "places": stats["places"], "random_look": int(stats["random_look"]),
            "background": stats.get("background", ""), "fruit_plants": len(plants), "berries": len(ripe) + len(green),
            "ripe": len(ripe), **{k: stats.get(k, "") for k in ("leaf_plants", "leaf_plants_hidden", "leaf_move_cm",
                                                               "attempts")}}


class SceneLog:
    """Appends rows to scenes.csv, or to another such file of the run. The file stays open, so that Excel can
    open it only read-only. If it cannot be opened at all, the training goes on: the rows wait and are
    written with the next ones."""

    def __init__(self, run_dir: Path, name: str = FILE, columns=COLUMNS):
        self.path, self.columns = Path(run_dir) / name, tuple(columns)
        self._file = None
        self._waiting: list[dict] = []
        self._warned = False
        if self.path.is_file():  # a resumed run: held open from the start, or Excel could lock it until the next row
            self.write([])

    def write(self, rows: list[dict]) -> None:
        self._waiting += rows
        try:
            if self._file is None:
                self._file = self.path.open("a", newline="")
            writer = csv.DictWriter(self._file, fieldnames=self.columns, restval="", extrasaction="ignore")
            if self._file.tell() == 0:
                writer.writeheader()
            writer.writerows(self._waiting)
            self._file.flush()
            self._waiting, self._warned = [], False
        except OSError as exc:
            if not self._warned:
                print(f"warning: {self.path.name} cannot be written now ({exc}); its rows are kept for later")
                self._warned = True

    def close(self) -> None:
        """Write the rows that still wait. Never raises."""
        if self._waiting:
            self.write([])
        if self._waiting:
            print(f"warning: {len(self._waiting)} rows of {self.path.name} could not be written")
        try:
            if self._file is not None:
                self._file.close()
        except OSError:
            pass


# ------------------------------------------------------------------------------------- report
def _share(rows: list[dict]) -> str:
    """'12 of 40 (30%)': episodes with at least one ripe pick."""
    if not rows:
        return "-"
    n = sum(float(r["ripe_picked"]) >= 1 for r in rows)
    return f"{n} of {len(rows)} ({100 * n / len(rows):.0f}%)"


def _picked(rows: list[dict]) -> str:
    """Ripe fruit picked out of all ripe fruit of these scenes."""
    ripe = sum(float(r["ripe"]) for r in rows)
    return f"{100 * sum(float(r['ripe_picked']) for r in rows) / ripe:.0f}%" if ripe else "-"


def random_begin(run_dir: Path) -> int | None:
    """The step at which the random scenes of this run began: the start of the first training episode in scenes.csv;
    None if there is none."""
    try:
        with (Path(run_dir) / FILE).open(newline="") as f:
            first = next((r for r in csv.DictReader(f) if r["split"] == "train"), None)
        return None if first is None else int(float(first["frame"]) - float(first["steps"]))
    except (OSError, KeyError, TypeError, ValueError):
        return None


def _easy_start_text(run_dir: Path) -> str:
    """Until when the scenes get harder, from the settings of the run's last start (a run that began on the fixed
    scene has its random scenes only there); '' if they are not known or there is no easy start."""
    files = sorted(run_dir.glob("config_resume_*.json")) or [run_dir / "config.json"]
    try:
        ends = easy_start.complete_from(json.loads(files[-1].read_text(encoding="utf-8")), random_begin(run_dir))
    except (OSError, ValueError, KeyError):
        return ""
    return "" if ends is None else (f" (the scenes get harder until about step {max(ends):,}; the places of the plants "
                                    f"have their full range from about step {ends[0]:,})")


def report(run_dir: Path, per: int = 50_000) -> str:
    with (Path(run_dir) / FILE).open(newline="") as f:
        rows = list(csv.DictReader(f))
    train = [r for r in rows if r["split"] == "train"]
    lines = [f"Training episodes with at least one ripe pick{_easy_start_text(Path(run_dir))}:",
             f"{'steps':>19} {'places':>7} {'random look':>12} {'normal look':>16} {'random look':>16} {'ripe picked':>12}"]
    blocks = sorted({(int(float(r["frame"])) - 1) // per for r in train})
    for b in blocks:
        part = [r for r in train if (int(float(r["frame"])) - 1) // per == b]
        looks = [r for r in part if r["random_look"] == "1"]
        places = sum(float(r["places"]) for r in part) / len(part)
        lines.append(f"{b * per:>9,}-{(b + 1) * per:>9,} {100 * places:>6.0f}% "
                     f"{100 * len(looks) / len(part):>11.0f}% {_share([r for r in part if r['random_look'] != '1']):>16} "
                     f"{_share(looks):>16} {_picked(part):>12}")
    last = train[-100:]
    lines += ["", f"Last {len(last)} training episodes with a ripe pick: {_share(last)}, ripe fruit picked: {_picked(last)}",
              f"  normal look: {_share([r for r in last if r['random_look'] != '1'])}, "
              f"random look: {_share([r for r in last if r['random_look'] == '1'])}",
              "", "Evaluations (always the same fully random scenes; 0 picks are normal in the first ones):"]
    evals = [r for r in rows if r["split"] == "eval"]
    for frame in sorted({int(float(r["frame"])) for r in evals}):
        part = [r for r in evals if int(float(r["frame"])) == frame]
        lines.append(f"  step {frame:>9,}: episodes with a ripe pick {_share(part)}, ripe fruit picked {_picked(part)}")
    if not evals:
        lines.append("  none yet")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Progress of a randomised training run, from its scenes.csv.")
    parser.add_argument("run", type=Path, help="run directory")
    parser.add_argument("--per", type=int, default=50_000, help="steps per line")
    args = parser.parse_args(argv)
    if not (args.run / FILE).is_file():
        parser.error(f"no {FILE} in {args.run} (only randomised runs since 2026-12-23 have one)")
    print(report(args.run, args.per))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
