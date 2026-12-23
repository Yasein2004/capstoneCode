"""What every plot needs: the runs, the numbers that go to numbers.json, the list of written files, and shared sentences."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .roles import Roles
from .runs import FIXED_RIPE, OWN, PARTS, REF_TAU, SAME, NotDrawable, Run, Seeds, singles
from .style import SIDE, SIM_TEXT, Curve, draw_series, steps_text

TAU_NOTE = "τ in the legend is the training threshold."


class Context:
    """One set of figures: its runs (`roles`), its folder (`out`) and everything that is written there."""

    def __init__(self, out: Path, roles: Roles | None = None, *, min_units: float = 5.0, simulated: bool = False):
        self.roles, self.out, self.min_units = roles, Path(out), min_units
        self.simulated = simulated or bool(roles) and any(r.simulated for r in roles.all())
        self.banner = SIM_TEXT if self.simulated else ""
        self.numbers: dict = {}
        self.written: list[str] = []
        self.captions: list[tuple[str, str]] = []
        self.remarks: list[str] = []

    def log(self, plot: str, *path_and_value) -> None:
        *path, value = path_and_value
        d = self.numbers.setdefault(plot, {})
        for p in path[:-1]:
            d = d.setdefault(str(p), {})
        d[str(path[-1])] = value

    def title(self, key: str) -> str:
        """The name of a network part, with the name of the camera."""
        cams = (self.roles.all()[0].cfg.get("cameras") or []) + ["?", "?"]
        return next(t for k, _, t in PARTS if k == key).format(cam1=cams[0], cam2=cams[1])

    def block_panel(self, page, ax, curves, get, plot, panel, limits=(-np.inf, np.inf)) -> list[np.ndarray]:
        """Draw one line per run (the first run on top) and keep the numbers. `get(run)` returns a Series. Returns the values
        that the axis must hold."""
        values = []
        for rank in reversed(range(len(curves))):
            c = curves[rank]
            s = get(c.run)
            if s is None or not np.isfinite(s.value).any():
                continue
            x = c.run.middle if s.x is None else s.x
            draw_series(page, ax, x + SIDE.get(c.key, 0) * c.run.steps, s, c.color, c.marker, rank, limits)
            self.log(plot, panel, c.key, s.value)
            if s.x is not None:
                self.log(plot, f"{panel}_steps", c.key, np.where(np.isfinite(s.value), s.x, np.nan))
            if s.sd is not None:
                self.log(plot, f"{panel}_standard_deviation", c.key, s.sd)
                for one in singles(c.run):
                    self.log(plot, f"{panel}_seeds", c.key, one.seed, get(one).value)
            values += [s.value] if s.sd is None else [np.clip(s.value - s.sd, *limits), np.clip(s.value + s.sd, *limits)]
        return values

    def available(self, curves: list[Curve], plot: str, why) -> list[Curve]:
        """The runs that have the data of a plot. `why(run)` = "" or the reason why the data is missing; it is remarked."""
        gone = [f"{c.label}: {why(c.run)}" for c in curves if why(c.run)]
        keep = [c for c in curves if not why(c.run)]
        if not keep:
            raise NotDrawable("; ".join(gone) or "no run")
        if gone:
            self.remarks.append(f"{plot}: drawn without {'; '.join(gone)}")
        return keep

    def exp1(self, plot: str) -> list[Curve]:
        """The runs of experiment 1 that exist; a missing mode is remarked."""
        curves = self.roles.exp1()
        gone = [v for k, v in self.roles.missing.items() if k in ("shared", "separate")]
        if not curves:
            raise NotDrawable("; ".join(gone))
        if gone:
            self.remarks.append(f"{plot}: {'; '.join(gone)}")
        return curves

    def source(self, curves: list[Curve], plot: str) -> str:
        """Experiment 2 asks whether networks differ, so it measures them on the same 512 inputs; only if the runs do not have
        the same inputs, on each run's own training data (with a remark)."""
        if self.roles.found.same_inputs([c.run for c in curves]):
            return SAME
        self.remarks.append(f"{plot}: measured on each run's own training data, because the runs have no common 512 inputs")
        return OWN

    def last_blocks(self, runs, n: int, source: str) -> list[int]:
        """The last n blocks whose dormancy measurements are finished in all these runs."""
        done = np.logical_and.reduce([r.measured(source) & (r.dormancy("actor", "all", REF_TAU, source=source).count > 0)
                                      for r in runs])
        blocks = np.nonzero(done)[0][-n:]
        if not len(blocks):
            raise NotDrawable("no finished block yet")
        return [int(b) for b in blocks]


# ------------------------------------------------------------------------------------------------------ shared sentences
def scenes_and_seeds(curves) -> str:
    """The first words of every note: "Random scenes (5 backgrounds), seed 17." """
    runs = [c.run for c in curves]
    seeds = sorted({r.seed for run in runs if isinstance(run, Seeds) for r in run.runs})
    if seeds:
        text = " and ".join([", ".join(map(str, seeds[:-1])), str(seeds[-1])]) if len(seeds) > 1 else str(seeds[0])
        early = "" if all(run.done for run in runs) else " Only blocks that all seeds of an encoder mode have finished."
        return f"{runs[0].scenes_text}, mean of seeds {text}.{early}"
    return f"{runs[0].scenes_text}, seed {runs[0].seed}."


def per_block(run: Run) -> tuple[int, int, int]:
    """How many training episodes, evaluations and measurements on the same 512 inputs one block holds."""
    return tuple(run.block_size // run.period[k] for k in ("train", "eval", SAME))


def episodes_text(runs) -> str:
    """"50 training episodes"; success ends an episode early, then a block holds more of them."""
    n = per_block(runs[0])[0]
    early = any(one.successes()[0] for r in runs for one in singles(r))
    seed = " per seed" if isinstance(runs[0], Seeds) else ""
    return f"about {n} training episodes{seed} (more when episodes end early)" if early else f"{n} training episodes{seed}"


def success_text(curves) -> str:
    """"Every ripe fruit picked (success): 0 of 500 training episodes in every run.", or the counts of every run. Several
    seeds are counted together."""
    what = "Every ripe fruit picked (success)" if curves[0].run.random else f"All {FIXED_RIPE} ripe fruits picked (success)"
    counts = [(c.label, *np.sum([one.successes() for one in singles(c.run)], axis=0)) for c in curves]
    if any(k for _, k, _ in counts):
        if len(counts) == 1:
            return f"{what}: {counts[0][1]} of {counts[0][2]:,} training episodes."
        return f"{what}: " + "; ".join(f"{label} {k} of {n:,}" for label, k, n in counts) + " training episodes."
    n = sorted({n for _, _, n in counts})
    many = f"{n[0]:,}" if len(n) == 1 else f"{n[0]:,} to {n[-1]:,}"
    where = " in every run" if len(counts) > 1 else ""
    if isinstance(curves[0].run, Seeds):
        where = f"{' with each encoder' if len(counts) > 1 else ''} (all seeds together)"
    return f"{what}: 0 of {many} training episodes{where}."


def harder_text(run) -> str:
    """Random scenes with an easy start: how long the training scenes get harder. (Every run reaches the end of it at a
    slightly other step, because success ends an episode early.)"""
    if not run.full_difficulty:
        return ""
    until = "the end of the training" if run.full_difficulty >= run.steps else \
        f"about step {steps_text(round(run.full_difficulty, -4))}"
    return f"The training scenes get harder until {until}."


def side_text(curves, begin: str = "The") -> str:
    """Why equal lines do not lie on top of each other."""
    several = sum(c.key in SIDE for c in curves) > 1
    return (f"{begin} {'two variants are' if several else 'variant is'} drawn slightly to the side, so that equal values "
            "stay visible.")


def runs_only(curves: list[Curve]) -> list[Curve]:
    """Without the grey lines of equal runs."""
    return [c for c in curves if not c.key.startswith("equal")]
