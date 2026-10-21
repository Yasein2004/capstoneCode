"""
CurvePlotter: DrM-paper-style learning curves (white theme), run from Python.

    from curve_plotter import CurvePlotter

    plotter = CurvePlotter(
        runs={"DrM": "exp/drm/hammer/*",          # folder(s) or csv file(s), globs OK
              "DrQ-v2": "exp/drqv2/hammer/*"},
        title="Hammer",
        out_dir="plots",
    )
    plotter.run()                        # dormant ratio + cumulative reward
    plotter.run(show=True)               # also pop the figures up
    plotter.run(combined=True)           # both metrics side by side in one figure
    plotter.run(["success_rate"])        # later, once you define it
"""
from pathlib import Path
import glob

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, PercentFormatter


class CurvePlotter:
    # DrM-paper colours: red, blue, green, orange, purple
    COLORS = ["#d62728", "#4c78e0", "#2ca02c", "#ff9f1c", "#9467bd"]

    THEME = {
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "axes.facecolor": "white", "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": "black", "text.color": "black",
        "xtick.color": "black", "ytick.color": "black",
        "font.size": 18, "axes.titlesize": 26, "axes.labelsize": 22,
    }

    # key -> where to read it and how to label it.
    # "enabled": False means it is available but skipped by a default run().
    METRICS = {
        "dormant_ratio": dict(file="train.csv", column="actor_dormant_ratio",
                              ylabel="Dormant Ratio", percent=False,
                              cumsum=False, enabled=True),
        "cumulative_reward": dict(file="train.csv", column="episode_reward",
                                  ylabel="episode_reward", percent=False,
                                  cumsum=False,  # True = running sum over training
                                  enabled=True),
        "success_rate": dict(file="eval.csv", column="success_rate",
                             ylabel="Success Rate", percent=True,
                             cumsum=False, enabled=False),
        "ripe_fruits_picked": dict(file="eval.csv", column="ripe_fruits_picked",
                                   ylabel="Ripe fruits picked (eval)", percent=False,
                                   cumsum=False, enabled=False),
    }

    def __init__(self, runs, title="", out_dir=".", xcol="frame", x_scale=1.0,
                 xmax=None, xlabel="Number of Frames", smooth=3, points=200,
                 band="std", lw=4.0, size=(7.5, 5.8), dpi=200, colors=None):
        self.runs = dict(runs)
        self.title = title
        self.out_dir = Path(out_dir)
        self.xcol, self.x_scale, self.xmax = xcol, x_scale, xmax
        self.xlabel = xlabel
        self.smooth, self.points, self.band = smooth, points, band  # band: std|minmax|ci
        self.lw, self.size, self.dpi = lw, size, dpi
        self.colors = colors or self.COLORS

    # ------------------------------------------------------------ public
    def run(self, metrics=None, show=False, combined=False):
        """Plot the given metric keys (default: every enabled one).
        Returns the list of saved file paths."""
        keys = metrics or [k for k, m in self.METRICS.items() if m["enabled"]]
        for k in keys:
            if k not in self.METRICS:
                raise KeyError(f"Unknown metric '{k}'. Options: {list(self.METRICS)}")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        slug = self.title.lower().replace(" ", "_")
        saved = []

        with plt.rc_context(self.THEME):
            if combined:
                w, h = self.size
                fig, axes = plt.subplots(1, len(keys), figsize=(w * len(keys) * 0.9, h),
                                         squeeze=False)
                for ax, k in zip(axes[0], keys):
                    self._draw(ax, k)
                self._finish(fig, show_legend=True)
                path = self.out_dir / f"{slug or 'curves'}_combined.png"
                fig.savefig(path, dpi=self.dpi)
                saved.append(path)
                self._close(fig, show)
            else:
                for k in keys:
                    fig, ax = plt.subplots(figsize=self.size)
                    self._draw(ax, k)
                    self._finish(fig, show_legend=True)
                    path = self.out_dir / f"{slug + '_' if slug else ''}{k}.png"
                    fig.savefig(path, dpi=self.dpi)
                    saved.append(path)
                    self._close(fig, show)
        for p in saved:
            print(f"saved -> {p}")
        return saved

    # ----------------------------------------------------------- loading
    @staticmethod
    def _find_csvs(pattern, fname):
        hits = []
        for p in sorted(glob.glob(str(pattern))):
            p = Path(p)
            if p.is_file():
                hits.append(p)
            elif (p / fname).is_file():
                hits.append(p / fname)
            else:
                hits.extend(sorted(p.rglob(fname)))
        return hits

    def _load_curve(self, path, cfg):
        df = pd.read_csv(path)
        for c in (self.xcol, cfg["column"]):
            if c not in df.columns:
                raise KeyError(f"{path}: column '{c}' not found. Has: {list(df.columns)}")
        df = df[[self.xcol, cfg["column"]]].dropna().sort_values(self.xcol)
        df = df.drop_duplicates(self.xcol, keep="last")
        y = df[cfg["column"]].to_numpy(float)
        if cfg.get("cumsum"):
            y = np.cumsum(y)
        return df[self.xcol].to_numpy(float) * self.x_scale, y

    def _aggregate(self, curves):
        xmax = self.xmax or min(x.max() for x, _ in curves)
        # start where every seed has data: np.interp would extend the first value back to frame 0
        xmin = min(max(x.min() for x, _ in curves), xmax)
        grid = np.linspace(xmin, xmax, self.points)
        Y = np.stack([np.interp(grid, x, y) for x, y in curves])  # seeds x points
        if self.smooth > 1:
            Y = pd.DataFrame(Y.T).rolling(self.smooth, min_periods=1).mean().to_numpy().T
        mean = Y.mean(0)
        if self.band == "minmax":
            lo, hi = Y.min(0), Y.max(0)
        elif self.band == "ci":
            d = 1.96 * Y.std(0) / np.sqrt(len(Y))
            lo, hi = mean - d, mean + d
        else:
            d = Y.std(0)
            lo, hi = mean - d, mean + d
        return grid, mean, lo, hi

    # ---------------------------------------------------------- plotting
    def _draw(self, ax, key):
        cfg = self.METRICS[key]
        tops, lows = [], []
        for i, (label, pattern) in enumerate(self.runs.items()):
            files = self._find_csvs(pattern, cfg["file"])
            if not files:
                raise FileNotFoundError(f"No {cfg['file']} found for '{label}': {pattern}")
            print(f"[{key}] {label}: {len(files)} seed(s)")
            curves = [self._load_curve(f, cfg) for f in files]
            x, m, lo, hi = self._aggregate(curves)
            c = self.colors[i % len(self.colors)]
            ax.fill_between(x, lo, hi, color=c, alpha=0.18, linewidth=0, zorder=2 + i)
            ax.plot(x, m, color=c, lw=self.lw, solid_capstyle="round", zorder=10 + i)
            tops += [m.max(), hi.max()]
            lows += [m.min(), lo.min()]

        ax.set_xlabel(self.xlabel)
        ax.set_ylabel(cfg["ylabel"])
        ax.grid(True, color="#d9d9d9", lw=0.8)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g}m"))
        ax.set_xlim(left=0)

        if cfg["percent"]:
            as_fraction = max(tops) <= 1.5
            top = 1.0 if as_fraction else 100.0
            ax.yaxis.set_major_formatter(PercentFormatter(1.0 if as_fraction else 100,
                                                           decimals=0))
            ax.set_ylim(-0.05 * top, 1.05 * top)
        elif min(lows) >= 0:
            ax.set_ylim(bottom=0)

        # title: task name, plus the metric when several panels share a figure
        ax.set_title(self.title, pad=12)

    def _finish(self, fig, show_legend=True):
        if show_legend:
            handles = [Line2D([0], [0], color=self.colors[i % len(self.colors)], lw=6,
                              label=label) for i, label in enumerate(self.runs)]
            fig.legend(handles=handles, loc="lower center", ncol=len(handles),
                       frameon=False, fontsize=20, handlelength=2.2, columnspacing=1.8)
            fig.tight_layout(rect=[0, 0.09, 1, 1])
        else:
            fig.tight_layout()

    @staticmethod
    def _close(fig, show):
        if show:
            plt.show()
        plt.close(fig)
