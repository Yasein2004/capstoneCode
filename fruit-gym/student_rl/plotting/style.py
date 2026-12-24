"""The look of all figures: page, axes, colours, lines, legends and notes. No data is read here."""
from __future__ import annotations

from collections import namedtuple
from functools import lru_cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.patheffects import Normal, Stroke
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox

from .runs import HALF, Run, Seeds, Series

WIDTH, DPI, BANNER = 7.2, 220, 0.2           # inches, dots per inch, height of the banner in inches
LINE = 0.138                                 # height of one line of a note in inches
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GREY = "#5f5f5f"
DASH = (4, 2.7)
STYLE = {"shared": ("#257de0", "o"), "separate": ("#f47230", "s"), "repeat": (GREY, "")}
VARIANT_STYLE = {"shared": (("#00b894", "s"), ("#f2a600", "^")),        # depends on the baseline, so that no two runs
                 "separate": (("#00b894", "D"), ("#6a4ce2", "^"))}      # in one plot share a marker
TAU_COLOR = {0.1: "#0e3d7e", 0.05: "#1b64be", 0.01: "#84b9f3"}
HEAT_COLORS = ("#f0f0f0", "#dadada", "#bdbdbd", "#9a9a9a", "#747474", "#4c4c4c", "#191919")
HEAT_EDGES = (0, 2, 5, 10, 20, 30, 40, 100)
GRID_X, GRID_W = (0.55, 2.77, 4.99), 1.98    # three panels in a row (inches), one y-axis
LEARN_X, LEARN_W = (0.55, 2.69, 5.12), 1.90  # the same when the third panel has its own y-axis
SIDE = {"variant_1": -0.009, "variant_2": 0.009}  # sideways shift (part of the x-axis), so that equal lines stay visible
SIM_TEXT = "SIMULATED EXAMPLE DATA, NOT RESULTS"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 8,
    "axes.titlesize": 8.5, "axes.titleweight": "semibold", "axes.titlecolor": INK, "axes.labelsize": 8,
    "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.75, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": True,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.size": 2.5, "ytick.major.size": 0, "xtick.major.width": 0.75, "pdf.fonttype": 42})

Curve = namedtuple("Curve", "key run color marker label")


def side(c: Curve, times: float = 1.0) -> float:
    """How far a curve is drawn to the side, in steps (SIDE). At most a third of a block: in a long run, too, every marker
    must stand beside its own block or perturbation."""
    most = c.run.block_size / 3
    return float(np.clip(times * SIDE.get(c.key, 0) * c.run.steps, -most, most))


class Page:
    """One figure. All positions are in inches from the top left corner; the first 0.2 inches are for the banner of simulated
    data and are cut off when there is none."""

    def __init__(self, ctx, height: float, banner: str | None = None, color: str = "#efefef"):
        self.ctx, self.hollow, self.note_text = ctx, False, ""
        banner = banner or ctx.banner
        self.shift = 0.0 if banner else BANNER
        self.height = height - self.shift
        self.fig = plt.figure(figsize=(WIDTH, self.height))
        if banner:
            a = self.axes(0, 0, WIDTH, BANNER)
            a.axis("off")
            a.add_patch(Rectangle((0, 0), 1, 1, color=color, transform=a.transAxes))
            a.text(0.5, 0.47, banner, ha="center", va="center", fontsize=7.5, fontweight="semibold", color=INK,
                   transform=a.transAxes)

    def axes(self, x, y, w, h, title: str | None = None):
        ax = self.fig.add_axes([x / WIDTH, 1 - (y - self.shift + h) / self.height, w / WIDTH, h / self.height])
        if title:
            ax.set_title(title, loc="left", pad=4)
        return ax

    def text(self, x, y, s, **kw):
        kw = {"fontsize": 7.5, "color": INK2, "va": "center", **kw}
        return self.fig.text(x / WIDTH, 1 - (y - self.shift) / self.height, s, **kw)

    def note(self, s: str, x: float = 0.55) -> None:
        """Small text at the bottom: which scenes and seed, what a point is and how it was measured. In the thesis it belongs
        into the caption, so it is also written to captions.txt."""
        self.note_text = s
        self.text(x, self.height + self.shift - 0.05, s, va="bottom", linespacing=1.25)

    def legend(self, handles, lead: str = "", y: float = 0.37, **kw) -> None:
        """One row on top; `lead` are words before the first entry."""
        x = 0.55
        if lead:
            t = self.text(x, y, lead, fontsize=8, color=INK)
            x += t.get_window_extent(self.fig.canvas.get_renderer()).width / self.fig.dpi + 0.12
        opts = {"handlelength": 1.6, "columnspacing": 1.5, "handletextpad": 0.5, "frameon": False, "fontsize": 8, "borderpad": 0,
                "labelcolor": INK, "loc": "center left", **kw}
        place = lambda px, py: (px / WIDTH, 1 - (py - self.shift) / self.height)  # noqa: E731
        handles = list(handles)
        row = self.fig.legend(handles=handles, ncol=len(handles), bbox_to_anchor=place(x, y), **opts)
        if self.hollow:                                            # after the last entry, or below it if the row is full
            end = row.get_window_extent(self.fig.canvas.get_renderer()).x1 / self.fig.dpi + 0.1
            mark = Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=INK2, mew=1, label="block not finished")
            self.fig.legend(handles=[mark], bbox_to_anchor=place(end, y) if end < 5.9 else place(0.55, y + 0.165), **opts)

    def save(self, name: str, thesis: bool = True) -> None:
        """The figure as png. Real data: also thesis/<name>.pdf, sharp at every size and without the note, and the note in
        captions.txt. Simulated figures get no thesis version, so that none can slip into the thesis."""
        self.fig.savefig(self.ctx.out / name, dpi=DPI)
        self.ctx.written.append(name)
        if self.note_text:
            self.ctx.captions.append((name, self.note_text))
        if thesis and not self.ctx.simulated:
            low = LINE * (self.note_text.count("\n") + 1) + 0.07 if self.note_text else 0.0
            pdf = self.ctx.out / "thesis" / (name.rsplit(".", 1)[0] + ".pdf")
            pdf.parent.mkdir(exist_ok=True)
            self.fig.savefig(pdf, bbox_inches=Bbox([[0, low], [WIDTH, self.height]]))
            self.ctx.written.append(f"thesis/{pdf.name}")
        plt.close(self.fig)


# ------------------------------------------------------------------------------------------------------ notes
@lru_cache(maxsize=None)
def word_width(word: str) -> float:
    """The width of a word in a note, in inches."""
    return RendererAgg(1, 1, DPI).get_text_width_height_descent(word, FontProperties(size=7.5), False)[0] / DPI


def note_lines(*sentences: str) -> str:
    """The sentences of a note as one text, broken into lines of about the same length that fit on the page. "a = b" and
    "τ 0.025" are never divided."""
    text = " ".join(s for s in sentences if s).replace(" = ", "\u00a0=\u00a0").replace("τ ", "τ\u00a0")
    words, space = text.split(" "), word_width("a a") - word_width("aa")

    def lines(limit: float) -> list[list[str]]:
        out, used = [], np.inf
        for word in words:
            used += space + word_width(word)
            if used > limit:
                out.append([])
                used = word_width(word)
            out[-1].append(word)
        return out

    room = WIDTH - 0.55 - 0.12                                    # a note begins at the left edge of the panels
    best = lines(room)
    for limit in np.arange(room - 0.03, 3, -0.05):                # narrower, as long as it needs no further line
        narrow = lines(limit)
        if len(narrow) > len(best):
            break
        best = narrow
    return "\n".join(map(" ".join, best)).replace("\u00a0", " ")


def page_for(ctx, bottom: float, note: str) -> Page:
    """A page whose lowest panels end at `bottom` (inches), with place for the names under them and for the note."""
    return Page(ctx, bottom + 0.47 + LINE * (note.count("\n") + 1))


# ------------------------------------------------------------------------------------------------------ words
def steps_text(v: float) -> str:
    return "0" if v == 0 else f"{v / 1e6:.4g}M" if v >= 1e6 else f"{v / 1e3:.4g}K"


def blocks_text(run: Run, first: int, last: int | None = None) -> str:
    """The steps of a block, e.g. 600K-700K."""
    last = first if last is None else last
    return f"{steps_text(first * run.block_size)}-{steps_text(min((last + 1) * run.block_size, run.end))}"


# ------------------------------------------------------------------------------------------------------ axes
def step_ticks(total: int) -> tuple[list[int], list[str]]:
    unit = (1_000_000 if total > 3_000_000 else 500_000 if total > 1_000_000 else 200_000 if total > 500_000 else
            100_000 if total > 250_000 else 50_000)                # at most 7 names up to 6,500,000 steps; more could touch
    ticks = list(range(0, total + 1, unit))
    if total - ticks[-1] >= 0.6 * unit:
        ticks.append(total)
    return ticks, ["0.5M" if t == 500_000 and total > 1_000_000 else steps_text(t) for t in ticks]


def step_axis(ax, total: int, label: bool = True) -> None:
    ticks, names = step_ticks(total)
    ax.set_xlim(0, total)
    ax.set_xticks(ticks, names if label else [""] * len(ticks))
    if label:
        ax.set_xlabel("environment steps", labelpad=2)
    ax.grid(axis="y", color=GRID, lw=0.75)


def y_axis(ax, ticks, labels: bool = True, top: float | None = None, bottom: float | None = None) -> None:
    ax.set_ylim(ticks[0] if bottom is None else bottom, ticks[-1] if top is None else top)
    ax.set_yticks(ticks, [f"{t:g}".replace("-", "\u2212") for t in ticks] if labels else [""] * len(ticks))


def write_free(ax, text: str, places) -> None:
    """A small grey text in a panel, at the first of `places` where no line runs through it. A place is (0 left, 0.5 middle
    or 1 right in the panel; the height on the y-axis; 0 above or 1 below it). Draw it last."""
    t = ax.annotate(text, (0, 0), xytext=(0, 0), xycoords=ax.get_yaxis_transform(), textcoords="offset points", color=INK2,
                    fontsize=7.5, path_effects=[Stroke(linewidth=3, foreground="white"), Normal()])
    lines = [line.get_transform().transform_path(line.get_path()) for line in ax.lines]

    def crossing(place) -> int:
        x, y, below = place
        t.xy = x, y
        t.set(position=(4 - 8 * x, -3 if below else 2), ha={0: "left", 0.5: "center", 1: "right"}[x],
              va="top" if below else "bottom")
        box = t.get_window_extent().padded(8, 0)             # some space beside it, so that no marker seems to belong to it
        return sum(line.intersects_bbox(box, filled=False) for line in lines)

    crossing(min(places, key=crossing))                      # this call moves the text to the chosen place


def nice_ticks(values, low: float | None = 0.0, bins: int = 4, floor: float = 1.0) -> np.ndarray:
    """Round axis ticks that cover all values; `low` = fixed lower end, `floor` = smallest height of the axis."""
    v = np.concatenate([np.ravel(np.asarray(x, dtype=float)) for x in values]) if len(values) else np.array([])
    v = v[np.isfinite(v)]
    lo, hi = (v.min(), v.max()) if len(v) else (0.0, floor)
    lo = lo if low is None else low
    hi = max(hi, lo + floor)
    t = MaxNLocator(nbins=bins, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    return np.round(t, 10)


def half_line(ax) -> None:
    ax.axhline(HALF, color=INK2, lw=1, dashes=DASH, zorder=1.5)


# ------------------------------------------------------------------------------------------------------ lines
def key_line(c: Curve, label: str | None = None) -> Line2D:
    """The legend entry of a run."""
    return Line2D([], [], color=c.color, lw=1.6 if c.marker else 1.1, marker=c.marker or None, ms=4.2, mec="white", mew=0.4,
                  label=label or c.label)


def band_key() -> Patch:
    """The legend entry of the band over the seeds."""
    return Patch(facecolor="#d9d9d9", label="band: ±1 standard deviation over the seeds")


def keys(curves) -> list:
    """The legend: one entry per run, one for all equal runs together, and the band of several seeds."""
    return [key_line(c) for c in curves if c.label != "_"] + [band_key()] * isinstance(curves[0].run, Seeds)


def mark_size(c: Curve, rank: int, size: float) -> float:
    """Size of the markers of a curve without a line, one per perturbation. In a run of more than 30 blocks they lie close
    together: the curve on top (rank 0) gets the smallest ones, so that equal values stay visible."""
    return size if c.run.steps <= 30 * c.run.block_size else (2.6, 3.4, 5.0)[min(rank, 2)]


def draw_series(page: Page, ax, x, s: Series, color, marker, rank: int = 0, limits=(-np.inf, np.inf)) -> None:
    """One line with one point per block. rank 0 lies on top; lines below it get slightly larger markers, so that equal
    values stay visible. A block that is not finished gets a hollow marker. Several seeds: the line is their mean, the band
    +-1 standard deviation, cut at `limits` (the values that are possible)."""
    z = 5 - 0.5 * rank
    if s.sd is not None:
        ax.fill_between(x, np.clip(s.value - s.sd, *limits), np.clip(s.value + s.sd, *limits), color=color, alpha=0.17, lw=0,
                        zorder=1.7)
    size = (3.3, 4.5, 5.2)[min(rank, 2)]
    dots = (2.0, 3.4, 5.0)[min(rank, 2)] if len(x) > 30 else size              # many blocks: less room for each marker
    kw = dict(color=color, lw=(1.5 if marker else 1.1), zorder=z, clip_on=False, solid_capstyle="round",
              solid_joinstyle="round")
    ax.plot(x, s.value, marker=marker or None, ms=dots, mec="white", mew=0.4, **kw)
    open_ = np.isfinite(s.value) & ~s.finished
    if open_.any():
        page.hollow = True
        ax.plot(x[open_], s.value[open_], ls="", marker=marker or "o", ms=size + 0.3, mfc="white", mec=color, mew=1.0,
                zorder=z + 0.2, clip_on=False)


def spread(values, gap: float) -> list[float]:
    """Positions for number labels: at their values, but at least `gap` apart."""
    order = np.argsort(values, kind="stable")
    pos = np.array(values, dtype=float)
    for _ in range(50):
        for a, b in zip(order, order[1:]):
            d = gap - (pos[b] - pos[a])
            if d > 1e-9:
                pos[a], pos[b] = pos[a] - d / 2, pos[b] + d / 2
    return list(pos)
