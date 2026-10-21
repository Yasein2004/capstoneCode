"""Plot learning curves for the runs in student_rl/runs/ (one curve per run; smoke runs skipped)."""

from pathlib import Path

try:
    from student_rl.curve_plotter import CurvePlotter
except ImportError:  # run as a script from student_rl/
    from curve_plotter import CurvePlotter

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def main() -> None:
    runs = {p.name: str(p) for p in sorted(RUNS.iterdir())
            if p.is_dir() and "smoke" not in p.name and (p / "train.csv").is_file()} if RUNS.is_dir() else {}
    if not runs:
        raise SystemExit(f"no finished runs with a train.csv in {RUNS}")
    plotter = CurvePlotter(runs=runs, title="fruit_gym_agent", out_dir=str(HERE / "plots"))
    plotter.run()                                         # dormant ratio + episode reward
    plotter.run(["success_rate", "ripe_fruits_picked"])   # evaluation metrics
    plotter.run(combined=True)                            # both default metrics side by side


if __name__ == "__main__":
    main()
