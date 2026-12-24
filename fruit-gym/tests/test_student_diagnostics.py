"""Trainer side of the dormancy diagnostics: train_fruitgym.py and student_rl/diagnostics_log.py.

The configuration and the command line, the probe at the start of a run and on --resume, the three
CSV files and their resume trims, the schedule helpers and the picks, and end-to-end Workspace runs on
a tiny fake environment with a deterministic fake replay stream: training is bit-identical with the
diagnostics on or off, also when they fail. CPU only: no MuJoCo, no GPU, 2 threads."""

from __future__ import annotations

import contextlib
import csv
import json
import math
import os
import random
import shutil
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("dm_env")
gym = pytest.importorskip("gymnasium")

from student_rl import diagnostics_log as dl  # noqa: E402
from student_rl import probe as probe_tool  # noqa: E402
from student_rl import scene_log  # noqa: E402

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[2]
CAMS = ("wrist1", "wrist2")
GRID = (0.01, 0.025, 0.05, 0.1)
NEW_KEYS = ("dormancy_diagnostics", "dormancy_every_updates", "dormancy_taus", "probe_path", "probe_sha256",
            "probe_every_frames", "perturb_dense_every", "perturb_dense_updates", "perturb_tail_every",
            "perturb_tail_updates")
TIMING = {"fps", "total_time", "env_ms", "act_ms", "update_ms"}
ROW_KEY = ("step", "source", "phase", "since_perturb", "network", "part", "layer", "tau")
ARRAYS = ("observation", "observation_sensor", "action")


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    """Never touch the GPU (a training run may be using it): no CUDA initialisation at all."""
    monkeypatch.setenv("STUDENT_RL_DEVICE", "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture()
def trainer(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "DrM"))
    monkeypatch.syspath_prepend(str(ROOT / "fruit-gym" / "student_rl"))
    import train_fruitgym

    return train_fruitgym


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path, columns, rows, tail=""):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)
        f.write(tail)


def make_probe(n=12, cams=CAMS, sensor=18, action=5, seed=0, meta=None):
    rng = np.random.default_rng(seed)
    probe = {"observation": rng.integers(0, 256, (n, 3 * len(cams), 84, 84), dtype=np.uint8),
             "observation_sensor": rng.standard_normal((n, sensor)).astype(np.float32),
             "action": rng.uniform(-1, 1, (n, action)).astype(np.float32)}
    probe["meta"] = meta if meta is not None else {
        "source_config": {"cameras": list(cams), "scene": "x02_bush"}, "n": n, "sensor_dim": sensor,
        "action_dim": action}
    return probe


def write_probe(path, **kwargs) -> str:
    return probe_tool.save_probe(make_probe(**kwargs), path)


# ============================================================
# Config
# ============================================================

def test_config_defaults(trainer):
    cfg = trainer.Config()
    assert cfg.dormancy_diagnostics is True
    assert (cfg.dormancy_every_updates, cfg.dormancy_taus) == (250, GRID)
    assert (cfg.probe_path, cfg.probe_sha256) == ("probes/probe_x02_bush_2cam.npz", "")
    assert (cfg.probe_every_frames, cfg.perturb_dense_every, cfg.perturb_dense_updates) == (10_000, 10, 500)
    assert (cfg.perturb_tail_every, cfg.perturb_tail_updates) == (250, 5_000)
    cfg.finalize()
    cfg.validate()
    assert dl.dormancy_taus(cfg.dormancy_taus, cfg.dormant_threshold) == GRID
    assert not set(NEW_KEYS) & set(cfg.agent_kwargs((6, 84, 84), (5,)))  # none of them reaches the agent


def test_config_round_trip_keeps_the_new_fields(trainer):
    cfg = trainer.Config(dormancy_taus=(0.05, 0.1), probe_sha256="ab" * 32, perturb_tail_every=0)
    cfg.finalize()
    d = json.loads(json.dumps(cfg.to_dict()))
    assert d["dormancy_taus"] == [0.05, 0.1] and d["probe_sha256"] == "ab" * 32
    restored = trainer.Config.from_dict(d)
    assert restored == cfg and type(restored.dormancy_taus) is tuple
    assert trainer.Config.from_dict({**d, "dormancy_taus": [1, 0.5]}).dormancy_taus == (1.0, 0.5)  # floats


@pytest.mark.parametrize("older", [False, True])
def test_a_config_saved_before_the_diagnostics_resumes_with_them_off(trainer, older):
    old = json.loads(json.dumps(trainer.Config().to_dict()))
    for key in NEW_KEYS:
        del old[key]
    if older:  # also from before the scene option and the evaluation videos
        for key in [k for k in old if k == "scene" or k.startswith("video_")]:
            del old[key]
    cfg = trainer.Config.from_dict(old)
    assert cfg.dormancy_diagnostics is False and (cfg.probe_path, cfg.probe_sha256) == ("", "")
    assert cfg.dormancy_taus == GRID and type(cfg.dormancy_taus) is tuple
    cfg.finalize()
    cfg.validate()
    expected = trainer.Config(dormancy_diagnostics=False, probe_path="", probe_sha256="",
                              **({"scene": "original"} if older else {}))
    expected.finalize()
    assert cfg == expected  # nothing else changes
    # a resume of a resume: the stored config now has the keys, with the "off" values
    again = cfg
    for _ in range(2):
        again = trainer.Config.from_dict(json.loads(json.dumps(again.to_dict())))
        assert again == cfg and again.dormancy_diagnostics is False and again.probe_path == again.probe_sha256 == ""


def test_smoke_settings_are_valid_and_round_trip(trainer):
    smoke = trainer.Config()
    smoke.apply_smoke()
    smoke.finalize()
    smoke.validate()
    assert (smoke.dormancy_every_updates, smoke.probe_every_frames) == (25, 200)
    assert (smoke.perturb_dense_every, smoke.perturb_dense_updates) == (10, 50)
    assert (smoke.perturb_tail_every, smoke.perturb_tail_updates) == (25, 200)
    assert trainer.Config.from_dict(json.loads(json.dumps(smoke.to_dict()))) == smoke


@pytest.mark.parametrize("change", [
    {"dormant_threshold": 0.0}, {"dormant_threshold": 1.0}, {"target_dormant_ratio": 0.0},
    {"target_dormant_ratio": 1.0}, {"dormancy_taus": ()}, {"dormancy_taus": (0.0, 0.1)},
    {"dormancy_taus": (0.5, 1.0)}, {"dormancy_every_updates": 0}, {"probe_every_frames": 0},
    {"perturb_dense_every": 0}, {"perturb_dense_updates": 0}, {"perturb_tail_every": -1},
    {"perturb_tail_updates": 500}, {"probe_path": "", "probe_sha256": "ab" * 32},
])
def test_validate_rejects_out_of_range_diagnostics_settings(trainer, change):
    cfg = trainer.Config(**change)
    cfg.finalize()
    with pytest.raises(AssertionError):
        cfg.validate()


def test_validate_accepts_the_stored_hyperparameters_and_no_tail(trainer):
    # every existing run stored dormant_threshold 0.025 and target_dormant_ratio 0.2
    cfg = trainer.Config(dormant_threshold=0.025, target_dormant_ratio=0.2, perturb_tail_every=0,
                         perturb_tail_updates=0)
    cfg.finalize()
    cfg.validate()  # without a tail perturb_tail_updates is unused


# ============================================================
# Command line
# ============================================================

class _Stop(Exception):
    pass


def test_the_new_flags_parse_with_default_none(trainer):
    args = trainer.parse_args([])
    assert (args.dormant_threshold, args.target_dormant_ratio, args.probe, args.no_dormancy_diagnostics) == \
        (None, None, None, None)
    args = trainer.parse_args(["--dormant-threshold", "0.05", "--target-dormant-ratio", "0.3", "--probe", "x.npz",
                               "--no-dormancy-diagnostics"])
    assert (args.dormant_threshold, args.target_dormant_ratio, args.probe, args.no_dormancy_diagnostics) == \
        (0.05, 0.3, "x.npz", True)


@pytest.mark.parametrize("argv, flag", [
    (["--dormant-threshold", "0.05"], "--dormant-threshold"),
    (["--target-dormant-ratio", "0.3"], "--target-dormant-ratio"),
    (["--probe", "none"], "--probe"),
    (["--no-dormancy-diagnostics"], "--no-dormancy-diagnostics"),
])
def test_each_new_flag_is_refused_on_resume_before_the_checkpoint_is_read(tmp_path, trainer, argv, flag):
    (tmp_path / "checkpoint.pt").write_bytes(b"")  # unreadable: the refusal comes first
    with pytest.raises(SystemExit, match=f"{flag} cannot change on --resume"):
        trainer.main(["--resume", str(tmp_path), *argv])


@pytest.fixture()
def new_run(trainer, monkeypatch, tmp_path):
    """main() of a new run up to the Workspace (a stub that stops there); runs/ and student_rl/ (HERE,
    where relative probe paths are looked up) in tmp_path."""
    runs, here = tmp_path / "runs", tmp_path / "student_rl"
    here.mkdir()
    monkeypatch.setattr(trainer, "RUNS_DIR", runs)
    monkeypatch.setattr(trainer, "HERE", here)
    seen = {}

    def _workspace(cfg, run_dir, **kwargs):  # keywords only, like main() passes them
        seen.clear()
        seen.update(cfg=cfg, run_dir=run_dir, **kwargs)
        raise _Stop

    monkeypatch.setattr(trainer, "Workspace", _workspace)

    def start(*argv):
        with pytest.raises(_Stop):
            trainer.main(list(argv))
        return seen, json.loads((seen["run_dir"] / "config.json").read_text())

    start.runs, start.here = runs, here
    return start


def run_dirs(runs: Path) -> list:
    return sorted(p.name for p in runs.iterdir()) if runs.exists() else []


def test_flags_reach_a_new_run(new_run, trainer):
    write_probe(new_run.here / "probes" / "probe_x02_bush_2cam.npz")  # a default probe exists
    seen, cfg = new_run("--dormant-threshold", "0.05", "--target-dormant-ratio", "0.3", "--no-dormancy-diagnostics",
                        "--tag", "flags")
    assert (cfg["dormant_threshold"], cfg["target_dormant_ratio"], cfg["dormancy_diagnostics"]) == (0.05, 0.3, False)
    assert (cfg["probe_path"], cfg["probe_sha256"]) == ("", "") and seen["probe"] is None
    assert not (seen["run_dir"] / "probe.npz").exists()
    kwargs = seen["cfg"].agent_kwargs((6, 84, 84), (5,))
    assert (kwargs["dormant_threshold"], kwargs["target_dormant_ratio"]) == (0.05, 0.3)
    before = run_dirs(new_run.runs)
    with pytest.raises(SystemExit, match="--probe cannot be combined with --no-dormancy-diagnostics"):
        trainer.main(["--probe", "none", "--no-dormancy-diagnostics", "--tag", "both"])
    with pytest.raises(AssertionError, match="between 0 and 1"):
        trainer.main(["--dormant-threshold", "1.5", "--tag", "range"])
    assert run_dirs(new_run.runs) == before


def test_a_loaded_probe_is_recorded_and_the_run_measures_its_own_copy(new_run):
    sha = write_probe(new_run.here / "probes" / "probe_x02_bush_2cam.npz")
    seen, cfg = new_run("--tag", "default")
    assert (cfg["probe_path"], cfg["probe_sha256"]) == ("probes/probe_x02_bush_2cam.npz", sha)
    copy, copy_sha = probe_tool.load_probe(seen["run_dir"] / "probe.npz")
    assert copy_sha == sha
    assert all(np.array_equal(seen["probe"][k], copy[k]) for k in ARRAYS)
    assert seen["probe_note"] == f"probes/probe_x02_bush_2cam.npz sha256 {sha[:12]}"
    assert seen["cfg"].probe_sha256 == sha  # Workspace.meta copies cfg: every checkpoint records the probe


def test_an_explicit_probe_is_looked_up_in_the_current_directory_then_in_student_rl(new_run, trainer, tmp_path,
                                                                                   monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    sha_cwd = write_probe(cwd / "probes" / "p.npz", seed=1)
    sha_here = write_probe(new_run.here / "probes" / "p.npz", seed=2)
    seen, cfg = new_run("--probe", "probes/p.npz", "--tag", "cwd")
    assert cfg["probe_sha256"] == sha_cwd and cfg["probe_path"] == str((cwd / "probes" / "p.npz").resolve())
    (cwd / "probes" / "p.npz").unlink()
    seen, cfg = new_run("--probe", "probes/p.npz", "--tag", "here")
    assert (cfg["probe_path"], cfg["probe_sha256"]) == ("probes/p.npz", sha_here)
    assert probe_tool.load_probe(seen["run_dir"] / "probe.npz")[1] == sha_here
    before = run_dirs(new_run.runs)
    with pytest.raises(SystemExit) as err:
        trainer.main(["--probe", "probes/missing.npz", "--tag", "missing"])
    assert str((cwd / "probes" / "missing.npz").resolve()) in str(err.value)
    assert str((new_run.here / "probes" / "missing.npz").resolve()) in str(err.value)
    assert run_dirs(new_run.runs) == before  # no run directory


def test_probe_none_starts_without_a_probe(new_run):
    write_probe(new_run.here / "probes" / "probe_x02_bush_2cam.npz")  # even when the default exists
    seen, cfg = new_run("--probe", "none", "--tag", "none")
    assert (cfg["probe_path"], cfg["probe_sha256"], cfg["dormancy_diagnostics"]) == ("", "", True)
    assert seen["probe"] is None and seen["probe_note"] == "no probe: --probe none"
    assert not (seen["run_dir"] / "probe.npz").exists()


def test_a_missing_default_probe_warns_and_the_run_starts_without_one(new_run, capsys):
    seen, cfg = new_run("--tag", "nodefault")
    out = capsys.readouterr().out
    assert "WARNING: no probe for the dormancy measurements" in out and "cannot be added later" in out
    assert "python -m student_rl.probe --run" in out and "--probe none" in out
    assert (cfg["probe_path"], cfg["probe_sha256"]) == ("", "") and seen["probe"] is None
    assert seen["probe_note"].startswith("no probe: the default probe")


@pytest.mark.parametrize("kwargs, match", [
    (dict(meta={"source_config": {"cameras": ["wrist2", "wrist1"]}}), r"cameras \['wrist2', 'wrist1'\]"),
    (dict(cams=("wrist1",)), r"images are \(3, 84, 84\)"),
    (dict(sensor=17), "arm state size is 17"),
    (dict(action=4), "action size is 4"),
])
def test_an_explicit_probe_that_does_not_fit_stops_before_any_run_directory(new_run, trainer, kwargs, match):
    path = new_run.here / "bad.npz"
    probe_tool.save_probe(make_probe(**kwargs), path)
    with pytest.raises(SystemExit, match=match):
        trainer.main(["--probe", str(path), "--tag", "bad"])
    path.write_bytes(b"not a probe file")
    with pytest.raises(SystemExit, match="ValueError"):
        trainer.main(["--probe", str(path), "--tag", "bad"])
    assert run_dirs(new_run.runs) == []


def test_a_default_probe_that_does_not_fit_warns_and_is_not_used(new_run, capsys):
    default = new_run.here / "probes" / "probe_x02_bush_2cam.npz"
    probe_tool.save_probe(make_probe(meta={"source_config": {"cameras": ["wrist2", "wrist1"]}}), default)
    seen, cfg = new_run("--tag", "swapped")
    assert "WARNING: no probe" in capsys.readouterr().out
    assert (cfg["probe_path"], cfg["probe_sha256"]) == ("", "") and seen["probe"] is None
    # --cameras wrist1 stays usable with the two-camera default probe in place
    probe_tool.save_probe(make_probe(), default, force=True)
    seen, cfg = new_run("--cameras", "wrist1", "--tag", "onecam")
    assert "images are (6, 84, 84)" in capsys.readouterr().out
    assert (cfg["probe_path"], cfg["probe_sha256"]) == ("", "") and seen["probe"] is None


def test_probe_warnings_do_not_stop_a_run(new_run, capsys):
    path = new_run.here / "nocams.npz"
    sha = probe_tool.save_probe(make_probe(meta={}), path)  # no source cameras, sizes from the arrays
    seen, cfg = new_run("--probe", str(path), "--randomize-domain", "--tag", "warn")
    out = capsys.readouterr().out
    assert "order unchecked" in out and "does not record the scenes it shows" in out
    assert (cfg["probe_path"], cfg["probe_sha256"]) == ("nocams.npz", sha) and seen["probe"] is not None


def test_random_runs_have_a_default_probe_that_shows_their_scenes(new_run, capsys):
    fixed_sha = write_probe(new_run.here / "probes" / "probe_x02_bush_2cam.npz")
    natural = new_run.here / probe_tool.RANDOM_PROBES["x02_bush_natural"]
    sha = write_probe(natural, seed=3, meta={"source_config": {
        "cameras": list(CAMS), "scene": "x02_bush_natural", "randomize_domain": True}})
    _, cfg = new_run("--randomize-domain", "--tag", "random")
    assert (cfg["scene"], cfg["probe_path"], cfg["probe_sha256"]) == (
        "x02_bush_natural", "probes/probe_x02_bush_natural_2cam.npz", sha)
    assert new_run("--tag", "fixed")[1]["probe_sha256"] == fixed_sha
    assert "it shows" not in capsys.readouterr().out  # each run has inputs of its own kind of scenes

    _, cfg = new_run("--randomize-domain", "--probe", "probes/probe_x02_bush_2cam.npz", "--tag", "other")
    assert cfg["probe_sha256"] == fixed_sha
    assert "it shows the fixed scene x02_bush, this run trains in the random scenes x02_bush_natural" in \
        capsys.readouterr().out
    natural.unlink()
    _, cfg = new_run("--randomize-domain", "--tag", "missing")
    out = capsys.readouterr().out
    assert "python -m student_rl.probe_scenes --run" in out and "--probe probes/probe_x02_bush_natural_2cam.npz" in out
    assert "copy that run's probe.npz to student_rl/probes/probe_x02_bush_natural_2cam.npz" in out
    assert "their full range from about step 590,000;" in out  # 80% of the default 1,400,000 steps
    assert "random in every episode from about step 1,120,000\n" in out
    assert (cfg["probe_path"], cfg["probe_sha256"]) == ("", "")


# ------------------------------------------------------------ --resume
def checkpoint(trainer, run_dir: Path, cfg_dict: dict, step: int = 1000) -> None:
    """A minimal trainer checkpoint plus one replay file: what main() reads before the Workspace."""
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"format": trainer.checkpointing.FORMAT, "step": step, "episode": 1, "meta": {"cfg": cfg_dict},
                "agent_kwargs": trainer.Config().agent_kwargs((6, 84, 84), (5,))}, run_dir / "checkpoint.pt")
    (run_dir / "buffer").mkdir(exist_ok=True)
    np.savez(run_dir / "buffer" / "episode.npz", reward=np.zeros(3, np.float32))


@pytest.fixture()
def resume(trainer, monkeypatch, tmp_path):
    here = tmp_path / "student_rl"
    here.mkdir()
    monkeypatch.setattr(trainer, "HERE", here)
    seen = {}

    def _workspace(cfg, run_dir, **kwargs):
        seen.clear()
        seen.update(cfg=cfg, run_dir=run_dir, **kwargs)
        raise _Stop

    monkeypatch.setattr(trainer, "Workspace", _workspace)

    def run(run_dir):
        with pytest.raises(_Stop):
            trainer.main(["--resume", str(run_dir)])
        return seen

    run.here = here
    return run


@pytest.mark.parametrize("older", [False, True])
def test_a_plain_resume_of_a_truly_old_run_is_not_refused_and_adds_nothing(resume, trainer, tmp_path, monkeypatch,
                                                                         older):
    old = json.loads(json.dumps(trainer.Config().to_dict()))
    for key in [k for k in old if k in NEW_KEYS or (older and (k == "scene" or k.startswith("video_")))]:
        del old[key]
    run_dir = tmp_path / "old_run"
    checkpoint(trainer, run_dir, old)
    write_csv(run_dir / "train.csv", ["episode", "frame"], [[1, 500], [2, 1000]])
    before = sorted((p.relative_to(run_dir), p.stat().st_size) for p in run_dir.rglob("*") if p.is_file())

    def _no_probe_check(path):
        raise AssertionError("an old run gets no probe check")

    monkeypatch.setattr(trainer, "_load_probe", _no_probe_check)
    seen = resume(run_dir)
    cfg = seen["cfg"]
    assert cfg.dormancy_diagnostics is False and (cfg.probe_path, cfg.probe_sha256) == ("", "")
    assert seen["probe"] is None and seen["probe_note"] is None
    assert sorted((p.relative_to(run_dir), p.stat().st_size) for p in run_dir.rglob("*") if p.is_file()) == before
    stored = cfg.to_dict()  # what config_resume_*.json and the checkpoints then record
    assert stored["dormancy_diagnostics"] is False and stored["probe_path"] == stored["probe_sha256"] == ""


def test_a_finished_training_without_its_last_evaluation_can_be_resumed(resume, trainer, tmp_path):
    cfg = trainer.Config(num_train_frames=1_000_000, probe_path="", probe_sha256="")
    run_dir = tmp_path / "run"
    checkpoint(trainer, run_dir, json.loads(json.dumps(cfg.to_dict())), step=1_000_000)
    write_csv(run_dir / "eval.csv", ["episode", "frame"], [[1, 980_000]])  # Ctrl+C in the evaluation at the end
    assert resume(run_dir)["cfg"].num_train_frames == 1_000_000
    write_csv(run_dir / "eval.csv", ["episode", "frame"], [[1, 980_000], [2, 1_000_000]])
    with pytest.raises(SystemExit, match="pass --frames larger"):
        trainer.main(["--resume", str(run_dir)])


def test_the_last_evaluation_is_made_again_after_ctrl_c(trainer, build, tmp_path):
    cfg = small_cfg(trainer, probe_path="", probe_sha256="")
    run = tmp_path / "run"
    ws = build(cfg, run)
    evaluate = ws.evaluate

    def ctrl_c(final=False):
        if final:
            raise KeyboardInterrupt
        evaluate(final)

    ws.evaluate = ctrl_c
    try:
        with pytest.raises(KeyboardInterrupt):
            ws.train()
        ws.save()  # main()'s Ctrl+C handler
    finally:
        ws.close()
    assert trainer._last_frame(run / "eval.csv") == 90 and trainer._last_frame(run / "none.csv") == 0
    ws, _ = train_run(build, cfg, run, load=True)
    assert ws.global_step == 100 and trainer._last_frame(run / "eval.csv") == 100
    assert [r["frame"] for r in read_csv(run / scene_log.EVAL_FILE)[1]] == ["30"] * 2 + ["60"] * 2 + ["90"] * 2 + ["100"] * 2
    assert len(read_csv(run / "train.csv")[1]) == 10


def test_a_resumed_run_with_diagnostics_but_no_probe_gets_no_probe_check(resume, trainer, tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    checkpoint(trainer, run_dir, json.loads(json.dumps(trainer.Config().to_dict())))  # probe_sha256 ""

    def _no_probe_check(path):
        raise AssertionError("no probe was recorded: nothing to check")

    monkeypatch.setattr(trainer, "_load_probe", _no_probe_check)
    seen = resume(run_dir)
    assert seen["cfg"].dormancy_diagnostics is True and seen["probe"] is None
    assert seen["probe_note"] == "no probe: the run started without one"


def test_on_resume_the_copy_then_probe_path_is_used_and_never_another_file(resume, trainer, tmp_path, capsys):
    run_dir = tmp_path / "run"
    source = resume.here / "probes" / "p.npz"
    sha = write_probe(source)
    stored = dict(json.loads(json.dumps(trainer.Config().to_dict())), probe_path="probes/p.npz", probe_sha256=sha)
    checkpoint(trainer, run_dir, stored)
    shutil.copyfile(source, run_dir / "probe.npz")
    expected = probe_tool.load_probe(source)[0]

    seen = resume(run_dir)  # the run's copy
    assert all(np.array_equal(seen["probe"][k], expected[k]) for k in ARRAYS)
    assert seen["probe_note"] == f"probes/p.npz sha256 {sha[:12]}"
    (run_dir / "probe.npz").unlink()  # the copy is gone: probe_path, if it still has the same bytes
    seen = resume(run_dir)
    assert seen["probe"] is not None and "the probe is read from" in capsys.readouterr().out
    write_probe(run_dir / "probe.npz", seed=7)  # another file in both places: no probe, no SystemExit
    source.unlink()
    write_probe(source, seed=8)
    seen = resume(run_dir)
    out = capsys.readouterr().out
    assert seen["probe"] is None and seen["probe_note"].startswith("no probe: no file has the run's probe sha256")
    assert "WARNING" in out and "makes no probe measurements" in out
    assert seen["cfg"].probe_sha256 == sha and seen["cfg"].probe_path == "probes/p.npz"  # cfg unchanged
    source.unlink()
    (run_dir / "probe.npz").unlink()
    assert resume(run_dir)["probe"] is None  # neither file


# ============================================================
# Writers
# ============================================================

def dormancy_row(step, source="probe", phase="regular", since=None, **kw):
    return {"step": step, "source": source, "phase": phase, "since_perturb": since, "n": 1, "network": "actor",
            "part": "all", "layer": "all", "tau": 0.025, "dormant_ratio": 0.5, "n_units": 10, **kw}


def test_the_writer_writes_each_header_once_and_flushes_every_write(tmp_path):
    log = dl.DiagnosticsLog(tmp_path)
    for filename, columns in dl.FILES.values():  # created at the start with the header
        assert (tmp_path / filename).read_bytes() == (",".join(columns) + "\r\n").encode()
    log.write("dormancy", [dormancy_row(5, dormant_ratio=1 / 3, n_units=np.int64(4401))])
    log.event(7, "perturb", value=np.float64(0.25), aux=torch.tensor(0.5), note="two\nlines")
    _, rows = read_csv(tmp_path / "dormancy.csv")  # readable while the handle is held: flushed
    assert rows == [{"step": "5", "source": "probe", "phase": "regular", "since_perturb": "", "n": "1",
                     "network": "actor", "part": "all", "layer": "all", "tau": "0.025",
                     "dormant_ratio": repr(1 / 3), "n_units": "4401"}]
    assert float(rows[0]["dormant_ratio"]) == 1 / 3  # full precision
    _, events = read_csv(tmp_path / "events.csv")
    assert events == [{"step": "7", "event": "perturb", "value": "0.25", "aux": "0.5", "note": "two lines"}]
    log.close()
    log = dl.DiagnosticsLog(tmp_path)  # a resumed process appends; no second header
    log.write("picks", [("train", 3, 1, 3, "ripe", 1)])
    log.event(8, "resume", value=None, note="no probe")
    log.close()
    assert (tmp_path / "events.csv").read_text().count("step,event") == 1
    assert read_csv(tmp_path / "picks.csv")[1] == [{"split": "train", "step": "3", "episode": "1", "t": "3",
                                                   "kind": "ripe", "count": "1"}]
    assert read_csv(tmp_path / "events.csv")[1][1]["value"] == ""
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "events.csv").write_bytes(b"")  # an empty file gets the header too
    dl.DiagnosticsLog(empty).close()
    assert (empty / "events.csv").read_text().startswith("step,event")


def test_the_writer_never_raises(tmp_path, capsys):
    log = dl.DiagnosticsLog(tmp_path)
    log.write("dormancy", [{"step": 1}, ("too", "short")])  # a row with the wrong number of fields
    log.write("nope", [{"step": 1}])  # no such file
    log.close()
    out = capsys.readouterr().out
    assert out.count("rows not written") == 2


def test_rows_wait_while_a_file_cannot_be_opened_and_are_written_once_it_can(tmp_path, monkeypatch, capsys):
    real_open = dl._open_append
    locked = {"events.csv"}

    def _open(path):
        if path.name in locked:
            raise PermissionError(13, "Permission denied", str(path))
        return real_open(path)

    monkeypatch.setattr(dl, "_open_append", _open)
    log = dl.DiagnosticsLog(tmp_path)  # never raises
    for step in range(3):
        log.event(step, "drm_state", value=0.1, aux=0.2)
    assert not (tmp_path / "events.csv").exists()
    assert capsys.readouterr().out.count("cannot write") == 1  # one warning
    locked.clear()  # the file was closed in Excel
    log.event(3, "drm_state", value=0.1, aux=0.2)
    assert [r["step"] for r in read_csv(tmp_path / "events.csv")[1]] == ["0", "1", "2", "3"]
    assert "the waiting rows are written" in capsys.readouterr().out
    locked.add("picks.csv")  # locked again later: rows wait until close()
    log._handles.pop("picks").close()
    log.write("picks", [("eval", 9, 0, 1, "ripe", 1)])
    locked.clear()
    log.close()
    assert read_csv(tmp_path / "picks.csv")[1][0]["step"] == "9"


class _FlakyHandle:
    """An append handle that writes `budget` bytes, then fails with OSError (a full disk)."""

    def __init__(self, path, budget):
        self.f, self.budget = open(path, "ab", buffering=0), budget

    def tell(self):
        return self.f.tell()

    def write(self, data):
        if self.budget is not None and self.budget <= 0:
            raise OSError(28, "No space left on device")
        if self.budget is not None and len(data) > self.budget:
            n, self.budget = self.f.write(data[:self.budget]), 0
            return n
        if self.budget is not None:
            self.budget -= len(data)
        return self.f.write(data)

    def close(self):
        self.f.close()


def test_a_failing_write_resumes_exactly_where_the_file_ends(tmp_path, monkeypatch):
    budgets = [None, None, 30]  # dormancy and events fine; picks: its header (33 bytes) cut at 30, ...
    rows = [("train", s, 1, s, "ripe", 1) for s in range(1, 30)]

    def _open(path):
        return _FlakyHandle(path, budgets.pop(0) if budgets else None)

    monkeypatch.setattr(dl, "_open_append", _open)
    log = dl.DiagnosticsLog(tmp_path)
    budgets[:] = [50]  # ... reopened by the first write: 50 bytes, then the disk is full
    log.write("picks", rows[:10])
    log.write("picks", rows[10:])  # reopened, and the rest is written behind the 50 bytes
    log.close()
    reference = tmp_path / "reference"
    reference.mkdir()
    monkeypatch.setattr(dl, "_open_append", lambda path: open(path, "ab", buffering=0))
    ok = dl.DiagnosticsLog(reference)
    ok.write("picks", rows)
    ok.close()
    assert (tmp_path / "picks.csv").read_bytes() == (reference / "picks.csv").read_bytes()  # byte for byte


def test_the_queue_is_bounded_and_drops_the_oldest_rows(tmp_path, monkeypatch, capsys):
    locked = {"events.csv"}
    real_open = dl._open_append

    def _open(path):
        if path.name in locked:
            raise PermissionError(13, "Permission denied", str(path))
        return real_open(path)

    monkeypatch.setattr(dl, "_open_append", _open)
    log = dl.DiagnosticsLog(tmp_path, max_queued=3)
    for step in range(5):
        log.event(step, "drm_state")
    assert capsys.readouterr().out.count("the oldest are dropped") == 1
    locked.clear()
    log.close()
    assert [r["step"] for r in read_csv(tmp_path / "events.csv")[1]] == ["2", "3", "4"]


@contextlib.contextmanager
def excel_lock(path):
    """Hold a file open as Excel does: read/write access, others may only read (Windows)."""
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    handle = k32.CreateFileW(str(path), 0x80000000 | 0x40000000, 0x1, None, 3, 0x80, None)
    if handle == wintypes.HANDLE(-1).value:
        raise OSError(ctypes.get_last_error(), f"cannot lock {path}")
    try:
        yield
    finally:
        k32.CloseHandle(handle)


@pytest.mark.skipif(os.name != "nt", reason="Windows share modes")
def test_a_file_open_in_excel_before_the_start_is_written_after_it_is_closed(tmp_path, capsys):
    write_csv(tmp_path / "events.csv", dl.EVENT_COLUMNS, [[0, "start", 12, "", "probe"]])
    with excel_lock(tmp_path / "events.csv"):
        log = dl.DiagnosticsLog(tmp_path)
        log.event(5, "drm_state", value=1.0, aux=0.5)
        assert "cannot write" in capsys.readouterr().out
    log.event(6, "drm_state", value=1.0, aux=0.5)
    log.close()
    assert [r["step"] for r in read_csv(tmp_path / "events.csv")[1]] == ["0", "5", "6"]


# ============================================================
# Resume trims
# ============================================================

def drow(step, source, phase="regular", since=""):
    return [step, source, phase, since, 1, "actor", "all", "all", 0.025, 0.5, 10]


def test_the_trim_keeps_what_came_before_the_save_at_the_resumed_step(tmp_path, capsys):
    R = 100
    write_csv(tmp_path / "dormancy.csv", dl.DORMANCY_COLUMNS, [
        drow(99, "probe"), drow(100, "train"), drow(100, "probe"), drow(100, "probe", "pre_perturb"),
        drow(100, "probe", "post_perturb", 0), drow(101, "train"), drow(118, "probe", "after_perturb", 10)])
    write_csv(tmp_path / "events.csv", dl.EVENT_COLUMNS, [
        [0, "start", 512, "", "p sha256 x"], [50, "awaken", "", 0.1, ""], [99, "drm_state", 0.3, 0.4, ""],
        [100, "resume", 512, "", "p sha256 x"], [100, "perturb", 0.3, 0.35, ""], [100, "drm_state", 0.35, 0.4, ""],
        [100, "awaken", "", 0.15, ""], [100, "diag_error", "", "", "x"], [100, "diag_nan", 0.1, "", "y"],
        [150, "resume", 512, "", ""]])
    write_csv(tmp_path / "picks.csv", dl.PICK_COLUMNS, [
        ["train", 99, 4, 9, "ripe", 1], ["train", 100, 5, 7, "ripe", 1], ["eval", 100, 0, 3, "unripe", 1],
        ["train", 101, 6, 1, "ripe", 1]])
    dl.trim_for_resume(tmp_path, R)
    assert [(r["step"], r["source"], r["phase"]) for r in read_csv(tmp_path / "dormancy.csv")[1]] == \
        [("99", "probe", "regular"), ("100", "train", "regular")]
    assert [(r["step"], r["event"]) for r in read_csv(tmp_path / "events.csv")[1]] == \
        [("0", "start"), ("50", "awaken"), ("99", "drm_state"), ("100", "resume")]
    assert [(r["split"], r["step"]) for r in read_csv(tmp_path / "picks.csv")[1]] == \
        [("train", "99"), ("train", "100"), ("eval", "100")]
    out = capsys.readouterr().out
    assert "dormancy.csv: dropped 5 rows" in out and "events.csv: dropped 6 rows" in out
    assert "picks.csv: dropped 1 rows" in out


def test_incomplete_rows_are_dropped(tmp_path):
    write_csv(tmp_path / "dormancy.csv", dl.DORMANCY_COLUMNS, [drow(10, "train"), [11, "train"]],
              tail="20,train,regu")  # a short row and a line cut by a crash
    write_csv(tmp_path / "picks.csv", dl.PICK_COLUMNS, [["train", "x", 1, 1, "ripe", 1]])  # no step
    dl.trim_for_resume(tmp_path, 100)
    assert [r["step"] for r in read_csv(tmp_path / "dormancy.csv")[1]] == ["10"]
    assert (tmp_path / "dormancy.csv").read_bytes().endswith(b"\r\n")
    assert read_csv(tmp_path / "picks.csv")[1] == []
    (tmp_path / "events.csv").write_bytes(b"step,ev")  # a header cut by a crash: the file becomes empty
    dl.trim_for_resume(tmp_path, 100)
    assert (tmp_path / "events.csv").read_bytes() == b""


def test_a_header_mismatch_stops_the_resume(tmp_path):
    (tmp_path / "events.csv").write_text("step,event,value\n1,start,2\n")
    with pytest.raises(SystemExit, match="move it away"):
        dl.trim_for_resume(tmp_path, 0)
    assert (tmp_path / "events.csv").read_text() == "step,event,value\n1,start,2\n"
    (tmp_path / "events.csv").write_text("something else")
    with pytest.raises(SystemExit, match="move it away"):
        dl.trim_for_resume(tmp_path, 0)


def test_nothing_is_rewritten_when_nothing_is_dropped(tmp_path, monkeypatch):
    write_csv(tmp_path / "dormancy.csv", dl.DORMANCY_COLUMNS, [drow(99, "probe"), drow(100, "train")])
    write_csv(tmp_path / "events.csv", dl.EVENT_COLUMNS, [[0, "start", "", "", "no probe: x"]])

    def _no_rewrite(*args, **kwargs):
        raise AssertionError("rewritten")

    monkeypatch.setattr(dl, "_rewrite", _no_rewrite)
    dl.trim_for_resume(tmp_path, 100)
    old_run = tmp_path / "old_run"  # no files at all: nothing is created
    old_run.mkdir()
    dl.trim_for_resume(old_run, 5)
    assert list(old_run.iterdir()) == []


@pytest.mark.skipif(os.name != "nt", reason="Windows share modes")
def test_a_file_open_in_excel_stops_the_trim_with_a_clear_message(tmp_path):
    write_csv(tmp_path / "events.csv", dl.EVENT_COLUMNS, [[0, "start", "", "", ""], [200, "perturb", 0.2, 0.3, ""]])
    with excel_lock(tmp_path / "events.csv"):
        with pytest.raises(SystemExit, match=r"close .*events\.csv \(Excel\?\) and resume again"):
            dl.trim_for_resume(tmp_path, 100)
    assert len(read_csv(tmp_path / "events.csv")[1]) == 2  # untouched
    assert not (tmp_path / "events.csv.tmp").exists()


# ============================================================
# Schedule, means, picks (pure helpers)
# ============================================================

def test_the_after_perturbation_window_is_50_dense_and_17_tail_measurements():
    points = dl.after_perturb_points(10, 500, 250, 5_000)
    assert len(points) == 67 and points[:50] == tuple(range(10, 501, 10))
    assert points[50:] == tuple(range(750, 4_751, 250)) and points[-1] == 4_750 and 5_000 not in points
    assert dl.after_perturb_points(10, 500, 0, 5_000) == tuple(range(10, 501, 10))  # tail 0: the agreed schedule
    assert dl.after_perturb_points(10, 50, 25, 200) == (10, 20, 30, 40, 50, 75, 100, 125, 150, 175)  # smoke
    assert dl.after_perturb_points(20, 10, 0, 0) == ()


def test_next_probe_steps():
    assert dl.next_probe_step(4_000, 10_000) == 10_000 and dl.next_probe_step(20_000, 10_000) == 30_000
    after = [dl.next_probe_after_resume(r, 4_000, 10_000) for r in (0, 3_000, 4_000, 4_002, 20_000, 20_002,
                                                                       1_234_567)]
    # up to the first update as a new run; after it the probe at R itself is measured again
    assert after == [4_000, 4_000, 4_000, 10_000, 20_000, 30_000, 1_240_000]


def test_the_thresholds_are_the_grid_plus_the_runs_own():
    assert dl.dormancy_taus(GRID, 0.025) == GRID
    assert dl.dormancy_taus([0.1, 0.01], 0.03) == (0.01, 0.03, 0.1)


def measured(ratios, network="actor", part="trunk", layer="trunk", units=100):
    return [{"network": network, "part": part, "layer": layer, "tau": tau, "dormant_ratio": r, "n_units": units}
            for tau, r in ratios]


def test_episode_means_average_each_key_over_the_episodes_measurements():
    means = dl.EpisodeMeans()
    assert means.rows(100) == []  # no measurement (a seed-phase episode): no rows
    means.add(measured([(0.025, 0.1), (0.1, 0.3)]) + measured([(0.025, 0.5)], part="all", layer="all"))
    means.add(measured([(0.025, 0.2), (0.1, 0.4)]) + measured([(0.025, math.nan)], part="all", layer="all"))
    rows = {(r["part"], r["tau"]): r for r in means.rows(2_000)}
    assert rows["trunk", 0.025] == {"step": 2_000, "source": "train", "phase": "regular", "since_perturb": None,
                                    "n": 2, "network": "actor", "part": "trunk", "layer": "trunk", "tau": 0.025,
                                    "dormant_ratio": (0.0 + 0.1 + 0.2) / 2, "n_units": 100}
    assert rows["trunk", 0.1]["dormant_ratio"] == (0.0 + 0.3 + 0.4) / 2
    assert math.isnan(rows["all", 0.025]["dormant_ratio"])  # a NaN measurement stays visible


def test_picks_one_row_per_unit_of_increase():
    picks = dl.Picks()
    picks.start({})  # the reset info: a missing counter counts 0
    infos = [{}, {"ripe_fruits_picked": 1}, {"ripe_fruits_picked": 1, "unripe_fruits_picked": 1},
             {"ripe_fruits_picked": 3, "unripe_fruits_picked": 1}, {"ripe_fruits_picked": 2.0}]
    for t, info in enumerate(infos, 1):
        picks.step(info, 100 + t, t)
    assert picks.take("train", 4) == [
        {"split": "train", "episode": 4, "step": 102, "t": 2, "kind": "ripe", "count": 1},
        {"split": "train", "episode": 4, "step": 103, "t": 3, "kind": "unripe", "count": 1},
        {"split": "train", "episode": 4, "step": 104, "t": 4, "kind": "ripe", "count": 3},
        {"split": "train", "episode": 4, "step": 104, "t": 4, "kind": "ripe", "count": 3}]
    assert picks.take("train", 4) == []  # taken once
    picks.start({"ripe_fruits_picked": 2})  # counted from the reset info
    picks.step({"ripe_fruits_picked": 3}, 7, 1)
    assert [(r["kind"], r["count"]) for r in picks.take("eval", 0)] == [("ripe", 3)]


def test_first_nan_prefers_a_layer_row():
    rows = measured([(0.025, math.nan)], part="all", layer="all") + measured([(0.025, 0.1)]) + \
        measured([(0.025, math.nan)], part="policy", layer="policy.0")
    assert dl.first_nan(rows)["layer"] == "policy.0"
    assert dl.first_nan(measured([(0.025, 0.1)])) is None


# ============================================================
# End to end: Workspace runs on a fake environment
# ============================================================

class FakeEnv:
    """A tiny deterministic stand-in for train_env.make_train_env (no MuJoCo): two 84x84 wrist cameras,
    the 18-d state, Box(5) actions and the pick counters in info. Every episode picks a ripe fruit at
    t=3, an unripe one at t=5 and two ripe ones at t=7. The observations and rewards follow the
    actions, so the trajectory depends on the policy's noise; its own generator, never the global ones."""

    PICKS = {3: (1, 0), 5: (0, 1), 7: (2, 0)}

    def __init__(self, env_cfg):
        self.cameras, self.limit = tuple(env_cfg.cameras), env_cfg.episode_limit
        image = gym.spaces.Box(0, 255, (84, 84, 3), np.uint8)
        self.observation_space = gym.spaces.Dict({
            "images": gym.spaces.Dict({c: image for c in self.cameras}),
            "state": gym.spaces.Box(-np.inf, np.inf, (18,), np.float32)})
        self.action_space = gym.spaces.Box(-1.0, 1.0, (5,), np.float32)
        self.unwrapped = self
        self.fail_at = None  # (reset seed, t): KeyboardInterrupt there, as Ctrl+C
        self._seed = self.t = self.ripe = self.unripe = 0
        self._a = 0.0

    def _obs(self):
        rng = np.random.default_rng([self._seed, self.t])
        return {"images": {c: rng.integers(0, 256, (84, 84, 3), dtype=np.uint8) for c in self.cameras},
                "state": (rng.standard_normal(18) + self._a).astype(np.float32)}

    def reset(self, seed=None):
        self._seed, self.t, self.ripe, self.unripe, self._a = int(seed or 0), 0, 0, 0, 0.0
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        if self.fail_at == (self._seed, self.t):
            raise KeyboardInterrupt
        self._a = float(np.sum(action))
        ripe, unripe = self.PICKS.get(self.t, (0, 0))
        self.ripe, self.unripe = self.ripe + ripe, self.unripe + unripe
        info = {"ripe_fruits_picked": self.ripe, "unripe_fruits_picked": self.unripe, "success": False}
        return self._obs(), self._a, False, self.t >= self.limit, info

    def close(self):
        pass


class FakeReplay:
    """The replay stream of the updates: deterministic, from its own generator (never the global RNG,
    which the real loader's worker seed comes from)."""

    def __init__(self, seed, batch, channels):
        self.rng, self.batch, self.channels = np.random.default_rng(seed), batch, channels

    def __iter__(self):
        return self

    def __next__(self):
        r, b, c = self.rng, self.batch, self.channels
        return (r.integers(0, 256, (b, c, 84, 84), dtype=np.uint8), r.uniform(-1, 1, (b, 5)).astype(np.float32),
                r.standard_normal((b, 1)).astype(np.float32), np.full((b, 1), 0.99, np.float32),
                r.integers(0, 256, (b, c, 84, 84), dtype=np.uint8), r.standard_normal((b, 18)).astype(np.float32),
                r.standard_normal((b, 18)).astype(np.float32))


# 10-step episodes, updates every 2 steps from step 20, perturbations at 40 and 80, regular probes at 20,
# 40 and 80 (with the perturbations' pre/post measurements) and at the end, evaluations at 30, 60, 90
SMALL = dict(device="cpu", use_tb=False, use_bf16=False, video_every_evals=0, feature_dim=8, hidden_dim=16,
             batch_size=8, episode_limit=10, num_seed_frames=20, num_expl_steps=20, num_train_frames=100,
             eval_every_frames=30, num_eval_episodes=2, save_every_frames=20, dormant_perturb_interval=40,
             no_perturb_tail_frames=10, replay_buffer_size=200, dormant_log_every=5, dormancy_every_updates=3,
             probe_every_frames=40, perturb_dense_every=2, perturb_dense_updates=6, perturb_tail_every=3,
             perturb_tail_updates=13)


def small_cfg(trainer, **overrides):
    cfg = trainer.Config(**{**SMALL, **overrides})
    cfg.finalize()
    cfg.validate()
    return cfg


@pytest.fixture()
def build(trainer, monkeypatch):
    monkeypatch.setattr(trainer, "make_train_env", FakeEnv)
    monkeypatch.setattr(trainer, "environment_fingerprint", lambda env: {"fake_env": True})
    monkeypatch.setattr(trainer.Workspace, "check_rendering", lambda self: None)

    def _build(cfg, run_dir, probe=None, probe_note=None, replay_seed=0):
        run_dir.mkdir(parents=True, exist_ok=True)
        ws = trainer.Workspace(cfg, run_dir, probe=probe, probe_note=probe_note)
        ws.live._key_source = lambda: ()
        ws._replay_iter = FakeReplay(replay_seed, cfg.batch_size, 3 * len(cfg.cameras))
        return ws

    return _build


def train_run(build, cfg, run_dir, load=False, **kwargs):
    """One process of a run: (workspace, the global RNG states right after training)."""
    ws = build(cfg, run_dir, **kwargs)
    try:
        if load:
            ws.load()
        ws.train()
        rng = (torch.get_rng_state(), np.random.get_state(), random.getstate())
    finally:
        ws.close()
    return ws, rng


def agent_state(agent) -> dict:
    from student_rl import checkpointing

    return {name: getattr(agent, name).state_dict() for name in checkpointing.NETS + checkpointing.OPTS}


def assert_identical(a, b, path="state"):
    """Bit for bit (NaN included)."""
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape, path
        assert a.detach().cpu().contiguous().numpy().tobytes() == b.detach().cpu().contiguous().numpy().tobytes(), path
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b), path
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            assert_identical(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            assert_identical(x, y, f"{path}[{i}]")
    else:
        assert a == b or (a != a and b != b), path


def untimed(path) -> tuple:
    columns, rows = read_csv(path)
    return columns, [{k: v for k, v in r.items() if k not in TIMING} for r in rows]


def expected_probe_measurements(cfg, start=0, next_probe=None) -> list:
    """(step, phase, since_perturb) of every probe measurement of a process, by the design's rules."""
    points = dl.after_perturb_points(cfg.perturb_dense_every, cfg.perturb_dense_updates, cfg.perturb_tail_every,
                                     cfg.perturb_tail_updates)
    next_probe = cfg.num_seed_frames if next_probe is None else next_probe
    stop, since, out = cfg.num_train_frames - cfg.no_perturb_tail_frames, None, []
    for step in range(max(start, cfg.num_seed_frames), cfg.num_train_frames):
        if step % cfg.update_every_steps:
            continue
        if step >= next_probe:  # before the update
            out.append((step, "regular", ""))
            next_probe = (step // cfg.probe_every_frames + 1) * cfg.probe_every_frames
        if step > 0 and step % cfg.dormant_perturb_interval == 0 and step < stop:
            out += [(step, "pre_perturb", ""), (step, "post_perturb", "0")]
            since = 1
        elif since is not None:
            since += 1
        if since in points:
            out.append((step, "after_perturb", str(since)))
        if since is not None and since >= points[-1]:
            since = None
    return out + [(cfg.num_train_frames, "regular", "")]


def measurements(rows) -> list:
    """The distinct (step, phase, since_perturb) of probe rows, in file order."""
    seen = []
    for r in rows:
        key = (int(r["step"]), r["phase"], r["since_perturb"])
        if r["source"] == "probe" and (not seen or seen[-1] != key):
            seen.append(key)
    return seen


def design_rows(f, h, cams=2, shared=True, target=True, action=5) -> dict:
    """(network, part, layer) -> n_units of every row that design v2 (section 1) lists, written out
    independently of dormancy_diag's own plan: feature_dim f, hidden_dim h; target=False for the
    training source (no critic_target)."""
    out = {}
    for part in [f"cam{v}" for v in range(cams)] + (["joint"] if shared and cams >= 2 else []):
        out.update({("encoder", part, f"conv{i}"): 32 for i in range(1, 5)})
        out["encoder", part, "all"] = 128
    out["encoder", "all", "all"] = 128 if shared else 128 * cams  # physical channels
    body = {"trunk": {"trunk": f}, "state_mlp": {"state_mlp.0": h, "state_mlp.1": f},
            "fusion": {"fusion.0": h, "fusion.1": f}}
    q_heads = {"q1": {"q1.0": h, "q1.1": h}, "q2": {"q2.0": h, "q2.1": h}}
    heads = {"actor": {"policy": {"policy.0": h, "policy.1": h}}, "critic": q_heads,
             **({"critic_target": q_heads} if target else {}), "value": {"v": {"v.0": h, "v.1": h}}}
    for net, head in heads.items():
        parts = {**body, **head}
        for part, layers in parts.items():
            out.update({(net, part, layer): n for layer, n in layers.items()})
            out[net, part, "all"] = sum(layers.values())
        out[net, "all", "all"] = sum(sum(layers.values()) for layers in parts.values())  # no overlapping parts
    out["actor", "drm_control", "all"] = f + (h + f) + (h + f) + 2 * h + action  # every Linear, the output's too
    for net in ("critic", "critic_target") if target else ("critic",):
        for q in ("q1", "q2"):
            out[net, f"{q}_path", "all"] = f + (h + f) + (h + f) + 2 * h
    return out


def check_measurement_rows(rows, by, expected, taus) -> dict:
    """Every measurement (the rows grouped by the columns `by`) has exactly the rows `expected`
    ((network, part, layer) -> n_units) at every tau, once each. Returns the groups."""
    want = {(net, part, layer, repr(float(tau))): str(n) for (net, part, layer), n in expected.items() for tau in taus}
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in by), []).append(r)
    assert groups
    for key, group in groups.items():
        got = {(r["network"], r["part"], r["layer"], r["tau"]): r["n_units"] for r in group}
        assert len(got) == len(group) and got == want, key
    return groups


def test_training_is_bit_identical_with_the_diagnostics_on_or_off(trainer, build, tmp_path):
    # the probe as main() gives it to a new run: written by student_rl.probe, copied into the run directory
    # and loaded from the copy (12 samples in chunks of batch_size 8: chunk < N)
    source = tmp_path / "probes" / "test.npz"
    sha = probe_tool.save_probe(make_probe(n=12), source)
    (tmp_path / "on").mkdir()
    probe = trainer._copy_probe(source, tmp_path / "on", sha)
    note = f"probes/test.npz sha256 {sha[:12]}"
    on_cfg = small_cfg(trainer, probe_path="probes/test.npz", probe_sha256=sha)
    off_cfg = small_cfg(trainer, dormancy_diagnostics=False, probe_path="", probe_sha256="")
    on, on_rng = train_run(build, on_cfg, tmp_path / "on", probe=probe, probe_note=note)
    off, off_rng = train_run(build, off_cfg, tmp_path / "off")

    assert_identical(agent_state(on.agent), agent_state(off.agent))
    assert (on.agent.dormant_ratio, on.agent.awaken_step) == (off.agent.dormant_ratio, off.agent.awaken_step)
    assert_identical(on_rng, off_rng, "global RNG states")  # no diagnostics code drew a random number
    for name in ("train.csv", "eval.csv"):  # same columns, same values (timing excluded)
        assert untimed(tmp_path / "on" / name) == untimed(tmp_path / "off" / name), name
    assert len(read_csv(tmp_path / "on" / "train.csv")[1]) == 10
    new_files = {"dormancy.csv", "events.csv", "picks.csv", "probe.npz"}
    assert not new_files & {p.name for p in (tmp_path / "off").iterdir()}  # diagnostics off: none of them
    assert on.diag is not None and off.diag is None and off.agent.diag_fn is None

    # ---- dormancy.csv
    columns, rows = read_csv(tmp_path / "on" / "dormancy.csv")
    assert columns == list(dl.DORMANCY_COLUMNS)
    keys = [tuple(r[k] for k in ROW_KEY) for r in rows]
    assert len(keys) == len(set(keys))
    taus = {r["tau"] for r in rows}
    assert taus == {repr(t) for t in GRID}
    # the probe: the regular, perturbation and window measurements of the design, every network
    assert measurements(rows) == expected_probe_measurements(on_cfg)
    probe_rows = [r for r in rows if r["source"] == "probe"]
    assert {r["network"] for r in probe_rows} == {"encoder", "actor", "critic", "critic_target", "value"}
    assert {r["n"] for r in probe_rows} == {"1"}
    # every measurement: exactly the design's rows and unit counts (shared encoder, 2 cameras: 75 per tau,
    # joint, drm_control, q1_path/q2_path included), at every tau
    assert len(design_rows(8, 16)) == 75 and len(design_rows(8, 16, target=False)) == 58
    check_measurement_rows(probe_rows, ("step", "phase", "since_perturb"), design_rows(8, 16), GRID)
    # the training batches: one row set per episode end with an update, n = measurements in the episode
    train = [r for r in rows if r["source"] == "train"]
    assert {r["phase"] for r in train} == {"regular"} and {r["since_perturb"] for r in train} == {""}
    assert {r["network"] for r in train} == {"encoder", "actor", "critic", "value"}
    check_measurement_rows(train, ("step",), design_rows(8, 16, target=False), GRID)
    measured_at = [s for k, s in enumerate(range(20, 100, 2)) if k % on_cfg.dormancy_every_updates == 0]
    expected_n = {end: sum(end - 10 <= s < end for s in measured_at) for end in range(10, 101, 10)}
    assert {int(r["step"]): int(r["n"]) for r in train} == {e: n for e, n in expected_n.items() if n}
    assert min(int(r["step"]) for r in train) == 30  # the seed-phase episodes (10, 20) have no rows
    assert all(sum(r["step"] == s for r in train) == 58 * len(GRID) for s in {r["step"] for r in train})
    for r in train:  # a mean of n ratios k / n_units
        total = float(r["dormant_ratio"]) * int(r["n_units"]) * int(r["n"])
        assert abs(total - round(total)) < 1e-6, r
    drm = [r for r in rows if r["part"] == "drm_control"]
    assert {r["layer"] for r in drm} == {"all"} and {r["network"] for r in drm} == {"actor"}

    # ---- events.csv
    columns, events = read_csv(tmp_path / "on" / "events.csv")
    assert columns == list(dl.EVENT_COLUMNS)
    assert [(e["step"], e["value"], e["note"]) for e in events if e["event"] == "start"] == [("0", "12", note)]
    perturb = [e for e in events if e["event"] == "perturb"]
    assert [e["step"] for e in perturb] == ["40", "80"]
    assert all(0.2 <= float(e["value"]) <= 0.9 and 0 <= float(e["aux"]) <= 1 for e in perturb)
    awaken = [e for e in events if e["event"] == "awaken"]
    assert [int(e["step"]) for e in awaken] == ([on.agent.awaken_step] if on.agent.awaken_step is not None else [])
    states = [e for e in events if e["event"] == "drm_state"]
    assert [int(e["step"]) for e in states] == sorted({s for s, _, _ in expected_probe_measurements(on_cfg)})
    assert float(states[0]["value"]) == 1.0  # the first probe comes before any update: DrM's initial beta
    for e in perturb:  # alpha = DrM's factor of beta; beta = that step's drm_state (both: the previous update's)
        beta = float(e["aux"])
        assert float(e["value"]) == min(max(on_cfg.min_perturb_factor, 1 - on_cfg.perturb_rate * beta),
                                        on_cfg.max_perturb_factor)
        assert [s["value"] for s in states if s["step"] == e["step"]] == [e["aux"]]
    assert all(float(e["aux"]) < on_cfg.target_dormant_ratio for e in awaken)  # the ratio that triggered it
    assert not [e for e in events if e["event"] in ("diag_error", "diag_nan", "resume")]

    # ---- picks.csv
    columns, picks = read_csv(tmp_path / "on" / "picks.csv")
    assert columns == list(dl.PICK_COLUMNS)
    episodes = {r["frame"]: r["episode"] for r in read_csv(tmp_path / "on" / "train.csv")[1]}
    pattern = [("3", "ripe", "1"), ("5", "unripe", "1"), ("7", "ripe", "3"), ("7", "ripe", "3")]
    train_picks = [r for r in picks if r["split"] == "train"]
    for end in range(10, 101, 10):  # every episode, the seed phase included
        mine = [r for r in train_picks if 0 < int(r["step"]) - (end - 10) <= 10]
        assert [(r["t"], r["kind"], r["count"]) for r in mine] == pattern, end
        assert {int(r["step"]) - int(r["t"]) for r in mine} == {end - 10}  # step - t = the episode's start
        assert {r["episode"] for r in mine} == {str(int(float(episodes[str(end)])))}
    eval_steps = [r["frame"] for r in read_csv(tmp_path / "on" / "eval.csv")[1]]
    assert eval_steps == ["30", "60", "90", "100"]
    for step in eval_steps:
        for episode in ("0", "1"):  # 0-based index of the evaluation episode
            mine = [r for r in picks if r["split"] == "eval" and r["step"] == step and r["episode"] == episode]
            assert [(r["t"], r["kind"], r["count"]) for r in mine] == pattern, (step, episode)


def test_the_runs_own_tau_joins_the_grid_and_drm_control_is_train_csvs_actor_ratio(trainer, build, tmp_path):
    """A run tau outside the grid (0.03) is scored too, in both sources. With a training measurement at
    every update, the training rows' drm_control at that tau is train.csv's actor_dormant_ratio exactly:
    both are the episode's mean of DrM's beta, the ratio that drives the run."""
    cfg = small_cfg(trainer, dormant_threshold=0.03, dormancy_every_updates=1)
    train_run(build, cfg, tmp_path / "run", probe=make_probe(n=12))
    taus = (0.01, 0.025, 0.03, 0.05, 0.1)
    _, rows = read_csv(tmp_path / "run" / "dormancy.csv")
    check_measurement_rows([r for r in rows if r["source"] == "probe"], ("step", "phase", "since_perturb"),
                           design_rows(8, 16), taus)
    train = check_measurement_rows([r for r in rows if r["source"] == "train"], ("step",),
                                   design_rows(8, 16, target=False), taus)
    actor = {r["frame"]: r["actor_dormant_ratio"] for r in read_csv(tmp_path / "run" / "train.csv")[1]}
    assert sorted(int(step) for step, in train) == [int(f) for f, v in actor.items() if v != "nan"] == \
        list(range(30, 101, 10))  # every episode with updates
    for (step,), group in train.items():
        (drm,) = [r for r in group if (r["part"], r["tau"]) == ("drm_control", "0.03")]
        assert int(drm["n"]) == 5  # all 5 updates of the episode
        assert float(drm["dormant_ratio"]) == float(actor[step]), step


def test_the_regular_probe_comes_before_the_update_and_since_perturb_counts_gradient_updates(
        trainer, build, tmp_path, monkeypatch):
    real = trainer._dormancy_diag()
    probe_calls, train_calls, betas = [], [], []

    class Recording:
        """The real measurements, recording when they run (gradient updates applied so far)."""

        def measure(self, agent, *args, **kwargs):  # called inside update(), after DrM's own ratio
            rows = real.measure(agent, *args, **kwargs)
            train_calls.append((agent._num_updates, rows))
            betas.append(agent.dormant_ratio)
            return rows

        def measure_probe(self, agent, *args, **kwargs):
            probe_calls.append(agent._num_updates)
            return real.measure_probe(agent, *args, **kwargs)

    monkeypatch.setattr(trainer, "_dormancy_diag", Recording)
    cfg = small_cfg(trainer)
    train_run(build, cfg, tmp_path / "run", probe=make_probe(n=12))
    _, rows = read_csv(tmp_path / "run" / "dormancy.csv")
    done = [((step - 20) // 2, phase, since) for step, phase, since in measurements(rows)]  # updates before step
    assert len(done) == len(probe_calls)
    perturbed_after = {}  # perturbation step's update count -> the window's measurements
    for (before, phase, since), at_call in zip(done, probe_calls):
        if phase in ("regular", "pre_perturb", "post_perturb") and before < 40:
            assert at_call == before, (phase, before)  # before the update of its step
        if phase == "pre_perturb":
            perturb_index = before
        if phase == "after_perturb":  # after the update of its step: since = updates since the perturbing one
            assert at_call == before + 1 and at_call - perturb_index == int(since), (before, since)
            perturbed_after.setdefault(perturb_index, []).append(int(since))
    assert probe_calls[-1] == 40  # the final probe: after the last of the 40 updates
    assert perturbed_after == {10: [2, 4, 6, 9, 12], 30: [2, 4, 6, 9]}  # the second window is cut by the end
    # the trainer scores the run's own tau: there drm_control is DrM's beta of the same update, exactly
    for (_, one), beta in zip(train_calls, betas):
        (drm,) = [r for r in one if r["part"] == "drm_control" and r["tau"] == cfg.dormant_threshold]
        assert drm["dormant_ratio"] == beta
    assert len(betas) == 14
    # per-episode means: each row is the mean of that episode's measurements, in their order
    train = {(int(r["step"]), r["network"], r["part"], r["layer"], float(r["tau"])): r
             for r in rows if r["source"] == "train"}
    for end in range(30, 101, 10):
        mine = [rows_ for k, rows_ in train_calls if end - 10 <= 20 + 2 * k < end]
        for r in mine[0]:
            key = (end, r["network"], r["part"], r["layer"], r["tau"])
            total = 0.0
            for one in mine:
                total += next(x["dormant_ratio"] for x in one if (x["network"], x["part"], x["layer"], x["tau"])
                              == key[1:])
            assert float(train[key]["dormant_ratio"]) == total / len(mine) and int(train[key]["n"]) == len(mine)


def test_a_resume_trims_and_continues_without_duplicate_rows(trainer, build, tmp_path, monkeypatch):
    original = trainer.checkpointing.save_checkpoint

    def keep_every_checkpoint(path, **kwargs):
        original(path, **kwargs)
        if Path(path).name == "checkpoint.pt":
            shutil.copyfile(path, Path(path).with_name(f"checkpoint_{kwargs['step']}.pt"))

    monkeypatch.setattr(trainer.checkpointing, "save_checkpoint", keep_every_checkpoint)
    run = tmp_path / "run"
    run.mkdir()
    sha = probe_tool.save_probe(make_probe(n=12), run / "probe.npz")  # the run's copy, as main() makes it
    cfg = small_cfg(trainer, probe_path="probes/elsewhere.npz", probe_sha256=sha)
    train_run(build, cfg, run, probe=probe_tool.load_probe(run / "probe.npz")[0], probe_note="start note")
    first_awaken = [e for e in read_csv(run / "events.csv")[1] if e["event"] == "awaken"]

    # a crash after the checkpoint at step 40 (a regular probe and a perturbation step): the files hold
    # the rows logged up to 100; resume from 40 to 105 as main() does
    shutil.copyfile(run / "checkpoint_40.pt", run / "checkpoint.pt")
    ckpt = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    resumed = trainer.Config.from_dict(ckpt["meta"]["cfg"])
    resumed.num_train_frames = 105
    resumed.finalize()
    resumed.validate()
    for name in ("train.csv", "eval.csv"):
        trainer._trim_csv(run / name, 40)
    dl.trim_for_resume(run, 40)
    kept = read_csv(run / "dormancy.csv")[1]
    assert max(int(r["step"]) for r in kept if r["source"] == "probe") < 40
    assert max(int(r["step"]) for r in kept if r["source"] == "train") == 40
    probe, note = trainer._probe_for_resume(resumed, run)
    assert note == f"probes/elsewhere.npz sha256 {sha[:12]}"
    ws, _ = train_run(build, resumed, run, load=True, probe=probe, probe_note=note, replay_seed=40)
    assert ws.global_step == 105

    _, rows = read_csv(run / "dormancy.csv")
    keys = [tuple(r[k] for k in ROW_KEY) for r in rows]
    assert len(keys) == len(set(keys))
    expected = [m for m in expected_probe_measurements(cfg) if m[0] < 40] + \
        expected_probe_measurements(resumed, start=40, next_probe=40)  # the probe at 40 is measured again
    assert measurements(rows) == expected
    train_steps = sorted({int(r["step"]) for r in rows if r["source"] == "train"})
    assert train_steps == list(range(30, 101, 10))  # the episode cut at 105 writes nothing
    _, events = read_csv(run / "events.csv")
    counts = {}
    for e in events:
        counts[e["event"], e["step"]] = counts.get((e["event"], e["step"]), 0) + 1
    assert counts["start", "0"] == 1 and counts["resume", "40"] == 1
    assert counts["perturb", "40"] == 1 and counts["perturb", "80"] == 1
    assert [e for e in events if e["event"] == "awaken"] == first_awaken  # never a second awaken row
    assert [e["value"] for e in events if e["event"] == "resume"] == ["12"]
    assert all(v == 1 for k, v in counts.items() if k[0] == "drm_state")
    _, picks = read_csv(run / "picks.csv")
    # the last logged episode [90, 100) picked at 93, 95 and 97; the one cut at 105 (picks at 103, 105) wrote nothing
    assert max(int(r["step"]) for r in picks if r["split"] == "train") == 97
    groups = {}
    for r in picks:
        groups.setdefault((r["split"], int(r["step"]) - int(r["t"]) if r["split"] == "train" else r["step"],
                           r["episode"]), []).append(r)
    assert all(len(g) == 4 for g in groups.values())  # every episode once
    assert sorted({r["step"] for r in picks if r["split"] == "eval"}, key=int) == ["30", "60", "90", "105"]


class _Flaky:
    """dormancy_diag with failures: `measure_fails` / `probe_fails` = the 1-based calls that raise;
    bad_rows: training measurements return a malformed row (fails in the trainer, not in the agent)."""

    def __init__(self, real, measure_fails=(), probe_fails=(), bad_rows=False):
        self.real, self.measure_fails, self.probe_fails, self.bad_rows = real, measure_fails, probe_fails, bad_rows
        self.calls = {"measure": 0, "measure_probe": 0}

    def measure(self, *args, **kwargs):
        self.calls["measure"] += 1
        if self.calls["measure"] in self.measure_fails:
            raise RuntimeError("measure failed on purpose")
        return [{"network": "actor"}] if self.bad_rows else self.real.measure(*args, **kwargs)

    def measure_probe(self, *args, **kwargs):
        self.calls["measure_probe"] += 1
        if self.calls["measure_probe"] in self.probe_fails:
            raise RuntimeError("probe failed on purpose")
        return self.real.measure_probe(*args, **kwargs)


@pytest.mark.parametrize("failures, expected_errors", [
    # inside agent.update(): the 3rd training measurement, and the 3rd probe = the pre hook at step 40
    (dict(measure_fails=(3,), probe_fails=(3,)), ["diag_fn: RuntimeError", "perturb_hook: RuntimeError"]),
    # in the trainer: the first (regular) probe, and malformed training rows
    (dict(probe_fails=(1,), bad_rows=True), ["probe: RuntimeError", "train: KeyError"]),
])
def test_failing_diagnostics_never_change_or_stop_training(trainer, build, tmp_path, monkeypatch, capsys,
                                                           failures, expected_errors):
    off, off_rng = train_run(build, small_cfg(trainer, dormancy_diagnostics=False), tmp_path / "off")
    flaky = _Flaky(trainer._dormancy_diag(), **failures)
    monkeypatch.setattr(trainer, "_dormancy_diag", lambda: flaky)
    on, on_rng = train_run(build, small_cfg(trainer), tmp_path / "on", probe=make_probe(n=12))
    assert on.global_step == 100
    assert_identical(agent_state(on.agent), agent_state(off.agent))
    assert_identical(on_rng, off_rng, "global RNG states")
    for name in ("train.csv", "eval.csv"):
        assert untimed(tmp_path / "on" / name) == untimed(tmp_path / "off" / name), name
    errors = [e for e in read_csv(tmp_path / "on" / "events.csv")[1] if e["event"] == "diag_error"]
    assert sorted(e["note"].split(":", 2)[0] + ":" + e["note"].split(":", 2)[1] for e in errors) == \
        sorted(expected_errors)
    assert on.agent.diag_fn is None and on.agent.perturb_hook is None  # both off for the rest of the process
    assert on.agent.diag_error is None or isinstance(on.agent.diag_error, str)
    out = capsys.readouterr().out
    assert out.count("warning: dormancy diagnostics") == 2
    probe_steps = {int(r["step"]) for r in read_csv(tmp_path / "on" / "dormancy.csv")[1] if r["source"] == "probe"}
    assert max(probe_steps, default=0) <= 40  # no probe measurement after a failure


def test_a_failing_event_tracker_also_ends_the_window_after_a_perturbation(trainer, build, tmp_path, capsys):
    ws = build(small_cfg(trainer), tmp_path / "run", probe=make_probe(n=12))
    perturb = ws.agent.perturb

    def perturb_without_factor(step):
        perturb(step)
        ws.agent.last_perturb = {"step": step}  # malformed: the trainer's perturb event fails

    ws.agent.perturb = perturb_without_factor
    try:
        ws.train()
    finally:
        ws.close()
    errors = [e["note"] for e in read_csv(tmp_path / "run" / "events.csv")[1] if e["event"] == "diag_error"]
    assert len(errors) == 1 and errors[0].startswith("events: KeyError")
    phases = [m[1] for m in measurements(read_csv(tmp_path / "run" / "dormancy.csv")[1])]
    assert "after_perturb" not in phases and phases.count("pre_perturb") == 2  # no runaway window measurements
    assert capsys.readouterr().out.count("warning: dormancy diagnostics") == 1


def test_a_nan_ratio_gives_one_event_and_one_warning(trainer, build, tmp_path, capsys):
    """A non-finite input to the real measurements (one probe sample's arm state): NaN rows for every
    layer it reaches, still written; one diag_nan event and one warning for the process; training goes on."""
    probe = make_probe(n=12)
    probe["observation_sensor"][3, 0] = np.nan
    ws, _ = train_run(build, small_cfg(trainer), tmp_path / "run", probe=probe)
    assert ws.global_step == 100
    nan = [e for e in read_csv(tmp_path / "run" / "events.csv")[1] if e["event"] == "diag_nan"]
    # the first probe (step 20, before the first update); value = the tau of the first NaN layer row
    assert [(e["step"], e["value"], e["note"]) for e in nan] == [("20", "0.01", "probe: actor/state_mlp/state_mlp.0")]
    assert capsys.readouterr().out.count("NaN dormant ratio") == 1
    ratios = {}
    for r in read_csv(tmp_path / "run" / "dormancy.csv")[1]:
        ratios.setdefault((r["source"], r["network"], r["part"], r["layer"]), set()).add(r["dormant_ratio"])
    for net in ("actor", "critic", "critic_target", "value"):  # the arm state's layers and the pooled rows
        assert ratios["probe", net, "state_mlp", "state_mlp.0"] == ratios["probe", net, "all", "all"] == {"nan"}
        assert "nan" not in ratios["probe", net, "trunk", "trunk"]  # the image path stays finite
    assert "nan" not in ratios["probe", "encoder", "all", "all"]
    assert "nan" not in ratios["probe", "actor", "drm_control", "all"]  # DrM's rule has no NaN case
    assert not [k for k, v in ratios.items() if k[0] == "train" and "nan" in v]  # the batches are finite


class _NaNLayer:
    """The real measurements, with one layer's training-batch ratio replaced by NaN (what a non-finite
    activation gives it): a fault injected into the real rows."""

    LAYER = ("actor", "policy", "policy.0")

    def __init__(self, real):
        self.real = real

    def measure(self, *args, **kwargs):
        return [dict(r, dormant_ratio=math.nan) if (r["network"], r["part"], r["layer"]) == self.LAYER else r
                for r in self.real.measure(*args, **kwargs)]

    def measure_probe(self, *args, **kwargs):
        return self.real.measure_probe(*args, **kwargs)


def test_a_nan_training_ratio_gives_the_event_and_stays_in_the_episode_means(trainer, build, tmp_path,
                                                                             monkeypatch, capsys):
    nan_layer = _NaNLayer(trainer._dormancy_diag())
    monkeypatch.setattr(trainer, "_dormancy_diag", lambda: nan_layer)
    train_run(build, small_cfg(trainer), tmp_path / "run", probe=make_probe(n=12))
    nan = [e for e in read_csv(tmp_path / "run" / "events.csv")[1] if e["event"] == "diag_nan"]
    assert [(e["step"], e["note"]) for e in nan] == [("20", "train: actor/policy/policy.0")]
    assert capsys.readouterr().out.count("NaN dormant ratio") == 1
    rows = read_csv(tmp_path / "run" / "dormancy.csv")[1]
    nan_rows = [(r["step"], r["source"], r["network"], r["part"], r["layer"]) for r in rows if r["dormant_ratio"] == "nan"]
    assert nan_rows == [(str(end), "train") + _NaNLayer.LAYER for end in range(30, 101, 10) for _ in GRID]


def test_an_interrupted_evaluation_and_an_unfinished_episode_write_no_picks(trainer, build, tmp_path):
    cfg = small_cfg(trainer, num_train_frames=95, probe_path="", probe_sha256="")
    ws = build(cfg, tmp_path / "ctrl_c")
    ws.env.env.fail_at = (cfg.eval_seed + 1, 4)  # Ctrl+C in the 2nd episode of the first evaluation (step 30)
    try:
        with pytest.raises(KeyboardInterrupt):
            ws.train()
    finally:
        ws.close()
    _, picks = read_csv(tmp_path / "ctrl_c" / "picks.csv")
    assert not [r for r in picks if r["split"] == "eval"] and not (tmp_path / "ctrl_c" / "eval.csv").exists()
    assert sorted({int(r["step"]) - int(r["t"]) for r in picks}) == [0, 10, 20]  # the three logged episodes

    train_run(build, cfg, tmp_path / "short")  # training ends at 95, in the middle of an episode
    _, picks = read_csv(tmp_path / "short" / "picks.csv")
    # the last logged episode [80, 90) picked at 83, 85 and 87; the one cut at 95 (picks at 93, 95) wrote nothing
    assert max(int(r["step"]) for r in picks if r["split"] == "train") == 87
    assert {r["step"] for r in picks if r["split"] == "eval"} == {"30", "60", "90", "95"}
    _, events = read_csv(tmp_path / "short" / "events.csv")
    assert [(e["step"], e["value"], e["note"]) for e in events if e["event"] == "start"] == [("0", "", "no probe")]


# ============================================================
# Failures, resumes and the data contract (after the review)
# ============================================================

def test_a_hook_and_a_training_measurement_failing_in_the_same_update_are_both_reported(
        trainer, build, tmp_path, monkeypatch, capsys):
    """dormancy_every_updates 5: the 3rd training measurement and the pre-perturbation probe (the 3rd probe)
    both run in the update at step 40, and both fail there. agent.diag_error keeps only the latest message
    (diag_fn's); the trainer still reports the hook's failure, with the hook's own message, first."""
    flaky = _Flaky(trainer._dormancy_diag(), measure_fails=(3,), probe_fails=(3,))
    monkeypatch.setattr(trainer, "_dormancy_diag", lambda: flaky)
    cfg = small_cfg(trainer, dormancy_every_updates=5, num_train_frames=60)  # perturbation at 40
    ws, _ = train_run(build, cfg, tmp_path / "run", probe=make_probe(n=12))
    assert ws.global_step == 60 and ws.agent.diag_error.startswith("diag_fn: ")  # the overwritten slot
    assert ws.agent.diag_fn is None and ws.agent.perturb_hook is None
    errors = [(e["step"], e["note"]) for e in read_csv(tmp_path / "run" / "events.csv")[1] if e["event"] == "diag_error"]
    assert errors == [("40", "perturb_hook: RuntimeError: probe failed on purpose"),
                      ("40", "diag_fn: RuntimeError: measure failed on purpose")]
    assert capsys.readouterr().out.count("warning: dormancy diagnostics") == 2
    probe_rows = [r for r in read_csv(tmp_path / "run" / "dormancy.csv")[1] if r["source"] == "probe"]
    assert max(int(r["step"]) for r in probe_rows) == 40 and {r["phase"] for r in probe_rows} == {"regular"}


def test_a_ctrl_c_checkpoint_after_the_awakening_update_keeps_its_awaken_row(trainer, build, tmp_path):
    """Ctrl+C in the environment step right after the update that awakened the agent: main() saves the
    checkpoint in the middle of that step R, so it holds awaken_step R. The resume trim drops the awaken row
    at R with the rest of the update at R, and the resumed process, already awake, writes it again from the
    checkpoint: once, with the step and ratio of the uninterrupted run."""
    cfg = small_cfg(trainer, target_dormant_ratio=0.5, num_train_frames=60)
    train_run(build, cfg, tmp_path / "ref", probe=make_probe(n=12))
    (ref,) = [(e["step"], e["aux"]) for e in read_csv(tmp_path / "ref" / "events.csv")[1] if e["event"] == "awaken"]
    R = int(ref[0])
    assert cfg.num_seed_frames < R < cfg.num_train_frames

    run = tmp_path / "run"
    ws = build(cfg, run, probe=make_probe(n=12))
    env_step = ws.env.env.step

    def ctrl_c_at_r(action):  # during the environment step of step R, after its update
        if ws.global_step == R:
            raise KeyboardInterrupt
        return env_step(action)

    ws.env.env.step = ctrl_c_at_r
    try:
        with pytest.raises(KeyboardInterrupt):
            ws.train()
        ws.save()  # main()'s Ctrl+C handler
    finally:
        ws.close()
    ckpt = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert (ckpt["step"], ckpt["awaken_step"]) == (R, R)
    for name in ("train.csv", "eval.csv"):  # main()'s resume trims
        trainer._trim_csv(run / name, R)
    dl.trim_for_resume(run, R)
    assert not [e for e in read_csv(run / "events.csv")[1] if e["event"] == "awaken"]
    ws, _ = train_run(build, cfg, run, load=True, probe=make_probe(n=12), replay_seed=R)
    assert ws.global_step == 60 and ws.agent.awaken_step == R
    assert [(e["step"], e["aux"]) for e in read_csv(run / "events.csv")[1] if e["event"] == "awaken"] == [ref]


def test_a_diagnostic_that_cannot_start_is_recorded_after_the_start_or_resume_row(trainer, build, tmp_path,
                                                                                  monkeypatch):
    """A failure while the Workspace sets the diagnostics up comes before load() restores the step: its
    diag_error row follows the process's start/resume row, at that row's step (never step 0 of a resumed run)."""
    cfg = small_cfg(trainer)

    def stop():
        raise _Stop

    def start_rows(run_dir):  # a new process up to its start-up rows
        ws = build(cfg, run_dir, probe=make_probe(n=12))
        try:
            ws._new_episode = stop  # train() stops right after them
            with pytest.raises(_Stop):
                ws.train()
        finally:
            ws.close()
        return [(e["step"], e["event"], e["note"]) for e in read_csv(run_dir / "events.csv")[1]]

    def cannot_move(*args):
        raise RuntimeError("simulated: no device")

    real_move = trainer._as_device_tensor
    monkeypatch.setattr(trainer, "_as_device_tensor", cannot_move)
    assert start_rows(tmp_path / "new") == [
        ("0", "start", "no probe: it could not be moved to cpu (RuntimeError: simulated: no device)"),
        ("0", "diag_error", "probe: RuntimeError: simulated: no device")]
    monkeypatch.setattr(trainer, "_as_device_tensor", real_move)

    run = tmp_path / "run"
    ws = build(cfg, run, probe=make_probe(n=12))
    ws.global_step = 40
    ws.save()  # a checkpoint at step 40 to resume from
    ws.close()

    def no_module():
        raise ImportError("simulated: no dormancy_diag")

    monkeypatch.setattr(trainer, "_dormancy_diag", no_module)
    ws = build(cfg, run, probe=make_probe(n=12))
    try:
        ws.load()
    finally:
        ws.close()
    assert [(e["step"], e["event"], e["note"]) for e in read_csv(run / "events.csv")[1]] == [
        ("40", "resume", "no probe: the diagnostics could not start (ImportError: simulated: no dormancy_diag)"),
        ("40", "diag_error", "setup: ImportError: simulated: no dormancy_diag")]


def test_without_the_probe_a_resumed_process_keeps_the_rows_measured_before_the_update_at_r(tmp_path):
    """redo_probe=False: the resumed process measures no probe, so the regular probe rows and the drm_state
    row at R (measured before any update at R, on the checkpoint's weights) are kept; the rest of R goes."""
    write_csv(tmp_path / "dormancy.csv", dl.DORMANCY_COLUMNS, [
        drow(99, "probe"), drow(100, "train"), drow(100, "probe"), drow(100, "probe", "pre_perturb"),
        drow(100, "probe", "post_perturb", 0), drow(102, "probe", "after_perturb", 2), drow(110, "probe"),
        drow(110, "train")])
    write_csv(tmp_path / "events.csv", dl.EVENT_COLUMNS, [
        [0, "start", 12, "", "p"], [100, "drm_state", 0.3, 0.4, ""], [100, "perturb", 0.4, 0.3, ""],
        [100, "awaken", "", 0.1, ""], [100, "diag_error", "", "", "x"], [110, "drm_state", 0.2, 0.3, ""]])
    dl.trim_for_resume(tmp_path, 100, redo_probe=False)
    assert [(r["step"], r["source"], r["phase"]) for r in read_csv(tmp_path / "dormancy.csv")[1]] == \
        [("99", "probe", "regular"), ("100", "train", "regular"), ("100", "probe", "regular")]
    assert [(e["step"], e["event"]) for e in read_csv(tmp_path / "events.csv")[1]] == [("0", "start"), ("100", "drm_state")]


def test_main_trims_the_diagnostics_files_on_resume(resume, trainer, tmp_path):
    """main() --resume trims dormancy/events/picks.csv to the checkpoint at R; without the run's probe it
    keeps the probe rows at R that the resumed process cannot measure again."""
    run_dir = tmp_path / "run"
    sha = write_probe(run_dir / "probe.npz")
    stored = dict(json.loads(json.dumps(trainer.Config().to_dict())), probe_path="probes/gone.npz", probe_sha256=sha)
    checkpoint(trainer, run_dir, stored, step=1000)

    def files():
        write_csv(run_dir / "dormancy.csv", dl.DORMANCY_COLUMNS, [
            drow(999, "probe"), drow(1000, "train"), drow(1000, "probe"), drow(1000, "probe", "pre_perturb"),
            drow(1001, "train")])
        write_csv(run_dir / "events.csv", dl.EVENT_COLUMNS, [
            [0, "start", 12, "", ""], [1000, "drm_state", 0.3, 0.4, ""], [1000, "perturb", 0.3, 0.2, ""]])
        write_csv(run_dir / "picks.csv", dl.PICK_COLUMNS, [["train", 1000, 1, 5, "ripe", 1],
                                                           ["train", 1001, 2, 1, "ripe", 1]])

    files()
    assert resume(run_dir)["probe"] is not None  # the run's copy: everything from the update at R on is redone
    assert [(r["step"], r["source"], r["phase"]) for r in read_csv(run_dir / "dormancy.csv")[1]] == \
        [("999", "probe", "regular"), ("1000", "train", "regular")]
    assert [e["event"] for e in read_csv(run_dir / "events.csv")[1]] == ["start"]
    assert [r["step"] for r in read_csv(run_dir / "picks.csv")[1]] == ["1000"]

    files()
    (run_dir / "probe.npz").unlink()  # no file with the run's sha256: this process measures no probe
    assert resume(run_dir)["probe"] is None
    assert [(r["step"], r["source"], r["phase"]) for r in read_csv(run_dir / "dormancy.csv")[1]] == \
        [("999", "probe", "regular"), ("1000", "train", "regular"), ("1000", "probe", "regular")]
    assert [(e["step"], e["event"]) for e in read_csv(run_dir / "events.csv")[1]] == [("0", "start"), ("1000", "drm_state")]
    assert [r["step"] for r in read_csv(run_dir / "picks.csv")[1]] == ["1000"]


def test_a_run_from_before_the_diagnostics_is_never_trimmed(resume, trainer, tmp_path):
    """Such a run never writes dormancy/events/picks.csv, so its resume leaves files of those names alone
    (e.g. written there by a plotting script), whatever their columns or rows."""
    old = json.loads(json.dumps(trainer.Config().to_dict()))
    for key in NEW_KEYS:
        del old[key]
    run_dir = tmp_path / "old_run"
    checkpoint(trainer, run_dir, old, step=1000)
    (run_dir / "events.csv").write_text("step,update,event,value,aux,note\n0,0,start,,,\n1000,500,perturb,0.3,0.2,\n")
    write_csv(run_dir / "picks.csv", dl.PICK_COLUMNS, [["train", 1000, 1, 5, "ripe", 1], ["train", 1001, 2, 1, "ripe", 1]])
    write_csv(run_dir / "dormancy.csv", dl.DORMANCY_COLUMNS, [drow(1000, "probe"), drow(1001, "train")])
    before = {name: (run_dir / name).read_bytes() for name in ("events.csv", "picks.csv", "dormancy.csv")}
    seen = resume(run_dir)
    assert seen["cfg"].dormancy_diagnostics is False
    assert {name: (run_dir / name).read_bytes() for name in before} == before


class _Recording:
    """The real measurements; measure_probe records its chunk and (beta, sigma) at the first call of each
    step, and advances a fake clock by 1 s per call when given one."""

    def __init__(self, real, clock=None):
        self.real, self.clock, self.ws = real, clock, None
        self.chunks, self.states = [], {}

    def measure(self, *args, **kwargs):
        return self.real.measure(*args, **kwargs)

    def measure_probe(self, agent, probe, taus, **kwargs):
        self.chunks.append(kwargs.get("chunk"))
        if self.ws is not None:
            step = self.ws.global_step
            self.states.setdefault(step, (float(agent.dormant_ratio), float(agent.stddev(step))))
        if self.clock is not None:
            self.clock.t += 1.0
        return self.real.measure_probe(agent, probe, taus, **kwargs)


def _recorded_run(trainer, build, tmp_path, monkeypatch, clock=None, **cfg):
    rec = _Recording(trainer._dormancy_diag(), clock)
    monkeypatch.setattr(trainer, "_dormancy_diag", lambda: rec)
    ws = build(small_cfg(trainer, **cfg), tmp_path / "run", probe=make_probe(n=12))
    rec.ws = ws
    try:
        ws.train()
    finally:
        ws.close()
    return ws, rec


def test_drm_state_rows_hold_beta_and_sigma_of_their_step(trainer, build, tmp_path, monkeypatch):
    _, rec = _recorded_run(trainer, build, tmp_path, monkeypatch, num_train_frames=60)  # perturbation at 40
    assert rec.chunks and set(rec.chunks) == {8}  # the probe in chunks of the batch size (< its 12 samples)
    states = [e for e in read_csv(tmp_path / "run" / "events.csv")[1] if e["event"] == "drm_state"]
    assert [int(e["step"]) for e in states] == sorted(rec.states)
    for e in states:
        assert (float(e["value"]), float(e["aux"])) == rec.states[int(e["step"])], e


class _Clock:
    def __init__(self):
        self.t = 0.0

    def perf_counter(self):
        self.t += 1e-6
        return self.t


def test_the_diagnostics_count_as_update_time_never_as_env_time(trainer, build, tmp_path, monkeypatch):
    """A fake clock in which every probe measurement takes 1 s: env_ms stays tiny in every episode (also in
    those with after_perturb measurements, made after the update) and update_ms carries them."""
    clock = _Clock()
    monkeypatch.setattr(trainer, "time", types.SimpleNamespace(perf_counter=clock.perf_counter))
    _recorded_run(trainer, build, tmp_path, monkeypatch, clock=clock, num_train_frames=70)  # window 42..62
    rows = read_csv(tmp_path / "run" / "train.csv")[1]
    assert all(float(r["env_ms"]) < 1.0 for r in rows), [r["env_ms"] for r in rows]
    assert max(float(r["update_ms"]) for r in rows if r["update_ms"] != "nan") > 100.0


def test_a_run_without_a_probe_still_writes_the_training_rows(trainer, build, tmp_path):
    """--probe none, --cameras wrist1 or a missing default probe: the diagnostics run without a probe."""
    train_run(build, small_cfg(trainer, probe_path="", probe_sha256="", num_train_frames=60), tmp_path / "run")
    _, rows = read_csv(tmp_path / "run" / "dormancy.csv")
    assert rows and {r["source"] for r in rows} == {"train"}
    check_measurement_rows(rows, ("step",), design_rows(8, 16, target=False), GRID)
    assert sorted({int(r["step"]) for r in rows}) == [30, 40, 50, 60]


# train.csv / eval.csv columns before the diagnostics existed (HEAD 42f4431), and ripe_fruits_picked_percent (since
# 2026-12-24), the reward-term columns (r_*) aside: the on/off comparison of the bit-identity test cannot see a
# column added to every run
TRAIN_COLUMNS = {"act_ms", "actor_dormant_ratio", "actor_ent", "actor_logprob", "actor_loss", "actor_std",
                 "awaken_step", "batch_reward", "buffer_size", "critic_dormant_ratio", "critic_loss", "critic_q1",
                 "critic_q2", "critic_target_q", "env_ms", "episode", "episode_length", "episode_reward", "fps",
                 "frame", "lambda", "predictor_dormant_ratio", "predictor_loss", "raw_episode_reward",
                 "ripe_fruits_picked", "ripe_fruits_picked_percent", "step", "success", "total_time",
                 "unripe_fruits_picked", "update_ms"}
EVAL_COLUMNS = ["episode", "episode_length", "episode_reward", "frame", "raw_episode_reward", "ripe_fruits_picked",
                "ripe_fruits_picked_percent", "step", "success_rate", "total_time", "unripe_fruits_picked"]


def test_train_and_eval_csv_keep_their_columns(trainer, build, tmp_path):
    train_run(build, small_cfg(trainer, num_train_frames=40), tmp_path / "run", probe=make_probe(n=12))
    columns = read_csv(tmp_path / "run" / "train.csv")[0]
    assert {c for c in columns if not c.startswith("r_")} == TRAIN_COLUMNS
    assert read_csv(tmp_path / "run" / "eval.csv")[0] == EVAL_COLUMNS


@pytest.mark.parametrize("more, score", [({}, [0.0, 3.0]), ({"score": "ripe picks first"}, [3.0, 0.0])])  # fixed, random scenes
def test_the_ripe_fruit_picked_in_percent(trainer, build, tmp_path, monkeypatch, more, score):
    """train.csv and eval.csv have it beside the picks, the captions show picked/present."""
    cfg = small_cfg(trainer, probe_path="", probe_sha256="", num_train_frames=40)

    training = iter([(1, 4), (2, 5), (0, 6), (5, 7)])  # ripe fruit picked, present: every training scene is another one

    class Scenes(FakeEnv):  # the two evaluation scenes: 3 of 3 and 3 of 11
        def reset(self, seed=None):
            picked, present = {cfg.eval_seed: (3, 3), cfg.eval_seed + 1: (3, 11)}.get(seed) or next(training)
            self.unwrapped = types.SimpleNamespace(ripe_ids=list(range(present)))  # as in the real one: not the wrapper itself
            self.PICKS = {3: (picked, 0), 5: (0, 1)}
            return super().reset(seed)

    monkeypatch.setattr(trainer, "make_train_env", Scenes)
    protocol = trainer.Workspace.eval_protocol
    monkeypatch.setattr(trainer.Workspace, "eval_protocol", lambda self: {**protocol(self), **more})
    ws, _ = train_run(build, cfg, tmp_path / "run")
    train, evals = (read_csv(tmp_path / "run" / f"{name}.csv")[1] for name in ("train", "eval"))
    assert [float(r["ripe_fruits_picked_percent"]) for r in train] == pytest.approx([25, 40, 0, 500 / 7])
    assert [float(r["ripe_fruits_picked_percent"]) for r in evals] == pytest.approx([600 / 14] * 2)  # not the mean of 100 and 27.3
    assert json.loads((tmp_path / "run" / "best.json").read_text())["score"][:2] == score  # picks per scene, not %
    info = {"ripe_fruits_picked": 2, "unripe_fruits_picked": 1}  # the last scene is the second evaluation scene
    assert ws._eval_caption(5, 0.5, info).endswith("| t 5 | reward 0.5 | ripe 2/11 | unripe 1")
    assert ws._train_caption({"steps": 5, "ret": 0.5}, info).endswith("| t 5 | reward 0.5 | ripe 2/11 | unripe 1")
    ws.env.env.unwrapped.ripe_ids = None  # not known: never an error (FakeEnv has no ripe_ids at all: every other test here)
    assert ws._ripe_present() == 0


def test_eval_episodes_csv_has_every_evaluation_episode(trainer, build, tmp_path, monkeypatch):
    class WithTerms(FakeEnv):
        def step(self, action):
            obs, reward, terminated, truncated, info = super().step(action)
            return obs, reward, terminated, truncated, {**info, "r_red": reward}

    monkeypatch.setattr(trainer, "make_train_env", WithTerms)
    cfg = small_cfg(trainer, probe_path="", probe_sha256="")
    ws = build(cfg, tmp_path / "run")
    ws.env.env.fail_at = (cfg.eval_seed + 1, 4)  # Ctrl+C in the 2nd episode of the first evaluation: no rows
    with pytest.raises(KeyboardInterrupt):
        ws.train()
    path = tmp_path / "run" / scene_log.EVAL_FILE
    assert not path.exists()
    ws.env.env.fail_at = None
    try:
        ws.evaluate()  # at step 30
        ws.global_step = 60
        ws.evaluate()
    finally:
        ws.close()
    columns, rows = read_csv(path)
    assert tuple(columns) == scene_log.EVAL_COLUMNS + ws.reward_terms
    assert [(r["frame"], r["episode"], r["seed"]) for r in rows] == [
        (str(step), str(i), str(cfg.eval_seed + i)) for step in (30, 60) for i in (0, 1)]
    assert {(r["success"], r["ripe_picked"], r["unripe_picked"], r["episode_length"]) for r in rows} == {("0", "3", "1", "10")}
    for r in rows:  # the term is the whole reward here
        assert float(r["r_red"]) == pytest.approx(float(r["raw_episode_reward"])) and float(r["r_dist"]) == 0.0
    for e in read_csv(tmp_path / "run" / "eval.csv")[1]:  # eval.csv holds the means of these rows
        own = [r for r in rows if r["frame"] == e["frame"].split(".")[0]]
        for name in ("episode_reward", "raw_episode_reward"):
            assert np.mean([float(r[name]) for r in own]) == pytest.approx(float(e[name]), rel=1e-5)
    trainer._trim_csv(path, 30)  # --resume from step 30
    assert [r["frame"] for r in read_csv(path)[1]] == ["30", "30"]


def test_the_plots_read_what_the_trainer_writes(trainer, build, tmp_path):
    """A run of the trainer itself, read by student_rl/plotting: a changed file or column would fail here."""
    pytest.importorskip("pandas")
    plots = pytest.importorskip("student_rl.plotting.runs")
    cfg = small_cfg(trainer, probe_path="probes/x.npz", probe_sha256="ab" * 32)
    folder = tmp_path / "run"
    ws, _ = train_run(build, cfg, folder, probe=make_probe(n=12))
    (folder / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    run = plots.Run(folder).load()
    assert run.kind == "fixed_x02_bush" and run.done and not run.no_dormancy and not run.notes
    assert run.n_blocks == 3 and len(run.train) == 10  # blocks of 40 steps, episodes of 10
    assert run.block("ripe").value.tolist() == [3.0, 3.0, 3.0] and run.at_least(3).value.tolist() == [100.0] * 3
    assert run.eval.step.tolist() == [30, 60, 90, 100] and len(run.eval_rows) == 8  # two episodes each
    assert run.evaluation("ripe").value.tolist() == [3.0, 3.0, 3.0] and run.first_pick() == 3
    assert run.steps_to_first_pick(0) == 3.0 and run.reward_part("touching").finished.all()
    rows = [r for r in read_csv(folder / "dormancy.csv")[1] if r["source"] == "probe" and r["phase"] == "regular"
            and (r["network"], r["part"], r["layer"], float(r["tau"])) == ("actor", "all", "all", 0.025)]
    for source in (plots.OWN, plots.SAME):
        assert run.measured(source).any() and run.dormancy("actor", "all", 0.025, source=source) is not None
    last = [100 * float(r["dormant_ratio"]) for r in rows if 80 < int(r["step"]) <= 100]
    assert run.dormancy("actor", "all", 0.025, source=plots.SAME).value[2] == pytest.approx(np.mean(last))
    assert set(run.jumps) == set(plots.JUMP_PARTS) and list(run.jumps["actor"].index) == [40, 80]
    assert run.alpha is not None and len(run.alpha) == 2 and run.inputs() == {}


def test_a_copy_that_differs_from_the_checked_probe_stops_the_start(new_run, trainer, monkeypatch):
    write_probe(new_run.here / "probes" / "probe_x02_bush_2cam.npz")
    other = new_run.here / "other.npz"
    write_probe(other, seed=5)
    monkeypatch.setattr(trainer, "shutil", types.SimpleNamespace(
        copyfile=lambda src, dst: Path(dst).write_bytes(other.read_bytes())))  # the file changed while copied
    with pytest.raises(SystemExit, match="cannot copy the probe"):
        trainer.main(["--tag", "changed"])
    assert run_dirs(new_run.runs) == []


def test_ctrl_c_inside_a_probe_measurement_stops_training(trainer, build, tmp_path, monkeypatch):
    """The trainer's guards catch Exception only: a Ctrl+C during a (long, on a GPU) probe measurement
    stops training, so main() saves the checkpoint."""
    real = trainer._dormancy_diag()

    class Interrupting:
        measure = staticmethod(real.measure)

        def measure_probe(self, *args, **kwargs):
            raise KeyboardInterrupt

    monkeypatch.setattr(trainer, "_dormancy_diag", Interrupting)
    ws = build(small_cfg(trainer), tmp_path / "run", probe=make_probe(n=12))
    try:
        with pytest.raises(KeyboardInterrupt):
            ws.train()
    finally:
        ws.close()
    assert ws.global_step == 20  # the first probe, before the first update
    assert not [e for e in read_csv(tmp_path / "run" / "events.csv")[1] if e["event"] == "diag_error"]


def test_a_resumed_process_writes_no_start_event(trainer, build, tmp_path):
    ws = build(small_cfg(trainer), tmp_path / "run", probe=make_probe(n=12))
    try:
        ws._diag_resumed()  # the end of load()

        def stop():
            raise _Stop

        ws._new_episode = stop  # train() stops right after its start-up rows
        with pytest.raises(_Stop):
            ws.train()
    finally:
        ws.close()
    assert [e["event"] for e in read_csv(tmp_path / "run" / "events.csv")[1]] == ["resume"]


# ============================================================
# Failure messages that cannot be rendered; the resume trim at R (after the second review)
# ============================================================

class _Unprintable(Exception):
    """A failure whose message cannot be rendered: str() of it raises."""

    def __str__(self):
        raise RuntimeError("the message itself cannot be rendered")


class _BadRepr:
    """An argument that makes a standard exception unprintable too (str(KeyError(x)) is repr(x))."""

    def __repr__(self):
        raise RuntimeError("repr failed")

    __str__ = __repr__


class _UnprintableField:
    """A row field whose str() raises _Unprintable."""

    def __str__(self):
        raise _Unprintable()


def _raise_unprintable(*args, **kwargs):
    raise _Unprintable()


class _FailsUnprintably:
    """dormancy_diag whose measure / measure_probe raise _Unprintable at the given 1-based calls."""

    def __init__(self, real, measure_fails=(), probe_fails=()):
        self.real, self.fails = real, {"measure": measure_fails, "measure_probe": probe_fails}
        self.calls = {"measure": 0, "measure_probe": 0}

    def _call(self, name, *args, **kwargs):
        self.calls[name] += 1
        if self.calls[name] in self.fails[name]:
            raise _Unprintable()
        return getattr(self.real, name)(*args, **kwargs)

    def measure(self, *args, **kwargs):
        return self._call("measure", *args, **kwargs)

    def measure_probe(self, *args, **kwargs):
        return self._call("measure_probe", *args, **kwargs)


def test_error_text_renders_every_exception():
    assert dl.error_text(ValueError("bad value")) == "ValueError: bad value"
    assert dl.error_text(_Unprintable()) == "_Unprintable"
    assert dl.error_text(KeyError(_BadRepr())) == "KeyError"


class _UnprintableOSError(OSError):
    def __str__(self):
        raise RuntimeError("the message itself cannot be rendered")


def test_the_writer_never_raises_on_a_failure_whose_message_cannot_be_rendered(tmp_path, monkeypatch, capsys):
    log = dl.DiagnosticsLog(tmp_path)
    log.write("events", [{"step": 1, "event": "diag_error", "note": _UnprintableField()}])
    monkeypatch.setattr(log, "_drain", _raise_unprintable)
    log.close()  # still closes every file
    assert capsys.readouterr().out.count("rows not written (_Unprintable)") == 1 + len(dl.FILES)
    assert not log._handles
    assert read_csv(tmp_path / "events.csv") == (list(dl.EVENT_COLUMNS), [])

    def cannot_open(path):
        raise _UnprintableOSError()

    monkeypatch.setattr(dl, "_open_append", cannot_open)
    locked = tmp_path / "locked"
    locked.mkdir()
    log = dl.DiagnosticsLog(locked)  # the rows wait in memory, as for any OSError
    log.event(2, "drm_state", value=0.1, aux=0.2)
    log.close()
    out = capsys.readouterr().out
    assert out.count("(_UnprintableOSError); its rows wait in memory") == len(dl.FILES)


@pytest.mark.parametrize("failures, expected", [
    # inside agent.update() (agent._call_diag): the 3rd training measurement (step 32) and the 3rd probe, the
    # pre-perturbation hook at step 40 (the trainer's _perturb_hook renders its own message first)
    (dict(measure_fails=(3,), probe_fails=(3,)), [("32", "diag_fn: _Unprintable"), ("40", "perturb_hook: _Unprintable")]),
    # in the trainer (_diag_guard): the first, regular probe at step 20
    (dict(probe_fails=(1,)), [("20", "probe: _Unprintable")]),
])
def test_a_failure_whose_message_cannot_be_rendered_never_stops_or_changes_training(
        trainer, build, tmp_path, monkeypatch, capsys, failures, expected):
    off, off_rng = train_run(build, small_cfg(trainer, dormancy_diagnostics=False), tmp_path / "off")
    fails = _FailsUnprintably(trainer._dormancy_diag(), **failures)
    monkeypatch.setattr(trainer, "_dormancy_diag", lambda: fails)
    on, on_rng = train_run(build, small_cfg(trainer), tmp_path / "on", probe=make_probe(n=12))
    assert on.global_step == 100
    assert_identical(agent_state(on.agent), agent_state(off.agent))
    assert_identical(on_rng, off_rng, "global RNG states")
    for name in ("train.csv", "eval.csv"):
        assert untimed(tmp_path / "on" / name) == untimed(tmp_path / "off" / name), name
    errors = [(e["step"], e["note"]) for e in read_csv(tmp_path / "on" / "events.csv")[1] if e["event"] == "diag_error"]
    assert errors == expected
    assert on.agent.perturb_hook is None and not on._probe_on()  # switched off for the rest of the process
    assert on.agent.diag_error is None or isinstance(on.agent.diag_error, str)
    assert capsys.readouterr().out.count("warning: dormancy diagnostics") == len(expected)


def test_set_up_failures_whose_message_cannot_be_rendered_never_stop_a_run(trainer, build, tmp_path, monkeypatch,
                                                                          capsys):
    """The Workspace's set-up guards (the writers, the import of the measurements, the probe's move to the
    device), each failing with an exception whose str() raises: the run trains, the messages give the type."""
    cfg = small_cfg(trainer, num_train_frames=40)
    with monkeypatch.context() as m:
        m.setattr(trainer.diagnostics_log, "DiagnosticsLog", _raise_unprintable)
        ws, _ = train_run(build, cfg, tmp_path / "writers", probe=make_probe(n=12))
    assert ws.global_step == 40 and ws.diag is None
    assert "dormancy diagnostics off for this process (_Unprintable)" in capsys.readouterr().out
    for target, name, rows in (
            ("_dormancy_diag", "import", [("0", "start", "no probe: the diagnostics could not start (_Unprintable)"),
                                          ("0", "diag_error", "setup: _Unprintable")]),
            ("_as_device_tensor", "device", [("0", "start", "no probe: it could not be moved to cpu (_Unprintable)"),
                                             ("0", "diag_error", "probe: _Unprintable")])):
        with monkeypatch.context() as m:
            m.setattr(trainer, target, _raise_unprintable)
            ws, _ = train_run(build, cfg, tmp_path / name, probe=make_probe(n=12))
        assert ws.global_step == 40, name
        events = [(e["step"], e["event"], e["note"]) for e in read_csv(tmp_path / name / "events.csv")[1]]
        assert events[:2] == rows, events


def test_without_a_regular_probe_row_at_r_its_drm_state_row_goes_too(tmp_path):
    """redo_probe=False keeps the drm_state at R only with a regular probe row at R that dormancy.csv keeps
    (written with it, before the update at R). Without one, the drm_state at R belongs to a measurement after
    the update at R (here after_perturb, since_perturb 4), which the resumed process redoes: it is dropped
    with that measurement's rows, and no drm_state row is left without probe rows at its step."""
    events = [[0, "start", 12, "", "p"], [40, "drm_state", 0.3, 0.4, ""], [40, "perturb", 0.4, 0.3, ""],
              [46, "drm_state", 0.25, 0.4, ""]]
    write_csv(tmp_path / "dormancy.csv", dl.DORMANCY_COLUMNS, [
        drow(40, "probe"), drow(40, "probe", "pre_perturb"), drow(40, "probe", "post_perturb", 0),
        drow(46, "train"), drow(46, "probe", "after_perturb", 4)])
    write_csv(tmp_path / "events.csv", dl.EVENT_COLUMNS, events)
    dl.trim_for_resume(tmp_path, 46, redo_probe=False)
    assert [(r["step"], r["source"], r["phase"]) for r in read_csv(tmp_path / "dormancy.csv")[1]] == [
        ("40", "probe", "regular"), ("40", "probe", "pre_perturb"), ("40", "probe", "post_perturb"),
        ("46", "train", "regular")]
    kept = [("0", "start"), ("40", "drm_state"), ("40", "perturb")]
    assert [(e["step"], e["event"]) for e in read_csv(tmp_path / "events.csv")[1]] == kept
    # a regular probe row at R cut by a crash is not kept, and so neither is the drm_state at R
    write_csv(tmp_path / "dormancy.csv", dl.DORMANCY_COLUMNS, [drow(40, "probe")], tail="46,probe,regular,,1,act")
    write_csv(tmp_path / "events.csv", dl.EVENT_COLUMNS, events)
    dl.trim_for_resume(tmp_path, 46, redo_probe=False)
    assert [r["step"] for r in read_csv(tmp_path / "dormancy.csv")[1]] == ["40"]
    assert [(e["step"], e["event"]) for e in read_csv(tmp_path / "events.csv")[1]] == kept
    (tmp_path / "dormancy.csv").unlink()  # no dormancy.csv: no regular row at R either
    write_csv(tmp_path / "events.csv", dl.EVENT_COLUMNS, events)
    dl.trim_for_resume(tmp_path, 46, redo_probe=False)
    assert [(e["step"], e["event"]) for e in read_csv(tmp_path / "events.csv")[1]] == kept


def test_a_ctrl_c_at_an_after_perturb_step_resumed_without_the_probe_leaves_no_orphan_drm_state(
        trainer, build, tmp_path):
    """Ctrl+C in the environment step of step 42, after its update and its after_perturb measurement
    (since_perturb 2, the step's only probe measurement and so its drm_state), then main()'s save and a
    resume whose process has no probe (redo_probe=False). The drm_state at 42 goes with that measurement."""
    cfg = small_cfg(trainer, num_train_frames=60)
    run = tmp_path / "run"
    ws = build(cfg, run, probe=make_probe(n=12))
    env_step = ws.env.env.step

    def ctrl_c_at_42(action):
        if ws.global_step == 42:
            raise KeyboardInterrupt
        return env_step(action)

    ws.env.env.step = ctrl_c_at_42
    try:
        with pytest.raises(KeyboardInterrupt):
            ws.train()
        ws.save()  # main()'s Ctrl+C handler
    finally:
        ws.close()
    assert [m for m in measurements(read_csv(run / "dormancy.csv")[1]) if m[0] == 42] == [(42, "after_perturb", "2")]
    assert [e["step"] for e in read_csv(run / "events.csv")[1] if e["event"] == "drm_state"] == ["20", "40", "42"]
    for name in ("train.csv", "eval.csv"):  # main()'s resume trims, for a process without the probe
        trainer._trim_csv(run / name, 42)
    dl.trim_for_resume(run, 42, redo_probe=False)
    ws, _ = train_run(build, cfg, run, load=True, probe=None, probe_note="no probe: test", replay_seed=42)
    assert ws.global_step == 60
    probe_steps = {r["step"] for r in read_csv(run / "dormancy.csv")[1] if r["source"] == "probe"}
    states = [e["step"] for e in read_csv(run / "events.csv")[1] if e["event"] == "drm_state"]
    assert states == ["20", "40"] and probe_steps == {"20", "40"}


def test_main_keeps_the_probe_rows_at_r_when_the_measurements_cannot_be_imported(resume, trainer, tmp_path,
                                                                                    monkeypatch):
    """The run's probe file is there, but dormancy_diag does not import: the resumed process measures no
    probe (its Workspace records why), so main() trims as without the probe and keeps the regular probe
    rows at R and their drm_state row, which nothing would measure again."""
    run_dir = tmp_path / "run"
    sha = write_probe(run_dir / "probe.npz")
    stored = dict(json.loads(json.dumps(trainer.Config().to_dict())), probe_path="probes/gone.npz", probe_sha256=sha)
    checkpoint(trainer, run_dir, stored, step=1000)
    write_csv(run_dir / "dormancy.csv", dl.DORMANCY_COLUMNS, [
        drow(999, "probe"), drow(1000, "train"), drow(1000, "probe"), drow(1000, "probe", "pre_perturb"),
        drow(1001, "train")])
    write_csv(run_dir / "events.csv", dl.EVENT_COLUMNS, [
        [0, "start", 12, "", ""], [1000, "drm_state", 0.3, 0.4, ""], [1000, "perturb", 0.3, 0.2, ""]])

    def no_module():
        raise ImportError("simulated: no dormancy_diag")

    monkeypatch.setattr(trainer, "_dormancy_diag", no_module)
    assert trainer._dormancy_diag_importable() is False
    assert resume(run_dir)["probe"] is not None  # the file matches; the measurements are what is missing
    assert [(r["step"], r["source"], r["phase"]) for r in read_csv(run_dir / "dormancy.csv")[1]] == \
        [("999", "probe", "regular"), ("1000", "train", "regular"), ("1000", "probe", "regular")]
    assert [(e["step"], e["event"]) for e in read_csv(run_dir / "events.csv")[1]] == [("0", "start"), ("1000", "drm_state")]
