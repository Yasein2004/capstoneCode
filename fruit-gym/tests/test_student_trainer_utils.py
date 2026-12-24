"""Trainer helpers that do not need MuJoCo: CSV handling on resume, best-model bookkeeping."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("dm_env")

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def trainer(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "DrM"))
    monkeypatch.syspath_prepend(str(ROOT / "fruit-gym" / "student_rl"))
    import train_fruitgym

    return train_fruitgym


def test_logger_never_writes_a_partial_row_when_logging_is_interrupted(tmp_path, trainer):
    from logger import Logger

    logger = Logger(tmp_path, use_tb=False)
    with logger.log_and_dump_ctx(10, ty="train") as log:
        for k in ("episode", "episode_reward", "x"):
            log(k, 1.0)
    with pytest.raises(KeyboardInterrupt):
        with logger.log_and_dump_ctx(20, ty="train") as log:
            log("episode", 2.0)
            raise KeyboardInterrupt
    with logger.log_and_dump_ctx(30, ty="train") as log:
        for k in ("episode", "episode_reward", "x"):
            log(k, 3.0)
    logger.close()
    rows = list(csv.DictReader((tmp_path / "train.csv").open(newline="")))
    assert [r["frame"] for r in rows] == ["10", "30"]
    assert set(rows[0]) == {"episode", "episode_reward", "x", "frame"}
    assert b"\r\r\n" not in (tmp_path / "train.csv").read_bytes()


def test_a_resumed_run_leaves_a_new_column_empty_in_its_old_rows(tmp_path, trainer):
    from logger import Logger

    def process(episodes, **more):
        logger = Logger(tmp_path)
        for episode in episodes:
            with logger.log_and_dump_ctx(10 * episode, ty="train") as log:
                for k, v in {"episode": episode, "ripe_fruits_picked": 2 * episode, **more}.items():
                    log(k, v)
        logger.close()

    process((1, 2, 3))  # the version before the percentage
    process((3, 4), ripe_fruits_picked_percent=50.0)  # resumed after episode 2, with it
    rows = list(csv.DictReader((tmp_path / "train.csv").open(newline="")))
    assert [(float(r["episode"]), float(r["ripe_fruits_picked"]), r["ripe_fruits_picked_percent"]) for r in rows] == [
        (1, 2, ""), (2, 4, ""), (3, 6, "50.0"), (4, 8, "50.0")]  # empty, not a false 0%


def test_the_terminal_lines_have_the_percentage_beside_the_picks(tmp_path, trainer, capsys):
    from logger import Logger
    from student_rl.returns import picked_percent

    logger = Logger(tmp_path)
    for ty, ripe, picked, present in (("train", 3, 3, 7), ("eval", 0.8, 4, 39), ("train", 0, 0, 0)):
        with logger.log_and_dump_ctx(10, ty=ty) as log:
            for k, v in {"episode": 1, "ripe_fruits_picked": ripe, "success": 0, "success_rate": 0,
                         "ripe_fruits_picked_percent": picked_percent(picked, present)}.items():
                log(k, v)
    logger.close()
    train, evaluation, unknown = capsys.readouterr().out.splitlines()
    assert "| RIPE: 3 | RIPE%: 42.9 | SUC: 0 |" in train
    assert "| RIPE: 0.8000 | RIPE%: 10.3 |" in evaluation
    assert "| RIPE: 0 | RIPE%: - | SUC: 0 |" in unknown


def test_trim_csv_drops_rows_after_the_resumed_step(tmp_path, trainer):
    path = tmp_path / "eval.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode", "frame", "success_rate"])
        w.writeheader()
        for frame in (1000, 2000, 3000):
            w.writerow({"episode": frame // 1000, "frame": frame, "success_rate": 0.0})
    trainer._trim_csv(path, 2000)
    assert [r["frame"] for r in csv.DictReader(path.open(newline=""))] == ["1000", "2000"]


class _Stub:
    def __init__(self, run_dir, protocol, step=500):
        self.run_dir, self._protocol, self.global_step = run_dir, protocol, step

    def eval_protocol(self):
        return self._protocol


def test_best_score_is_kept_within_one_protocol_and_archived_when_it_changes(tmp_path, trainer):
    stage1 = {"randomize_domain": False, "num_eval_episodes": 1}
    (tmp_path / "best.pt").write_bytes(b"x")
    (tmp_path / "best.json").write_text(json.dumps({"score": [1.0, 2.0, 3.0], "step": 400, "protocol": stage1}))
    same = trainer.Workspace._load_best(_Stub(tmp_path, stage1), [0, 0, 0])
    assert same == [1.0, 2.0, 3.0] and (tmp_path / "best.pt").is_file()

    stage2 = {"randomize_domain": True, "num_eval_episodes": 5}
    new = trainer.Workspace._load_best(_Stub(tmp_path, stage2), [0, 0, 0])
    assert new == [-math.inf] * 3
    assert not (tmp_path / "best.pt").exists()
    assert (tmp_path / "best_before_step500.pt").is_file() and (tmp_path / "best_before_step500.json").is_file()


def test_best_json_without_protocol_or_corrupt_is_not_trusted(tmp_path, trainer):
    (tmp_path / "best.json").write_text("{not json")
    # unreadable best.json and a checkpoint score of unknown protocol: start over
    assert trainer.Workspace._load_best(_Stub(tmp_path, {"a": 1}), [-1, -1, -1], None) == [-math.inf] * 3
    empty = tmp_path / "empty"
    empty.mkdir()
    # no best files yet: the checkpoint's score counts only if it was saved under the same protocol
    assert trainer.Workspace._load_best(_Stub(empty, {"a": 1}), [7, 7, 7], {"a": 1}) == [7, 7, 7]
    assert trainer.Workspace._load_best(_Stub(empty, {"a": 1}), [7, 7, 7], {"a": 2}) == [-math.inf] * 3


def test_smoke_config_is_valid_and_replay_fits_the_budget(trainer):
    cfg = trainer.Config()
    cfg.finalize()
    cfg.validate()
    assert cfg.replay_buffer_size * cfg.frame_bytes <= 1.05 * cfg.replay_ram_gb * 1e9
    one = trainer.Config(cameras=("wrist1",))
    one.finalize()
    assert one.replay_buffer_size == min(int(one.replay_ram_gb * 1e9 // one.frame_bytes),
                                         one.num_train_frames + one.episode_limit)
    smoke = trainer.Config()
    smoke.apply_smoke()
    smoke.finalize()
    smoke.validate()
    restored = trainer.Config.from_dict(json.loads(json.dumps(smoke.to_dict())))
    assert restored == smoke


def test_separate_encoders_config(trainer):
    cfg = trainer.Config(separate_encoders=True)
    cfg.finalize()
    cfg.validate()
    assert cfg.agent_kwargs((6, 84, 84), (5,))["separate_encoders"] is True
    assert trainer.Config().agent_kwargs((6, 84, 84), (5,))["separate_encoders"] is False
    assert trainer.Config.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    wrong = trainer.Config(separate_encoders=True, cameras=("wrist1",))  # needs two cameras
    wrong.finalize()
    with pytest.raises(AssertionError, match="separate_encoders"):
        wrong.validate()
    # a config saved before the option existed resumes with the shared encoder
    old = trainer.Config().to_dict()
    del old["separate_encoders"]
    assert trainer.Config.from_dict(old).separate_encoders is False


def test_separate_encoders_flag_cannot_change_on_resume(tmp_path, trainer):
    assert trainer.parse_args([]).separate_encoders is None
    assert trainer.parse_args(["--separate-encoders"]).separate_encoders is True
    (tmp_path / "checkpoint.pt").write_bytes(b"")  # refused before the checkpoint is read
    with pytest.raises(SystemExit, match="--separate-encoders cannot change on --resume"):
        trainer.main(["--resume", str(tmp_path), "--separate-encoders"])


def test_separate_encoders_flag_reaches_a_new_run(tmp_path, trainer, monkeypatch):
    class _Stop(Exception):
        pass

    def _no_workspace(*args, **kwargs):  # stop before any environment or agent is built
        raise _Stop

    monkeypatch.setattr(trainer, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(trainer, "Workspace", _no_workspace)
    for argv, expected in ((["--separate-encoders", "--tag", "sep"], True), (["--tag", "shared"], False)):
        with pytest.raises(_Stop):
            trainer.main(argv)
        (run_dir,) = tmp_path.glob(f"*_{argv[-1]}")
        assert json.loads((run_dir / "config.json").read_text())["separate_encoders"] is expected


def test_encoder_views_option_is_gone_but_old_configs_still_load(trainer):
    # every run from before the option was removed stored "encoder_views": 0 in its config
    old = trainer.Config().to_dict()
    old["encoder_views"] = 0
    cfg = trainer.Config.from_dict(json.loads(json.dumps(old)))
    assert cfg == trainer.Config() and "encoder_views" not in cfg.to_dict()
    cfg.finalize()
    cfg.validate()
    assert "encoder_views" not in cfg.agent_kwargs((6, 84, 84), (5,))
    with pytest.raises(SystemExit):  # argparse: unrecognized argument
        trainer.parse_args(["--encoder-views", "1"])


def _legacy_checkpoint(trainer, run_dir, encoder_views, older=False):
    """A minimal trainer checkpoint as written while agents still stored encoder_views. older=True: from
    before separate_encoders and the evaluation videos existed (no such keys in the cfg or agent_kwargs)."""
    import torch

    cfg = trainer.Config().to_dict()
    cfg["encoder_views"] = 0 if encoder_views == 2 else encoder_views
    agent_kwargs = dict(trainer.Config().agent_kwargs((6, 84, 84), (5,)), encoder_views=encoder_views)
    if older:
        for key in [k for k in cfg if k == "separate_encoders" or k.startswith("video_")]:
            del cfg[key]
        del agent_kwargs["separate_encoders"]
    assert agent_kwargs["n_cams"] == 2
    torch.save({"format": trainer.checkpointing.FORMAT, "step": 1000, "episode": 1, "meta": {"cfg": cfg},
                "agent_kwargs": agent_kwargs}, run_dir / "checkpoint.pt")
    return agent_kwargs


def test_resume_refuses_a_checkpoint_of_the_removed_encoder_views_mode(tmp_path, trainer, monkeypatch):
    def _no_workspace(*args, **kwargs):
        raise AssertionError("no Workspace may be built for an unsupported checkpoint")

    monkeypatch.setattr(trainer, "Workspace", _no_workspace)
    _legacy_checkpoint(trainer, tmp_path, encoder_views=1)
    with pytest.raises(SystemExit, match=r"encoder_views=1 \(one encoder over all 2 cameras' channels\), "
                                         r"a mode that was removed; it cannot be loaded"):
        trainer.main(["--resume", str(tmp_path)])
    assert [p.name for p in tmp_path.iterdir()] == ["checkpoint.pt"]  # nothing created or changed


@pytest.mark.parametrize("older", [False, True])
def test_resume_of_a_legacy_shared_checkpoint_rebuilds_the_same_agent(tmp_path, trainer, monkeypatch, older):
    import numpy as np

    class _Stop(Exception):
        pass

    seen = {}

    def _capture(cfg, run_dir, **kwargs):  # stop before any environment or agent is built
        seen["cfg"] = cfg
        raise _Stop

    monkeypatch.setattr(trainer, "Workspace", _capture)
    saved = _legacy_checkpoint(trainer, tmp_path, encoder_views=2, older=older)  # what all existing runs stored
    (tmp_path / "buffer").mkdir()
    np.savez(tmp_path / "buffer" / "episode.npz", reward=np.zeros(3, np.float32))
    with pytest.raises(_Stop):
        trainer.main(["--resume", str(tmp_path)])
    expected = trainer.Config()
    expected.finalize()
    assert seen["cfg"] == expected
    # the resumed agent is built with exactly the checkpoint's (upgraded) architecture and hyperparameters
    rebuilt = json.loads(json.dumps(seen["cfg"].agent_kwargs((6, 84, 84), (5,))))
    assert rebuilt == trainer.checkpointing.normalise_agent_kwargs(saved)
