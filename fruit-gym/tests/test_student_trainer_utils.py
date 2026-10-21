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
    assert one.replay_buffer_size == min(int(one.replay_ram_gb * 1e9 // one.frame_bytes), 201_000)
    smoke = trainer.Config()
    smoke.apply_smoke()
    smoke.finalize()
    smoke.validate()
    restored = trainer.Config.from_dict(json.loads(json.dumps(smoke.to_dict())))
    assert restored == smoke
