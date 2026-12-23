"""student_rl.probe: the fixed probe set for the dormancy measurements.

Synthetic replay buffers in tmp_path, written like DrM's ReplayBufferStorage (numpy only: no
MuJoCo, no GPU). The two cross-checks against DrM/replay_buffer.py itself import torch (CPU only)
and are skipped without it."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import random
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from student_rl import probe

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # fruit-gym
ROOT = PROJECT_ROOT.parent                          # f_2
T0 = datetime(2026, 12, 20, 12, 0, 0)
MTIME0 = 1_766_000_000 * 10**9                      # ns


# ============================================================
# A synthetic replay buffer
# ============================================================

def episode(length: int, file_id: int, cams: int = 2) -> dict:
    """One replay file's arrays: `length` transitions plus the reset entry 0. Row t is
    index-encoded: t in pixel (0, 0) of every channel, in observation_sensor[:, 0] and in
    action[:, 0]; the file id in pixel (0, 1), observation_sensor[:, 1] and action[:, 1]; the
    channel number in pixel (0, 2). The reset entry's action is -1: a probe never uses it."""
    rows = length + 1
    obs = np.zeros((rows, 3 * cams, 84, 84), np.uint8)
    obs[:, :, 0, 0] = (np.arange(rows) % 251)[:, None]
    obs[:, :, 0, 1] = file_id
    obs[:, :, 0, 2] = np.arange(3 * cams)
    sensor = np.zeros((rows, 18), np.float32)
    sensor[:, 0], sensor[:, 1] = np.arange(rows), file_id
    action = np.zeros((rows, 5), np.float32)
    action[:, 0], action[:, 1] = np.arange(rows), file_id
    action[0] = -1
    return {"observation": obs, "observation_sensor": sensor, "action": action,
            "reward": np.zeros((rows, 1), np.float32), "discount": np.ones((rows, 1), np.float32)}


def save_episode(ep: dict, fn: Path) -> None:  # DrM/replay_buffer.py save_episode
    with io.BytesIO() as bs:
        np.savez_compressed(bs, **ep)
        fn.write_bytes(bs.getvalue())


def file_name(k: int, index: int, length: int) -> str:
    """<timestamp>_<index>_<length>.npz as ReplayBufferStorage names it; file k is 5 min after k - 1."""
    return f"{T0 + timedelta(minutes=5 * k):%Y%m%dT%H%M%S}_{index}_{length}.npz"


def make_run(run_dir: Path, lengths, cams: int = 2, indices=None):
    """A run directory with config.json and buffer/ holding one file per length; file k has file
    id k and is the k-th in name order. Returns (run_dir, files in name order)."""
    buffer_dir = run_dir / "buffer"
    buffer_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(
        {"seed": 17, "cameras": ["wrist1", "wrist2"][:cams], "scene": "x02_bush"}), encoding="utf-8")
    files = []
    for k, length in enumerate(lengths):
        fn = buffer_dir / file_name(k, k if indices is None else indices[k], length)
        save_episode(episode(length, k, cams), fn)
        files.append(fn)
    return run_dir, files


def small_probe(seed: int = 0, rows: int = 4, cams: int = 2) -> dict:
    rng = np.random.default_rng(seed)
    return {"observation": rng.integers(0, 256, (rows, 3 * cams, 84, 84), dtype=np.uint8),
            "observation_sensor": rng.standard_normal((rows, 18), dtype=np.float32),
            "action": rng.uniform(-1, 1, (rows, 5)).astype(np.float32),
            "meta": {"n": rows, "note": "synthetic", "source_run_path": "C:\\Users\\x\\runs\\r\u00fcn"}}


def rows_of(p: dict) -> np.ndarray:
    """Per probe row: (file id, observation step, state step, action step, file id of the state,
    file id of the action)."""
    obs, sensor, action = p["observation"], p["observation_sensor"], p["action"]
    return np.stack([obs[:, 0, 0, 1], obs[:, 0, 0, 0], sensor[:, 0], action[:, 0], sensor[:, 1], action[:, 1]], 1)


# ============================================================
# build_probe
# ============================================================

def test_rows_follow_the_replay_convention(tmp_path):
    run, files = make_run(tmp_path / "run", [40] * 10)
    p = probe.build_probe(run, n=48, episodes=4, seed=3)
    obs, sensor, action, meta = p["observation"], p["observation_sensor"], p["action"], p["meta"]
    assert (obs.shape, obs.dtype) == ((48, 6, 84, 84), np.uint8)
    assert (sensor.shape, sensor.dtype) == ((48, 18), np.float32)
    assert (action.shape, action.dtype) == ((48, 5), np.float32)
    assert obs.flags.c_contiguous and sensor.flags.c_contiguous and action.flags.c_contiguous

    # each row: observation and state of entry idx - 1 and the action of entry idx, from one file
    k_of = {fn.name: k for k, fn in enumerate(files)}
    idx = np.concatenate([np.asarray(i) for i in meta["indices"]])
    ids = np.concatenate([[k_of[name]] * len(i) for name, i in zip(meta["files"], meta["indices"])])
    np.testing.assert_array_equal(sensor[:, 0], idx - 1)
    np.testing.assert_array_equal(obs[:, :, 0, 0], np.repeat((idx - 1)[:, None], 6, axis=1))
    np.testing.assert_array_equal(action[:, 0], idx)
    for column in (obs[:, 0, 0, 1], obs[:, 5, 0, 1], sensor[:, 1], action[:, 1]):
        np.testing.assert_array_equal(column, ids)
    np.testing.assert_array_equal(obs[:, :, 0, 2], np.tile(np.arange(6), (48, 1)))  # channels in camera order
    assert idx.min() >= 1 and idx.max() <= 40 and (action[:, 0] >= 1).all()  # never the reset's dummy action

    assert meta["file_lengths"] == [41] * 4 and meta["n"] == 48 and meta["seed"] == 3
    assert meta["observation_shape"] == [6, 84, 84] and meta["sensor_dim"] == 18 and meta["action_dim"] == 5
    assert meta["source_config"] == {"cameras": ["wrist1", "wrist2"], "scene": "x02_bush"}
    assert meta["source_run"] == "run" and Path(meta["source_run_path"]) == run.resolve()
    assert meta["format"] == probe.FORMAT and meta["convention"] == probe.CONVENTION
    datetime.fromisoformat(meta["created"])
    json.dumps(meta)  # plain JSON types only


def test_a_file_can_give_every_transition_from_1_to_len_minus_1(tmp_path):
    run, _ = make_run(tmp_path / "run", [6] * 6)  # 2 usable files of 6 transitions (7 rows)
    p = probe.build_probe(run, n=12, episodes=2)
    assert p["meta"]["indices"] == [[1, 2, 3, 4, 5, 6]] * 2
    np.testing.assert_array_equal(p["action"][:, 0], np.tile(np.arange(1, 7), 2))
    np.testing.assert_array_equal(p["observation_sensor"][:, 0], np.tile(np.arange(0, 6), 2))


def test_the_run_directory_is_only_read(tmp_path):
    run, _ = make_run(tmp_path / "run", [30] * 8)

    def snapshot():
        return {p.relative_to(run).as_posix(): None if p.is_dir() else
                (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in run.rglob("*")}

    before = snapshot()
    probe.build_probe(run, n=20, episodes=3)
    assert snapshot() == before


def test_the_same_files_and_seed_give_the_same_probe_and_no_global_random_state_is_used(tmp_path):
    run, _ = make_run(tmp_path / "run", [50] * 12)
    np_state, py_state = np.random.get_state(), random.getstate()
    a = probe.build_probe(run, n=40, episodes=5, seed=7)
    b = probe.build_probe(run, n=40, episodes=5, seed=7)
    c = probe.build_probe(run, n=40, episodes=5, seed=8)
    np_after = np.random.get_state()
    assert random.getstate() == py_state
    assert np_after[0] == np_state[0] and np.array_equal(np_after[1], np_state[1]) and np_after[2:] == np_state[2:]

    for key in probe.ARRAY_KEYS:
        np.testing.assert_array_equal(a[key], b[key])
    meta_a, meta_b = dict(a["meta"]), dict(b["meta"])
    del meta_a["created"], meta_b["created"]
    assert meta_a == meta_b
    assert c["meta"]["files"] == a["meta"]["files"]  # the files do not depend on the seed ...
    assert c["meta"]["indices"] != a["meta"]["indices"]  # ... the positions do


def test_files_are_taken_in_name_order_without_the_newest_and_the_oldest(tmp_path):
    # after a resume the episode index restarts (5..9, then 5..9 again): only the names' time
    # stamps give the age. The modification times run the other way (a copied run).
    run, files = make_run(tmp_path / "run", [30] * 10, indices=[5, 6, 7, 8, 9, 5, 6, 7, 8, 9])
    for k, fn in enumerate(files):
        os.utime(fn, ns=(MTIME0 - k * 60 * 10**9,) * 2)
    (run / "buffer" / "20261220T115500_4_30.bad").write_bytes(b"quarantined by the trainer")
    (run / "buffer" / "probe_leftover.npz.tmp").write_bytes(b"not an episode file")
    p = probe.build_probe(run, n=12, episodes=6)
    names = [fn.name for fn in files]
    assert p["meta"]["buffer_files"] == 10
    assert p["meta"]["skipped"] == {"oldest": names[:3], "newest": names[-1:]}
    assert p["meta"]["files"] == names[3:9]  # all 6 usable files, oldest first
    np.testing.assert_array_equal(np.unique(p["observation_sensor"][:, 1]), np.arange(3, 9))


@pytest.mark.parametrize("n_files, n_oldest", [(5, 3), (60, 3), (61, 4), (101, 6)])
def test_the_oldest_max_3_or_5_percent_of_the_files_are_skipped(tmp_path, n_files, n_oldest):
    run, files = make_run(tmp_path / "run", [2] * n_files)
    p = probe.build_probe(run, n=1, episodes=1)
    names = [fn.name for fn in files]
    assert p["meta"]["skipped"] == {"oldest": names[:n_oldest], "newest": names[-1:]}
    assert p["meta"]["files"] == [names[n_oldest]]  # one episode: the oldest usable file


def test_the_counts_sum_to_n_and_the_files_are_spread_evenly(tmp_path):
    run, files = make_run(tmp_path / "run", [50] * 24)  # 20 usable: the 3 oldest and the newest are skipped
    usable = [fn.name for fn in files[3:-1]]
    p = probe.build_probe(run, n=100, episodes=7)
    meta = p["meta"]
    counts = [len(i) for i in meta["indices"]]
    assert counts == [15, 15, 14, 14, 14, 14, 14]  # 100 = 7 * 14 + 2: the remainder to the first files
    assert sum(counts) == meta["n"] == len(p["observation"]) == 100 and meta["episodes"] == 7
    pos = [usable.index(name) for name in meta["files"]]
    assert pos[0] == 0 and pos[-1] == len(usable) - 1  # from the oldest to the newest usable file
    gaps = np.diff(pos)
    assert gaps.min() >= 1 and gaps.max() - gaps.min() <= 1  # evenly, no file twice
    for idx in meta["indices"]:
        assert idx == sorted(set(idx))  # ascending, no position twice
    rows = rows_of(p)
    assert len({(r[0], r[3]) for r in rows.tolist()}) == 100  # 100 different (file, position) samples

    q = probe.build_probe(run, n=45, episodes=30)  # fewer usable files than episodes: all of them
    assert q["meta"]["files"] == usable and q["meta"]["episodes"] == 20 and q["meta"]["episodes_requested"] == 30
    assert [len(i) for i in q["meta"]["indices"]] == [3] * 5 + [2] * 15


def test_a_one_camera_buffer(tmp_path):
    run, _ = make_run(tmp_path / "run", [20] * 6, cams=1)
    p = probe.build_probe(run, n=10, episodes=2)
    assert p["observation"].shape == (10, 3, 84, 84)
    assert p["meta"]["observation_shape"] == [3, 84, 84]
    assert p["meta"]["source_config"] == {"cameras": ["wrist1"], "scene": "x02_bush"}
    probe.save_probe(p, tmp_path / "p.npz")
    loaded, _ = probe.load_probe(tmp_path / "p.npz")
    np.testing.assert_array_equal(loaded["observation"], p["observation"])


def test_the_metadata_say_whether_the_scenes_were_random(tmp_path):
    run, _ = make_run(tmp_path / "run", [20] * 6)
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    (run / "config.json").write_text(json.dumps({**config, "randomize_domain": True}), encoding="utf-8")
    assert probe.build_probe(run, n=4, episodes=2)["meta"]["source_config"]["randomize_domain"] is True


def test_bad_arguments_and_missing_directories(tmp_path):
    run, _ = make_run(tmp_path / "run", [20] * 6)
    for kwargs, message in ((dict(n=4, episodes=8), "at least episodes"), (dict(n=0), "positive"),
                            (dict(n=8, episodes=0), "positive"), (dict(n=8, episodes=2, seed=-1), "seed")):
        with pytest.raises(ValueError, match=message):
            probe.build_probe(run, **kwargs)
    with pytest.raises(FileNotFoundError, match="run directory not found"):
        probe.build_probe(tmp_path / "no_such_run", n=8, episodes=2)
    (tmp_path / "no_buffer").mkdir()
    with pytest.raises(FileNotFoundError, match="no buffer/ directory"):
        probe.build_probe(tmp_path / "no_buffer", n=8, episodes=2)
    four, _ = make_run(tmp_path / "four", [20] * 4)  # the newest and the 3 oldest leave none
    with pytest.raises(ValueError, match="has 4 episode file.*at least 5 are needed"):
        probe.build_probe(four, n=8, episodes=2)


def test_unusable_replay_files_are_refused(tmp_path, monkeypatch):
    # 6 files: the usable ones are files 3 and 4
    run, files = make_run(tmp_path / "short", [20, 20, 20, 6, 20, 20])
    assert len(probe.build_probe(run, n=12, episodes=2)["observation"]) == 12  # 6 + 6: all of file 3
    with pytest.raises(ValueError, match=re.escape(f"{files[3].name} holds 6 transitions, fewer than the 7")):
        probe.build_probe(run, n=14, episodes=2)

    run, files = make_run(tmp_path / "truncated", [20] * 6)  # e.g. cut off by a crash
    data = files[4].read_bytes()
    files[4].write_bytes(data[: len(data) // 2])
    with pytest.raises(ValueError, match="cannot read replay file .*" + re.escape(files[4].name)):
        probe.build_probe(run, n=8, episodes=2)

    run, files = make_run(tmp_path / "mixed", [20] * 6)
    save_episode(episode(20, 4, cams=1), files[4])
    with pytest.raises(ValueError, match="per-sample shapes"):
        probe.build_probe(run, n=8, episodes=2)

    run, files = make_run(tmp_path / "no_action", [20] * 6)
    save_episode({k: v for k, v in episode(20, 4).items() if k != "action"}, files[4])
    with pytest.raises(ValueError, match="has no action"):
        probe.build_probe(run, n=8, episodes=2)

    run, files = make_run(tmp_path / "evicted", [20] * 6)
    read = probe._read_episode

    def evicted_meanwhile(fn):  # a running trainer deletes the file after the listing
        if fn == files[4]:
            fn.unlink()
        return read(fn)

    monkeypatch.setattr(probe, "_read_episode", evicted_meanwhile)
    with pytest.raises(FileNotFoundError, match=re.escape(files[4].name) + " disappeared while the probe was built"):
        probe.build_probe(run, n=8, episodes=2)


# ============================================================
# save_probe / load_probe
# ============================================================

def test_save_and_load_round_trip_with_the_sha_of_exactly_the_bytes_loaded(tmp_path, monkeypatch):
    p = small_probe()
    path = tmp_path / "probes" / "p.npz"  # the folder is created
    sha = probe.save_probe(p, path)
    data = path.read_bytes()
    assert sha == hashlib.sha256(data).hexdigest()
    assert [x.name for x in path.parent.iterdir()] == ["p.npz"]  # no .tmp left behind
    with np.load(path, allow_pickle=False) as z:  # a plain .npz without pickled objects
        assert sorted(z.files) == ["action", "meta_json", "observation", "observation_sensor"]

    decoded = []
    real_load = np.load

    def spy(file, *args, **kwargs):
        decoded.append(file.getvalue() if isinstance(file, io.BytesIO) else file)
        return real_load(file, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(np, "load", spy)
        loaded, loaded_sha = probe.load_probe(path)
    assert decoded == [data] and loaded_sha == sha  # read once: the sha is of the bytes decoded
    assert loaded["meta"] == p["meta"]
    for key in probe.ARRAY_KEYS:
        assert loaded[key].dtype == p[key].dtype and loaded[key].flags.writeable
        np.testing.assert_array_equal(loaded[key], p[key])


def test_an_identical_dict_gives_an_identical_file(tmp_path, monkeypatch):
    p = small_probe()
    sha = probe.save_probe(p, tmp_path / "a.npz")
    assert probe.save_probe(copy.deepcopy(p), tmp_path / "b.npz") == sha
    real_time = time.time
    with monkeypatch.context() as m:  # saved "a year later": the file holds no write time
        m.setattr(time, "time", lambda: real_time() + 400 * 86400)
        assert probe.save_probe(p, tmp_path / "c.npz") == sha
    loaded, _ = probe.load_probe(tmp_path / "a.npz")
    assert probe.save_probe(loaded, tmp_path / "d.npz") == sha  # a loaded probe saved again
    other = small_probe()
    other["meta"]["n"] = 5
    assert probe.save_probe(other, tmp_path / "e.npz") != sha

    run, _ = make_run(tmp_path / "run", [20] * 6)  # two builds differ only in meta["created"]
    first, second = probe.build_probe(run, n=10, episodes=2), probe.build_probe(run, n=10, episodes=2)
    second["meta"]["created"] = first["meta"]["created"]
    assert probe.save_probe(first, tmp_path / "f.npz") == probe.save_probe(second, tmp_path / "g.npz")


def test_an_existing_probe_is_replaced_only_with_force(tmp_path):
    path = tmp_path / "p.npz"
    sha = probe.save_probe(small_probe(0), path)
    before = path.read_bytes()
    with pytest.raises(FileExistsError, match="force"):
        probe.save_probe(small_probe(1), path)
    assert path.read_bytes() == before
    new_sha = probe.save_probe(small_probe(1), path, force=True)
    assert new_sha != sha and probe.load_probe(path)[1] == new_sha
    assert [x.name for x in tmp_path.iterdir()] == ["p.npz"]


def test_bad_probe_files_and_dicts_are_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m student_rl.probe"):
        probe.load_probe(tmp_path / "missing.npz")
    junk = tmp_path / "junk.npz"
    junk.write_bytes(b"not a zip file")
    with pytest.raises(ValueError, match="not a readable probe file"):
        probe.load_probe(junk)
    probe.save_probe(small_probe(), tmp_path / "ok.npz")
    data = (tmp_path / "ok.npz").read_bytes()
    (tmp_path / "cut.npz").write_bytes(data[: len(data) // 2])
    with pytest.raises(ValueError, match="not a readable probe file"):
        probe.load_probe(tmp_path / "cut.npz")
    arrays = {key: small_probe()[key] for key in probe.ARRAY_KEYS}
    np.savez(tmp_path / "no_meta.npz", **arrays)
    with pytest.raises(ValueError, match="it has no meta_json"):
        probe.load_probe(tmp_path / "no_meta.npz")
    np.savez(tmp_path / "pickled.npz", **arrays, meta_json=np.array([{"n": 4}], dtype=object))
    with pytest.raises(ValueError, match="not a readable probe file"):  # never unpickled
        probe.load_probe(tmp_path / "pickled.npz")

    bad = small_probe()
    bad["observation_sensor"] = bad["observation_sensor"].astype(np.float64)
    with pytest.raises(ValueError, match="observation_sensor is float64"):
        probe.save_probe(bad, tmp_path / "bad.npz")
    short = small_probe()
    short["action"] = short["action"][:3]
    with pytest.raises(ValueError, match="rows"):
        probe.save_probe(short, tmp_path / "short.npz")
    with pytest.raises(ValueError, match="has no action"):
        probe.save_probe({key: small_probe()[key] for key in ("observation", "observation_sensor")},
                         tmp_path / "no_action.npz")
    assert not any((tmp_path / name).exists() for name in ("bad.npz", "short.npz", "no_action.npz"))


# ============================================================
# Command line
# ============================================================

def test_the_cli_refuses_an_existing_out_before_reading_anything(tmp_path, monkeypatch):
    out = tmp_path / "p.npz"
    out.write_bytes(b"a probe that runs have used")

    def no_reading(*args, **kwargs):
        raise AssertionError("the replay files were read")

    monkeypatch.setattr(probe, "build_probe", no_reading)
    monkeypatch.setattr(probe, "_read_episode", no_reading)
    with pytest.raises(SystemExit, match="exists; pass --force"):
        probe.main(["--run", str(tmp_path / "no_such_run"), "--out", str(out)])
    assert out.read_bytes() == b"a probe that runs have used"


def test_the_cli_writes_the_probe_and_prints_its_sha(tmp_path, capsys):
    run, files = make_run(tmp_path / "run", [20] * 8)
    out = tmp_path / "probes" / "p.npz"
    probe.main(["--run", str(run), "--n", "12", "--episodes", "3", "--seed", "1", "--out", str(out)])
    text = capsys.readouterr().out
    loaded, sha = probe.load_probe(out)
    assert f"sha256 {sha}" in text.splitlines() and sha == hashlib.sha256(out.read_bytes()).hexdigest()
    assert (loaded["meta"]["n"], loaded["meta"]["episodes"], loaded["meta"]["seed"]) == (12, 3, 1)
    assert all(fn.name in text for fn in files[:3] + files[-1:])  # the skipped files are named
    assert "not git-ignored" in text  # tmp_path is outside student_rl/probes/

    probe.main(["--run", str(run), "--n", "12", "--episodes", "3", "--seed", "2", "--out", str(out), "--force"])
    assert probe.load_probe(out)[0]["meta"]["seed"] == 2
    with pytest.raises(SystemExit, match="^error: .*at least episodes"):
        probe.main(["--run", str(run), "--n", "2", "--episodes", "3", "--out", str(tmp_path / "q.npz")])
    assert not (tmp_path / "q.npz").exists()
    assert probe.parse_args(["--run", "x"]).out == probe.DEFAULT_PROBE  # parsed only, nothing written


def test_probe_files_are_git_ignored_where_the_cli_writes_them():
    ignored = (PROJECT_ROOT / ".gitignore").read_text().splitlines()
    assert "student_rl/probes/*.npz" in ignored
    assert probe.PROBES_DIR == PROJECT_ROOT / "student_rl" / "probes"
    for path in (probe.DEFAULT_PROBE, *(probe.HERE / p for p in probe.RANDOM_PROBES.values())):
        assert path.parent == probe.PROBES_DIR and path.suffix == ".npz"


# ============================================================
# Cross-checks against DrM's replay (DrM/replay_buffer.py; CPU)
# ============================================================

@pytest.fixture()
def replay_buffer(monkeypatch):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(2)
    monkeypatch.syspath_prepend(str(ROOT / "DrM"))
    import replay_buffer

    return replay_buffer


def test_the_files_the_replay_deletes_next_are_never_read(tmp_path, replay_buffer):
    """A resumed trainer's replay loads the newest files until it is full, so the 2 oldest files on
    disk are stale (never loaded, never deleted); when the next episode arrives it deletes the
    oldest by name of the files it loaded, the 3rd oldest on disk. The probe skips all three."""
    run, files = make_run(tmp_path / "run", [10] * 7)
    for k, fn in enumerate(files):
        os.utime(fn, ns=(MTIME0 - k * 60 * 10**9,) * 2)  # modification times the other way round
    replay = replay_buffer.ReplayBuffer(run / "buffer", max_size=50, num_workers=1, nstep=1, discount=0.99,
                                        fetch_every=1, save_snapshot=True)
    replay._try_fetch()
    assert replay._episode_fns == files[2:]  # 5 episodes of 10 fill it

    new = run / "buffer" / file_name(7, 7, 10)
    save_episode(episode(10, 7), new)
    p = probe.build_probe(run, n=8, episodes=4)
    replay._samples_since_last_fetch = replay._fetch_every
    replay._try_fetch()  # loads the new episode and deletes one to make room
    assert [fn for fn in files if not fn.exists()] == [files[2]]
    assert replay._episode_fns == files[3:] + [new]
    assert p["meta"]["skipped"] == {"oldest": [fn.name for fn in files[:3]], "newest": [new.name]}
    assert p["meta"]["files"] == [fn.name for fn in files[3:]]


def test_a_probe_row_is_the_triple_the_replay_gives_the_agent(tmp_path, monkeypatch, replay_buffer):
    """DrM's replay (nstep 1) samples (observation[idx-1], action[idx], observation_sensor[idx-1]),
    idx in 1..len-1; every probe row satisfies the same relations. The replay's draws come from a
    local generator: the global random states are never used."""
    run, _ = make_run(tmp_path / "run", [10] * 6)
    replay = replay_buffer.ReplayBuffer(run / "buffer", max_size=10_000, num_workers=1, nstep=1, discount=0.99,
                                        fetch_every=1000, save_snapshot=True)
    gen = np.random.default_rng(0)
    with monkeypatch.context() as m:
        m.setattr(replay_buffer.random, "choice", lambda seq: seq[int(gen.integers(len(seq)))])
        m.setattr(replay_buffer.np.random, "randint", lambda low, high: int(gen.integers(low, high)))
        samples = [replay._sample() for _ in range(300)]
    replay_rows = np.array([(obs[0, 0, 1], obs[0, 0, 0], sensor[0], action[0], sensor[1], action[1])
                            for obs, action, _, _, _, sensor, _ in samples])
    p = probe.build_probe(run, n=12, episodes=2)
    for rows in (replay_rows, rows_of(p)):
        file_id, t_obs, t_sensor, t_action, id_sensor, id_action = rows.T
        assert (t_obs == t_sensor).all() and (t_action == t_sensor + 1).all()
        assert (id_sensor == file_id).all() and (id_action == file_id).all()
        assert t_action.min() >= 1 and t_action.max() <= 10
    assert set(replay_rows[:, 3].astype(int).tolist()) == set(range(1, 11))  # the replay covers 1..len-1 too
    assert samples[0][0].shape == p["observation"].shape[1:] and samples[0][5].shape == p["observation_sensor"].shape[1:]


def _with_replay_size(run: Path, name: str = "config.json", **values) -> None:
    """A config file of the run with its config.json's keys plus `values`."""
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    (run / name).write_text(json.dumps({**cfg, **values}), encoding="utf-8")


def test_with_stale_files_the_files_the_replay_deletes_next_are_never_read(tmp_path, replay_buffer):
    """The resumed worker's replay (replay_buffer_size 60, from the run's latest config_resume_*.json) holds
    the newest 6 of 9 files of 10 transitions: 3 stale files, so the file it deletes next is the 4th oldest,
    the first file the plain max(3, 5%) skip would read. A 10th file arrives and is not fetched yet. The
    probe skips the files before the window that ends with the newest file (4, the next victim included)
    plus the window's oldest max(3, 5%), so the next three evictions hit none of the files it reads."""
    run, files = make_run(tmp_path / "run", [10] * 9)
    _with_replay_size(run, replay_buffer_size=1000, replay_buffer_num_workers=1)  # the first process's
    _with_replay_size(run, "config_resume_20261221_010203.json", replay_buffer_size=60, replay_buffer_num_workers=1)
    replay = replay_buffer.ReplayBuffer(run / "buffer", max_size=60, num_workers=1, nstep=1, discount=0.99,
                                        fetch_every=1, save_snapshot=True)
    replay._try_fetch()
    assert replay._episode_fns == files[3:]  # files 0-2 are stale: never loaded, never deleted
    assert probe._oldest_skipped(10) == 3  # the plain rule would read files[3] first: the next victim
    save_episode(episode(10, 9), run / "buffer" / file_name(9, 9, 10))

    meta = probe.build_probe(run, n=4, episodes=2)["meta"]
    assert meta["replay_window"] == {"replay_buffer_size": 60, "config": "config_resume_20261221_010203.json",
                                     "files": 6, "stale": [fn.name for fn in files[:4]]}
    assert meta["skipped"] == {"oldest": [fn.name for fn in files[:7]], "newest": [file_name(9, 9, 10)]}
    assert meta["files"] == [fn.name for fn in files[7:]]

    victims = []
    for k in range(9, 12):  # file 9 is fetched, then files 10 and 11 arrive
        if k > 9:
            save_episode(episode(10, k), run / "buffer" / file_name(k, k, 10))
        before = set(replay._episode_fns)
        replay._samples_since_last_fetch = replay._fetch_every
        replay._try_fetch()
        victims += sorted(before - set(replay._episode_fns))
    assert victims == files[3:6] and not any(fn.exists() for fn in victims)
    assert not {fn.name for fn in victims} & set(meta["files"])


def test_without_a_usable_replay_size_the_oldest_of_all_files_are_skipped(tmp_path):
    run, files = make_run(tmp_path / "run", [10] * 9)  # its config.json has no replay_buffer_size
    names = [fn.name for fn in files]
    for values in ({}, {"replay_buffer_size": 0}, {"replay_buffer_size": "x"},
                   {"replay_buffer_size": 60, "replay_buffer_num_workers": 2},  # files split between workers
                   {"replay_buffer_size": 5}):  # not even the newest file fits: not this buffer's size
        _with_replay_size(run, "config_resume_20261221_000000.json", **values)
        meta = probe.build_probe(run, n=2, episodes=1)["meta"]
        assert meta["replay_window"] is None and meta["skipped"]["oldest"] == names[:3], values
    (run / "config_resume_20261221_000000.json").unlink()
    _with_replay_size(run, replay_buffer_size=1000)  # config.json; every file fits: nothing is stale
    meta = probe.build_probe(run, n=2, episodes=1)["meta"]
    assert meta["replay_window"] == {"replay_buffer_size": 1000, "config": "config.json", "files": 9, "stale": []}
    assert meta["skipped"]["oldest"] == names[:3]
    (run / "buffer" / "episode.npz").write_bytes(b"a name the replay cannot read")  # the newest by name
    meta = probe.build_probe(run, n=2, episodes=1)["meta"]
    assert meta["replay_window"] is None and meta["skipped"]["newest"] == ["episode.npz"]
