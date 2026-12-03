"""Trunks and branches (xp9/branch9.py): a branch equals a full run with the flipped schedule; plan and outputs."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT / "xp9", ROOT):
    sys.path.insert(0, str(p))

import branch9 as B  # noqa: E402
import xp9 as X  # noqa: E402

DATA = X.synthetic_cifar("cpu", n_train=600, n_val=100, n_test=300)
ATK = {"attack": "corner", "poison_frac": 1.0, "n_attackers": 3, "onset": 3, "end": 8, "target": 0}


def job(trunk: str, points=(2, 5), k=3, tail=2, **atk) -> B.Job:
    cfg = B._trunk_cfg(f"t_{trunk}", 7, trunk, atk or {"attack": "none"}, "test", "c", n_blocks=12, block_len=3)
    return B.Job(f"t_{trunk}", 0, trunk, cfg, tuple(points), k, tail, "train", "c")


@pytest.mark.parametrize("trunk", ["off", "on"])
def test_trunk_and_branches_equal_full_runs(trunk):
    j = job(trunk, **ATK)
    blocks, gains = B.simulate_job(j, DATA, "cpu")
    w_t = int(trunk == "on")
    cols = X.INPUTS + ["W", "W_prev", "y_clean_acc", "y_clean_loss", "y_atk", "y_u"]
    full = pd.DataFrame(X.simulate(j.cfg, DATA, "cpu", schedule=[w_t] * 12)[0])
    tr = blocks[blocks.branch == -1].reset_index(drop=True)
    pd.testing.assert_frame_equal(tr[cols], full[cols])
    for b in j.points:
        sched = [w_t] * 12
        for i in range(b, b + j.k):
            sched[i] = 1 - w_t
        ref = pd.DataFrame(X.simulate(j.cfg, DATA, "cpu", schedule=sched)[0])
        br = blocks[blocks.branch == b].reset_index(drop=True)
        assert br.block.tolist() == list(range(b, b + j.horizon))
        pd.testing.assert_frame_equal(br[cols], ref.loc[b: b + j.horizon - 1, cols].reset_index(drop=True))
        g = gains.set_index("branch").loc[b]
        assert g.G == pytest.approx((br.y_u.to_numpy() - tr.y_u.to_numpy()[b: b + j.horizon]).mean())
        assert g.G_K == pytest.approx((br.y_u.to_numpy()[: j.k] - tr.y_u.to_numpy()[b: b + j.k]).mean())
        assert g.switch == ("on" if trunk == "off" else "off")


def test_branch_is_truncated_at_the_end_of_the_run():
    j = job("off", points=(9,), k=3, tail=2)  # 9 + 5 > 12: 3 blocks only
    blocks, gains = B.simulate_job(j, DATA, "cpu")
    assert blocks[blocks.branch == 9].block.tolist() == [9, 10, 11]
    assert gains.horizon.iloc[0] == 3 and gains.n_compared.iloc[0] == 3


def test_snapshot_restore_round_trip():
    sim = X.Sim(job("on", **ATK).cfg, DATA, "cpu")
    for b in range(3):
        sim.block(b, 1, lambda r: 1)
    snap = sim.snapshot()
    a = [sim.block(b, 1, lambda r: 1) for b in range(3, 6)]
    sim.restore(snap)
    c = [sim.block(b, 1, lambda r: 1) for b in range(3, 6)]
    assert a == c


def test_full_plan():
    man, jobs = B.plan()
    assert len(man) == 144 and len(jobs) == 288 and sum(len(j.points) for j in jobs) == 2304
    assert len({j.job for j in jobs}) == 288
    assert all(j.cfg.defense == "multikrum" and j.cfg.p == (1.0 if j.trunk == "on" else 0.0) for j in jobs)
    by = {}
    for j in jobs:
        by.setdefault(j.setup, []).append(j)
    for s, (a, b) in by.items():  # both trunks of a setup: same seed, attack and branch points
        assert a.points == b.points and replace(a.cfg, run="", p=0.0) == replace(b.cfg, run="", p=0.0)
    for _, s in man.iterrows():
        pts = B.branch_points(s)
        assert len(pts) == 8 and len(set(pts)) == 8
        assert min(pts) >= B.FIRST_POINT and max(pts) <= X.N_BLOCKS - B.HORIZON
        if s.attack != "none":
            near = [p for p in pts if s.onset - 3 <= p <= s.onset + 20]
            assert len(near) >= 4
    # same setups, seeds and splits as data9
    import data9 as D
    pd.testing.assert_frame_equal(man, D.setups())


def test_pilot_plan():
    man, jobs = B.plan(pilot=True)
    assert [j.job for j in jobs] == [f"{c}_{t}" for c in B.PILOT_SETUPS for t in B.TRUNKS]
    assert all(j.points == B.PILOT_POINTS and j.cfg.seed == B.PILOT_SEED for j in jobs)
    c = next(j for j in jobs if j.job == "c8of8_3_on").cfg
    # its trunk must equal pilot run D3_c8of8_3_s0_p1_sg0_multikrum (same seed, attack, defense)
    import pilot9 as P
    d3 = next(r for r in P.plan("D3") if r.run == "D3_c8of8_3_s0_p1_sg0_multikrum")
    keep = ("seed", "attack", "poison_frac", "n_attackers", "onset", "end", "target", "defense", "p", "n_blocks",
            "block_len", "sigma")
    assert {k: getattr(c, k) for k in keep} == {k: getattr(d3, k) for k in keep}


def test_smoke_end_to_end(tmp_path):
    man, jobs = B.plan(smoke=True)
    (tmp_path / "runs").mkdir()
    for j in jobs[:2]:
        r = B.run_job(j, str(tmp_path), synthetic=True)
        assert r["status"] == "done", r["error"]
    B.merge(tmp_path)
    g = pd.read_csv(tmp_path / "gains.csv")
    assert len(g) == 6 and set(g.switch) == {"on", "off"} and np.isfinite(g.G).all()
    s = json.loads((tmp_path / "runs" / f"{jobs[0].job}.json").read_text())
    assert s["n_branches"] == 3 and s["diverged"] == 0
