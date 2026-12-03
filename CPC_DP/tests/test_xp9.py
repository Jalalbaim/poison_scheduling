"""xp9: defense rule, per-worker gradients, triggers, logging schedule, order of operations, reproducibility, pilot plan.

Small CPU runs on random data with the CIFAR shapes (no download):
    ../.venv/Scripts/python -m pytest tests/test_xp9.py -q
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "xp9" if (HERE / "xp9").is_dir() else HERE))  # local: CPC_DP/xp9/; Kaggle: flat
import data9 as D  # noqa: E402
import pilot9 as P  # noqa: E402
import xp9 as X  # noqa: E402

DATA = X.synthetic_cifar("cpu", n_train=600, n_val=100, n_test=300)
ATK = {"attack": "corner", "poison_frac": 0.5, "n_attackers": 3, "onset": 2, "end": 4, "target": 0}


def cfg(**over) -> X.Run9:
    base = {"run": "t", "seed": 1, "p": 0.5, "schedule_seed": 3, "sigma": 0.03, "n_blocks": 6, "block_len": 3}
    return X.Run9(**{**base, **over})


def run(c: X.Run9, **kw) -> pd.DataFrame:
    return pd.DataFrame(X.simulate(c, DATA, "cpu", **kw)[0])


# ----------------------------------------------------------------------------- pieces
def test_param_count():
    assert sum(p.numel() for p in X.ConvNet().parameters()) == 411_786


def test_aggregate():
    g = torch.randn(16, 50) * 10  # every norm > 1
    assert torch.equal(X.aggregate(g, 0, 1.0, 0.5, torch.ones(50)), g.mean(0))  # off: plain average, no noise
    clipped = g / g.norm(dim=1, keepdim=True)
    assert torch.allclose(X.aggregate(g, 1, 1.0, 0.0, torch.zeros(50)), clipped.mean(0), atol=1e-6)
    z = torch.zeros(16, 50)  # noise std = sigma * C / n
    assert torch.allclose(X.aggregate(z, 1, 2.0, 0.8, torch.ones(50)), torch.full((50,), 0.8 * 2.0 / 16))
    small = torch.full((16, 4), 0.1)  # norm 0.2 < C: left unclipped
    assert torch.allclose(X.aggregate(small, 1, 1.0, 0.0, torch.zeros(4)), small.mean(0))


def test_worker_grads_match_autograd():
    m = X.FlatModel(0, torch.device("cpu"))
    x, y = DATA.x_train[:128].view(16, 8, 3, 32, 32), DATA.y_train[:128].view(16, 8)
    G, per = m.worker_grads(x, y)
    assert G.shape == (16, m.d) and per.shape == (16, 8)
    for w in (0, 7, 15):
        mod = X.ConvNet()
        mod.load_state_dict({n: p.clone() for n, p in m.params.items()})
        loss = torch.nn.functional.cross_entropy(mod(x[w]), y[w])
        loss.backward()
        ref = torch.cat([p.grad.flatten() for p in mod.parameters()])
        assert torch.allclose(G[w], ref, rtol=1e-4, atol=1e-5)
        assert torch.isclose(per[w].mean(), loss.detach(), rtol=1e-5)


def test_stamp():
    x = torch.zeros(2, 3, 32, 32)
    w = X.white("cpu").expand(2, 3, 4, 4)
    c = X.stamp(x, "corner")
    assert torch.allclose(c[..., 27:31, 27:31], w)
    outside = torch.ones(32, 32, dtype=torch.bool)
    outside[27:31, 27:31] = False
    assert (c[..., outside] == 0).all()
    p = X.stamp(x, "patch")
    assert torch.allclose(p[..., 3:7, 5:9], w)
    assert torch.isclose(p.abs().sum(), w.abs().sum())  # nothing else is stamped
    assert (x == 0).all()  # the input is not modified


def test_config_checks():
    with pytest.raises(ValueError):
        cfg(p=1.5)
    with pytest.raises(ValueError):
        cfg(attack="none", n_attackers=2)
    with pytest.raises(ValueError):
        cfg(**{**ATK, "end": 6})  # outside the 6 blocks
    with pytest.raises(ValueError):
        cfg(attack="flip", poison_frac=0.5, n_attackers=1, onset=1, end=2, target=3, flip_source=3)


def test_schedule():
    assert cfg(p=0.0).schedule() == [0] * 6
    assert cfg(p=1.0).schedule() == [1] * 6
    assert abs(np.mean(cfg(p=0.3, n_blocks=20_000).schedule()) - 0.3) < 0.02
    assert cfg(**ATK).schedule() == cfg().schedule()  # W never depends on the attack


# ----------------------------------------------------------------------------- runs
def test_reproducible():
    pd.testing.assert_frame_equal(run(cfg(**ATK)), run(cfg(**ATK)))


def test_logged_schedule_and_columns():
    c = cfg(**ATK)
    r = run(c)
    assert r.W.tolist() == c.schedule() and (r.prop == c.p).all()
    assert r.W_prev.tolist() == [0] + c.schedule()[:-1]
    assert r.u_active.tolist() == [0, 0, 1, 1, 1, 0]
    assert set(X.INPUTS) <= set(r.columns) and r[X.INPUTS].notna().all().all()
    assert r.y_atk.notna().all() and run(cfg()).y_atk.isna().all()


def test_signals_precede_the_decision():
    """Row b's X depends on W_0..W_{b-1} only: two schedules first differing at block 3 give the same X up to
    block 3, and different X from block 4."""
    s1, s2 = [0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1]
    r1, r2 = run(cfg(), schedule=s1), run(cfg(), schedule=s2)
    pd.testing.assert_frame_equal(r1.loc[:3, X.INPUTS], r2.loc[:3, X.INPUTS])
    assert not np.allclose(r1.loc[4, X.INPUTS].astype(float), r2.loc[4, X.INPUTS].astype(float))
    assert r2.W.tolist() == s2


def test_attack_changes_nothing_before_onset():
    """Attackers behave honestly outside the window, and the data stream does not depend on the attack."""
    r0, r1 = run(cfg()), run(cfg(**ATK))
    cols = X.INPUTS + ["W", "y_clean_acc", "y_clean_loss"]
    pd.testing.assert_frame_equal(r0.loc[:1, cols], r1.loc[:1, cols])
    assert not np.allclose(r0.loc[2, X.SIGNALS].astype(float), r1.loc[2, X.SIGNALS].astype(float))


def test_flip_attack_runs():
    c = cfg(attack="flip", poison_frac=0.5, n_attackers=1, onset=1, end=3, target=9, flip_source=1)
    rows, summary, _ = X.simulate(c, DATA, "cpu")
    assert len(rows) == 6 and np.isfinite(summary["y_final_atk"])


def test_summary_and_fine_log():
    rows, s, fine = X.simulate(cfg(**ATK, fine=True), DATA, "cpu")
    assert s["J"] == pytest.approx(s["y_final_clean_acc"] - s["y_final_atk"])
    assert s["defended_share"] == pytest.approx(np.mean([r["W"] for r in rows]))
    assert [f["step"] for f in fine] == [9, 12, 15, 18]  # end of blocks 2..5 (block_len 3 < FINE_EVERY)
    s0 = X.simulate(cfg(), DATA, "cpu")[1]
    assert s0["J"] == pytest.approx(s0["y_final_clean_acc"])  # no attack: J = clean accuracy


def test_policy_sees_only_observables():
    seen = []

    def policy(history, b):
        seen.append([set(h) for h in history])
        return b % 2

    rows = X.simulate(cfg(**ATK), DATA, "cpu", policy=policy)[0]
    assert [r["W"] for r in rows] == [0, 1, 0, 1, 0, 1]
    hidden = ("y_", "u_", "attack", "onset", "end", "target", "flip_source", "n_attackers", "poison_frac")
    for hist in seen:
        for keys in hist:
            assert not any(k.startswith(hidden) for k in keys)
    assert len(seen[3]) == 4 and "x_val_acc_pre" in seen[0][0] and "W" not in seen[0][-1]


# ----------------------------------------------------------------------------- pilot plan
def test_pilot_plan():
    A, B, C = P.plan("A"), P.plan("B"), P.plan("C", sigma=0.03)
    assert (len(A), len(B), len(C)) == (8, 20, 32)
    assert len({r.run for r in A + B + C}) == 60
    assert all(r.p == 0 for r in A) and all(r.p == 1 for r in B) and sorted({r.p for r in C}) == list(P.P_C)
    assert sorted({r.sigma for r in B}) == list(P.SIGMAS)
    assert all(r.fine == (r.attack != "none") for r in A) and not any(r.fine for r in B + C)
    assert {r.seed for r in A} == {r.seed for r in C} == {P.SEED0, P.SEED0 + 1}
    assert all(r.n_blocks == X.N_BLOCKS and r.block_len == X.BLOCK_LEN for r in A + B + C)
    with pytest.raises(ValueError):
        P.plan("C")
    smoke = P.plan("A", smoke=True)
    assert len(smoke) == 4 and all(r.n_blocks == 8 for r in smoke)


def test_pilot_smoke_end_to_end(tmp_path):
    c = replace(P.plan("A", smoke=True)[1], run="smoke")  # strong attack, 8 blocks of 4 steps
    (tmp_path / "runs").mkdir()
    res = P.run_one(c, str(tmp_path), synthetic=True)
    assert res["status"] == "done", res["error"]
    P.merge(tmp_path)
    assert len(pd.read_parquet(tmp_path / "blocks.parquet")) == 8
    assert len(pd.read_csv(tmp_path / "runs.csv")) == 1 and (tmp_path / "fine.parquet").exists()


# ----------------------------------------------------------------------------- ground-truth plans
def test_plan_schedules():
    base = cfg(p=0.5, n_blocks=40)
    w = base.schedule()
    on, off, on30 = (replace(base, plan=pl, plan_start=7).schedule() for pl in ("on", "off", "on30"))
    assert on[:7] == off[:7] == on30[:7] == w[:7]  # the logged schedule before the plan
    assert on[7:] == [1] * 33 and off[7:] == [0] * 33 and on30[7:] == [1] * 30 + [0] * 3
    for bad in ({"plan": "on", "plan_start": 0}, {"plan": "on", "plan_start": 40}, {"plan": "x", "plan_start": 3},
                {"plan_start": 3}):
        with pytest.raises(ValueError):
            replace(base, **bad)


def test_ground_truth_run_equals_logged_run_before_the_plan():
    """Same seed, same schedule before b0: every column is identical before b0; the plan applies from b0."""
    logged = cfg(**ATK, p=0.5)
    gt = replace(logged, plan="on", plan_start=3)
    a, b = run(logged), run(gt)
    cols = X.INPUTS + ["W", "W_prev", "y_clean_acc", "y_clean_loss", "y_atk", "prop"]
    pd.testing.assert_frame_equal(a.loc[:2, cols], b.loc[:2, cols])
    assert b.W.tolist()[3:] == [1, 1, 1] and b.prop.iloc[3:].isna().all()
    pd.testing.assert_frame_equal(a.loc[:3, X.INPUTS], b.loc[:3, X.INPUTS])  # row b0's X precedes W_b0


# ----------------------------------------------------------------------------- full data plan
def test_data_plan():
    man, runs = D.plan()
    log = [r for r in runs if r.stage == "logged"]
    gt = [r for r in runs if r.stage == "gt"]
    assert (len(man), len(log), len(gt), len(runs)) == (144, 720, 132, 852)
    assert len({r.run for r in runs}) == 852
    assert man.split.value_counts().to_dict() == {"train": 72, "val": 36, "test": 36}
    assert (man[man.attack != "none"].groupby("config").size() == 4).all() and man.config.nunique() == 25
    att = man[man.attack != "none"]
    assert set(att.n_attackers) == {1, 3, 5} and (att.flip_source != att.target).all()
    assert ((att.onset >= 5) & (att.end <= X.N_BLOCKS - 1) & (att.onset <= att.end)).all()
    short = att[att.duration == "short"]
    assert ((short.end - short.onset) == 29).all() and (att[att.duration == "persistent"].end == 419).all()
    # every setup at every p, sharing seed and attack; schedules differ across p
    by = pd.DataFrame([{"seed": r.seed, "p": r.p, "onset": r.onset, "target": r.target, "ss": r.schedule_seed}
                       for r in log])
    assert all(sorted(g) == list(D.P_LOG) for g in by.groupby("seed").p.apply(list))
    assert (by.groupby("seed")[["onset", "target"]].nunique() == 1).all().all() and by.ss.nunique() == 720
    # ground truth: test setups only; always on, or the p = 0.2 logged run's schedule then a plan
    test_seeds = set(man[man.split == "test"].seed)
    assert {r.seed for r in gt} == test_seeds
    assert sum(r.p == 1.0 and not r.plan for r in gt) == 36
    planned = [r for r in gt if r.plan]
    assert len(planned) == 96 and all(r.p == D.GT_BASE_P for r in planned)
    twin = {(r.seed, r.p): r for r in log}
    for r in planned:
        lg = twin[(r.seed, r.p)]
        assert r.schedule_seed == lg.schedule_seed and r.schedule()[:r.plan_start] == lg.schedule()[:r.plan_start]
        if r.attack != "none":
            assert r.plan_start == r.onset
    # parts: disjoint and complete
    parts = [runs[k::3] for k in range(3)]
    assert sum(len(p) for p in parts) == 852 and len({r.run for p in parts for r in p}) == 852


def test_data_smoke_end_to_end(tmp_path):
    man, runs = D.plan(smoke=True)
    assert len(man) == 4 and len(runs) == 4 * 5 + 4 + 3 * 3 + 2
    (tmp_path / "runs").mkdir()
    for r in (runs[0], next(r for r in runs if r.plan == "on30")):
        res = P.run_one(r, str(tmp_path), synthetic=True)
        assert res["status"] == "done", res["error"]
    P.merge(tmp_path)
    s = pd.read_csv(tmp_path / "runs.csv")
    assert len(s) == 2 and set(s.stage) == {"logged", "gt"}


# ----------------------------------------------------------------------------- Krum comparison, pilot 2
def test_aggregate_krum():
    g = torch.randn(16, 50, generator=torch.Generator().manual_seed(0))
    g[13:] += 10.0  # 3 outliers
    noise = torch.randn(50)
    out = X.aggregate(g, 1, 1.0, 0.5, noise, "krum")
    hit = [i for i in range(16) if torch.equal(out, g[i])]
    assert len(hit) == 1 and hit[0] < 13  # one honest worker's gradient, no noise added
    assert torch.equal(X.aggregate(g, 0, 1.0, 0.5, noise, "krum"), g.mean(0))
    with pytest.raises(ValueError):
        cfg(defense="median")


def test_krum_run():
    r = run(cfg(**ATK, defense="krum", p=1.0))
    assert (r.W == 1).all() and (r.defense == "krum").all() and np.isfinite(r.y_clean_acc).all()
    assert not np.allclose(r.y_clean_acc, run(cfg(**ATK, p=1.0)).y_clean_acc)


def test_pilot_plan_d():
    D = P.plan("D")
    assert len(D) == 17 and len({r.run for r in D}) == 17
    assert not {r.run for r in D} & {r.run for r in P.plan("A") + P.plan("B")}
    assert sum(r.defense == "krum" for r in D) == 5 and all(r.p == 1 for r in D if r.defense == "krum")
    off = [r for r in D if r.p == 0]
    assert {r.condition for r in off} == set(P.WEAKER) and all(r.fine for r in off)
    assert all(r.n_attackers == 1 and r.end == X.N_BLOCKS - 1 for r in D if r.condition in P.WEAKER)
    assert [r.k_poisoned for r in off] == [1, 2, 2]
    assert {r.seed for r in D} == {P.SEED0}


def test_aggregate_multikrum():
    g = torch.randn(16, 50, generator=torch.Generator().manual_seed(1))
    g[13:] += 10.0  # 3 outliers
    out = X.aggregate(g, 1, 1.0, 0.5, torch.randn(50), "multikrum")
    # the average of m = n - 2f - 3 = 7 honest gradients, no noise: equal to the mean of some 7 of the 13 honest ones
    from itertools import combinations

    from krum.primitives.aggregators.multikrum import MultiKrum
    honest = g[:13]
    order = (honest - out).norm(dim=1).argsort()
    assert any(torch.allclose(out, honest[list(c)].mean(0), atol=1e-5) for c in combinations(order[:10].tolist(), 7))
    assert torch.equal(out, MultiKrum.aggregate(g, n=16, f=3))


def test_pilot_plan_d2():
    D, D2 = P.plan("D"), P.plan("D2")
    clip = [r for r in D if r.defense == "clipnoise"]
    assert len(D2) == 17 and [r.run for r in D2[:12]] == [r.run for r in clip]
    mk = D2[12:]
    assert all(r.defense == "multikrum" and r.p == 1 and r.stage == "D" for r in mk)
    assert [r.condition for r in mk] == list(P.KRUM_D) and all(r.run.endswith("_multikrum") for r in mk)
    assert not {r.run for r in mk} & {r.run for r in D}


def test_aggregate_multikrum13():
    g = torch.randn(16, 50, generator=torch.Generator().manual_seed(2))
    g[13:] += 10.0  # 3 outliers: m = n - f = 13 keeps exactly the 13 honest gradients
    out = X.aggregate(g, 1, 1.0, 0.5, torch.randn(50), "multikrum13")
    assert torch.allclose(out, g[:13].mean(0), atol=1e-5)


def test_pilot_plan_d3():
    D3 = P.plan("D3")
    assert len(D3) == 19 and len({r.run for r in D3}) == 19
    assert all(r.stage == "D3" and r.seed == P.SEED0 and r.sigma == 0 for r in D3)
    heavy = [r for r in D3 if r.condition in P.HEAVY]
    assert len(heavy) == 15 and {(r.p, r.defense) for r in heavy} == {(0.0, "clipnoise"), (1.0, "multikrum"),
                                                                       (1.0, "multikrum13")}
    rec = [r for r in D3 if r.plan]
    assert [(r.condition, r.defense, r.plan, r.plan_start, r.p) for r in rec] == [
        ("none", d, "off", P.RECOVER_AT, 1.0) for d in P.MK]
    s = rec[0].schedule()
    assert s[:P.RECOVER_AT] == [1] * P.RECOVER_AT and s[P.RECOVER_AT:] == [0] * (X.N_BLOCKS - P.RECOVER_AT)
    old = {r.run for st in ("A", "B", "D", "D2") for r in P.plan(st, sigma=0.03 if st == "C" else None)}
    assert not {r.run for r in D3} & old


def test_recovery_run_equals_always_on_before_switch_off():
    on = cfg(p=1.0, defense="multikrum")
    rec = replace(on, plan="off", plan_start=3)
    a, b = run(on), run(rec)
    cols = X.INPUTS + ["W", "y_clean_acc", "y_clean_loss"]
    pd.testing.assert_frame_equal(a.loc[:2, cols], b.loc[:2, cols])
    assert b.W.tolist()[3:] == [0] * (len(b) - 3) and a.W.tolist()[3:] == [1] * (len(a) - 3)


def test_data_runs_use_multikrum():
    _, runs = D.plan()
    assert {r.defense for r in runs} == {"multikrum"} and {r.sigma for r in runs} == {0.0}


def test_pilot_plan_c2():
    C2 = P.plan("C2")
    assert len(C2) == 12 and len({r.run for r in C2}) == 12
    assert {(r.condition, r.p) for r in C2} == {(c, p) for c in P.C2_CONDS for p in P.P_C}
    assert all(r.defense == "multikrum" and r.stage == "C2" and r.seed == P.SEED0 and not r.plan for r in C2)
    old = {r.run for st in ("A", "B", "D", "D2", "D3") for r in P.plan(st)}
    assert not {r.run for r in C2} & old


def test_block_score_and_mean_outcome():
    c = cfg(**ATK, p=0.5, defense="multikrum")
    rows, summary, _ = X.simulate(c, DATA, "cpu")
    b = pd.DataFrame(rows)
    assert np.allclose(b.y_u, b.y_clean_acc - b.y_atk.fillna(0.0))
    assert summary["J_mean"] == pytest.approx(b.y_u.mean()) and np.isnan(summary["J_mean_from_plan"])
    g_rows, gt, _ = X.simulate(replace(c, plan="off", plan_start=3), DATA, "cpu")
    assert gt["J_mean_from_plan"] == pytest.approx(pd.DataFrame(g_rows).y_u.iloc[3:].mean())
