"""xp9 learning + live (learn9.py, live9.py): bank and gain labels from real short trunk + branch runs, causality,
live inference = offline inference, a never-defending live run = the off trunk bit for bit, the hold rule."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "xp9" if (HERE / "xp9").is_dir() else HERE))  # local: CPC_DP/xp9/; Kaggle: flat
sys.path.insert(0, str(HERE))
import branch9 as B  # noqa: E402
import learn9 as L  # noqa: E402
import live9 as V  # noqa: E402
import xp9 as X  # noqa: E402

N, KK, HH = 12, 3, 5  # blocks per run, flipped blocks, horizon in these tests (branch9 smoke plan)
DEV = "cpu"
DATA = X.synthetic_cifar(DEV, n_train=600, n_val=100, n_test=300)


@pytest.fixture(scope="module", autouse=True)
def short_constants():
    old = L.K, L.H
    L.K, L.H = KK, HH
    yield
    L.K, L.H = old


@pytest.fixture(scope="module")
def data(short_constants):
    """The 3 smoke setups of branch9 (corner, flip, none) as train / val / test, both trunks, 3 branches each."""
    man, jobs = B.plan(smoke=True)
    split = dict(zip(man.setup, ("train", "val", "test")))
    man = man.assign(split=man.setup.map(split))
    blocks, gains = [], []
    for j in jobs:
        j = replace(j, split=split[j.setup])
        b, g = B.simulate_job(j, DATA, DEV)
        blocks.append(b)
        gains.append(g)
    return pd.concat(blocks, ignore_index=True), man, pd.concat(gains, ignore_index=True), jobs


def bank_of(data):
    df, man, gains, _ = data
    return L.build_bank(df[["setup", "trunk", "branch", "block", "W", *L.INPUTS, "y_clean_acc", "y_u"]], man, gains,
                        n=N, h=HH)


def test_bank(data):
    df, man, gains, _ = data
    bank = bank_of(data)
    assert bank.x.shape == (3 * 2 * 4, N, len(L.INPUTS)) and L.INPUTS == X.INPUTS
    assert len(bank.labels) == 3 * 2 * 3
    for r in bank.labels.itertuples():
        tr, br = r.traj, r.branch
        assert np.array_equal(bank.x[br, :r.t + 1], bank.x[tr, :r.t + 1])  # same history up to the signals of t
        assert np.array_equal(bank.W[br, :r.t], bank.W[tr, :r.t]) and bank.W[br, r.t] == 1 - r.trunk
        m = min(HH, N - r.t)
        assert bank.n_valid[br] == r.t + m
        if KK < m:
            assert bank.W[br, r.t + KK] == r.trunk
        u = bank.y[..., 0] - bank.y[..., 1]
        g = (u[br, r.t:r.t + m].mean() - u[tr, r.t:r.t + m].mean()) * (1 if r.trunk == 0 else -1)
        assert np.isclose(r.gain, g)
        G = gains.set_index(["setup", "trunk", "branch"]).G.loc[(r.setup, "on" if r.trunk else "off", r.t)]
        assert np.isclose(r.gain, G * (1 if r.trunk == 0 else -1), atol=1e-6)
    # attack success: y[..., 1] = acc - y_u = y_atk for attacked runs, 0 without attack
    raw = df[(df.branch == -1)].sort_values(["setup", "trunk", "block"])
    for (s, t), g in raw.groupby(["setup", "trunk"]):
        i = bank.meta.index[(bank.meta.setup == s) & (bank.meta.trunk == int(t == "on")) & (bank.meta.t_branch == -1)]
        assert np.allclose(bank.y[i[0], :, 1], g.y_atk.fillna(0).to_numpy(), atol=1e-6)
    assert set(bank.meta.split) == {"train", "val", "test"}


def test_norm_row_equals_enc(data):
    bank = bank_of(data)
    norm = L.Norm.fit(bank.x[(bank.meta.t_branch == -1).to_numpy()])
    enc = norm.enc(bank.x[3], bank.W[3])
    for t in (0, 1, 7, N - 1):
        assert np.array_equal(enc[t], norm.row(bank.x[3, t], bank.W[3, t - 1] if t else 0.0, t))


@pytest.fixture(scope="module")
def trained(data, tmp_path_factory):
    bank = bank_of(data)
    norm = L.Norm.fit(bank.x[((bank.meta.split == "train") & (bank.meta.t_branch == -1)).to_numpy()])
    hp = L.HP(hidden=16, batch=4, a_epochs=2, a_patience=5, pre_epochs=2, pre_patience=5, b_epochs=2, b_patience=5)
    out = tmp_path_factory.mktemp("learn")
    models = {}
    for kind in ("A", "B"):
        model, hist = (L.train_A if kind == "A" else L.train_B)(bank, norm, 0, hp, DEV, log=lambda s: None)
        L.save_model(out / kind, kind, model, norm, 0, hp, hist)
        models[kind] = model
    return bank, norm, models, out


@pytest.mark.parametrize("kind", ["A", "B"])
def test_live_inference_equals_offline(trained, kind):
    """Controller (one block at a time, as in the live runs) = predict() (whole history at once), at every block."""
    bank, norm, models, out = trained
    for traj in bank.meta.index[bank.meta.t_branch == -1][:2]:
        trunk = int(bank.meta.trunk[traj])
        labels = pd.DataFrame({"traj": traj, "t": np.arange(N), "trunk": trunk})
        off = L.predict(kind, models[kind], bank, norm, labels, DEV)
        raw_x = np.sign(bank.x[traj]) * np.expm1(np.abs(bank.x[traj]))  # undo the signed log: live gets raw values
        ctrl = L.Controller(out / kind, DEV, N)
        live = []
        for t in range(N):
            live.append(ctrl.gain(raw_x[t]))
            ctrl.update(int(bank.W[traj, t]))
        # block 0 of the on trunk: live, the state before any decision is "off" (W_{-1} = 0), offline it is the
        # trunk's ("then s" = 1); only model B uses s, and no branch point is at block 0 (they start at 5)
        t0 = 1 if (kind == "B" and trunk == 1) else 0
        assert np.allclose(live[t0:], off[t0:], atol=1e-5), (kind, np.abs(np.array(live) - off)[t0:].max())


@pytest.mark.parametrize("kind", ["A", "B"])
def test_causal(trained, kind):
    """The prediction at block t does not change when the signals after t change."""
    bank, norm, models, _ = trained
    traj = int(bank.meta.index[bank.meta.t_branch == -1][0])
    labels = pd.DataFrame({"traj": traj, "t": [5], "trunk": int(bank.meta.trunk[traj])})
    a = L.predict(kind, models[kind], bank, norm, labels, DEV)
    saved = bank.x[traj, 6:].copy()
    bank.x[traj, 6:] = 5.0
    try:
        b = L.predict(kind, models[kind], bank, norm, labels, DEV)
    finally:
        bank.x[traj, 6:] = saved
    assert np.allclose(a, b, atol=1e-6)


def test_offline_tables(trained):
    bank, norm, models, _ = trained
    Lb = bank.labels.copy()
    Lb["pred"] = L.predict("A", models["A"], bank, norm, Lb, DEV)
    d = L.decisions(Lb)
    assert np.allclose(d.regret, d.oracle - d.value) and (d.regret >= -1e-12).all()
    s = L.summarise(d, ["attack"])
    assert set(s.index) == set(Lb.attack) and (s.n > 0).all()


def _never_model(norm, folder):
    m = L.GainGRU(L.N_IN, 16)
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        m.head[-1].bias.fill_(-1.0)
    L.save_model(folder, "A", m, norm, 0, L.HP(hidden=16), {})


def test_live_never_defending_reproduces_off_trunk(data, trained, tmp_path, monkeypatch):
    """A model whose predicted gain is always negative never defends: the live run must equal the off trunk."""
    df, man, _, jobs = data
    _, norm, _, _ = trained
    _never_model(norm, tmp_path / "never")
    monkeypatch.setattr(X, "load_cifar", lambda dev: DATA)  # live runs on the same synthetic data as the trunks
    j = next(j for j in jobs if j.trunk == "off" and j.config.startswith("corner"))
    res = V.live_job("A", j.cfg, j.setup, str(tmp_path / "never"), str(tmp_path), hold=KK, device=DEV)
    assert res["status"] == "done", res["error"]
    lv = pd.read_parquet(tmp_path / f"s{j.setup:03d}.parquet")
    assert (lv.W == 0).all() and (lv.g_hat < 0).all() and list(lv.block) == list(range(N))
    tr = df[(df.setup == j.setup) & (df.trunk == "off") & (df.branch == -1)].sort_values("block")
    cols = X.INPUTS + ["y_clean_acc", "y_atk", "y_u"]
    assert np.array_equal(lv[cols].to_numpy(float), tr[cols].to_numpy(float), equal_nan=True)
    s = V.summarise(lv, df[df.branch == -1], man)
    assert bool(s.prefix_exact.iloc[0]) and s.defend_rate.iloc[0] == 0 and np.isclose(s.J_model.iloc[0], s.J_off.iloc[0])


def test_live_follows_its_rule_with_hold(data, trained, tmp_path, monkeypatch):
    """W_t = 1 iff G_hat_t > 0 whenever the block is free; after a switch W is kept for `hold` blocks."""
    _, man, _, jobs = data
    _, _, _, out = trained
    monkeypatch.setattr(X, "load_cifar", lambda dev: DATA)
    j = next(j for j in jobs if j.trunk == "off" and j.config.startswith("flip"))
    res = V.live_job("B", j.cfg, j.setup, str(out / "B"), str(tmp_path), hold=KK, device=DEV)
    assert res["status"] == "done", res["error"]
    lv = pd.read_parquet(tmp_path / f"s{j.setup:03d}.parquet").sort_values("block")
    W, g, held = lv.W.to_numpy(), lv.g_hat.to_numpy(), lv.held.to_numpy()
    free = held == 0
    assert ((g[free] > 0).astype(int) == W[free]).all()
    prev = np.r_[0, W[:-1]]
    for t in np.flatnonzero(W != prev):  # a switch at t: held for t+1..t+KK-1
        assert free[t] and (W[t:t + KK] == W[t]).all() and (held[t + 1:t + KK] == 1).all()
    assert np.isfinite(lv[X.SIGNALS].to_numpy(float)).all()


def test_policy_hold_logic():
    """make_policy alone, with a scripted gain sequence."""
    class Fake:
        def __init__(self, gs):
            self.gs, self.i, self.ws = list(gs), 0, []

        def gain(self, x):
            self.i += 1
            return self.gs[self.i - 1]

        def update(self, w):
            self.ws.append(w)

    gs = [-1, 1, -1, -1, -1, 1, 1, -1, 1, -1]
    f, log = Fake(gs), []
    pol = V.make_policy(f, 3, log)
    row = {c: 0.0 for c in L.INPUTS}
    W = [pol([row], b) for b in range(len(gs))]
    assert W == [0, 1, 1, 1, 0, 0, 0, 0, 1, 1]  # switch on at 1 (held 1-3), off at 4 (held 4-6), on at 8
    assert f.ws == W and [r["held"] for r in log] == [0, 0, 1, 1, 0, 1, 1, 0, 0, 1]
