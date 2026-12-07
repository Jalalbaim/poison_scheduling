"""Analysis of the full trunks + branches data (results/xp9/branches/, from branch9.py).

  python xp9/analyze_branches9.py            # -> results/xp9/branches/analysis/ (report.md, csv tables, png plots)

Sections
  0. checks: every job done, no divergence; a branch starts from the trunk's state (same pre-block accuracy)
  1. baselines from the trunks: always off vs always on, per configuration (J = mean block score over 420 blocks)
  2. Multi-Krum breaches: always-on trunks where attack success still goes above 0.5
  3. gains by phase of the attack when the branch starts, by switch direction, strength and attack kind
  4. timing of a switch-on around the onset (8/8 attacks)
  5. predictability: can what the server sees at block b (before choosing W_b) predict G? (train / val / test = the setup split)
Block score y_u = clean accuracy - attack success. G = mean y_u over the 100-block horizon, branch minus trunk.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import xp9 as X  # noqa: E402

OUT = ROOT / "results" / "xp9" / "branches"
PHASES = {0: "no attack", 1: "before onset (window ends before it)", 2: "window covers the onset",
          3: "onset +1..+5", 4: "during attack (> onset+5)", 5: "after the attack ended"}


def phase(r) -> int:
    if r.attack == "none":
        return 0
    if r.branch + 30 <= r.onset:
        return 1
    if r.branch <= r.onset:
        return 2
    if r.branch <= r.onset + 5:
        return 3
    return 4 if r.branch <= r.end else 5


def md(df: pd.DataFrame, nd: int = 3) -> str:
    return "```\n" + df.round(nd).to_string() + "\n```\n"


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a = OUT / "analysis"
    a.mkdir(exist_ok=True)
    man = pd.read_csv(OUT / "manifest.csv")
    jobs = pd.read_csv(OUT / "jobs_done.csv")
    g = pd.read_csv(OUT / "gains.csv")
    cols = ["setup", "trunk", "branch", "block", "W", "y_u", "y_clean_acc", "y_atk", "u_active"] + X.INPUTS
    b = pd.read_parquet(OUT / "blocks.parquet", columns=cols)
    tr = b[b.branch == -1]
    g["phase"] = g.apply(phase, axis=1)
    g["strength"] = g.config.str.extract(r"(\d/8)")[0].fillna("none")
    g = g.merge(man[["setup", "seed_index", "duration"]], on="setup")
    rep = ["# xp9 trunks + branches: full data", "",
           "Block score y_u = clean accuracy - attack success. Trunks: defense (Multi-Krum, m = 7) always off / "
           "always on for 420 blocks. Branch at b: defense flipped for 30 blocks, then back to the trunk; "
           "G = mean y_u over 100 blocks, branch minus trunk.", ""]

    # 0. checks ---------------------------------------------------------------------------------------
    first = b[b.branch >= 0].merge(tr[["setup", "trunk", "block", "x_val_acc_pre"]], on=["setup", "trunk", "block"],
                                   suffixes=("", "_trunk"))
    first = first[first.block == first.branch]
    chk = {"jobs": len(jobs), "setups": man.setup.nunique(), "branches": len(g), "diverged": int(jobs.diverged.sum()),
           "trunk blocks per job (min)": int(jobs.n_trunk_blocks.min()),
           "branches with a full 100-block horizon": int((g.n_compared == 100).sum()),
           "max |pre-block accuracy, branch start - trunk|": float((first.x_val_acc_pre
                                                                    - first.x_val_acc_pre_trunk).abs().max()),
           "compute hours (sum of jobs)": round(jobs.wall_s.sum() / 3600, 1)}
    rep += ["## 0. Checks", "", "```", *[f"{k}: {v}" for k, v in chk.items()], "```", ""]

    # 1. baselines --------------------------------------------------------------------------------------
    J = tr.groupby(["setup", "trunk"]).agg(J=("y_u", "mean"), acc=("y_clean_acc", "mean"),
                                           atk=("y_atk", "mean")).unstack("trunk")
    J.columns = [f"{x}_{t}" for x, t in J.columns]
    J = J.join(man.set_index("setup")[["config", "split", "attack", "n_attackers", "onset", "end"]])
    J["on_minus_off"] = J.J_on - J.J_off
    J["best_trunk"] = J[["J_off", "J_on"]].max(axis=1)
    J.to_csv(a / "trunks_per_setup.csv")
    byc = J.groupby("config")[["J_off", "J_on", "on_minus_off", "acc_off", "acc_on", "atk_off", "atk_on"]].mean()
    byc = byc.sort_values("on_minus_off")
    byc.to_csv(a / "trunks_per_config.csv")
    allm = J[["J_off", "J_on", "best_trunk"]].mean()
    rep += ["## 1. Baselines: always off vs always on (mean over 420 blocks)", "",
            f"All 144 setups: always off {allm.J_off:.3f}, always on {allm.J_on:.3f}, best of the two per setup "
            f"(needs to know the setup) {allm.best_trunk:.3f}. "
            f"Always on wins in {int((J.on_minus_off > 0).sum())} / 144 setups.", "", md(byc)]

    # 2. breaches ---------------------------------------------------------------------------------------
    on = tr[tr.trunk == "on"].merge(man[["setup", "config", "n_attackers", "onset", "end", "seed_index"]], on="setup")
    on = on[(on.block >= on.onset) & (on.onset >= 0)]
    br = on.groupby("setup").apply(lambda d: pd.Series({
        "config": d.config.iloc[0], "n_attackers": d.n_attackers.iloc[0], "onset": d.onset.iloc[0],
        "first_block_atk_gt_0.5": d.block[d.y_atk > 0.5].min() if (d.y_atk > 0.5).any() else np.nan,
        "frac_blocks_atk_gt_0.5": (d.y_atk > 0.5).mean()}), include_groups=False)
    br["breached"] = br["first_block_atk_gt_0.5"].notna()
    br.to_csv(a / "breaches.csv")
    br["strength"] = br.config.str.extract(r"(\d/8)")[0]
    tb = br.pivot_table(index="strength", columns="n_attackers", values="breached", aggfunc=["mean", "count"])
    rep += ["## 2. Multi-Krum breaches (always-on trunk, attack success > 0.5 at some block after the onset)", "",
            "Fraction of attacked setups breached, by poisoned fraction and number of attackers:", "", md(tb, 2),
            "Breached 8/8 setups:", "", md(br[br.breached & (br.strength == "8/8")].drop(columns="strength"), 2)]

    # 3. gains by phase ---------------------------------------------------------------------------------
    g["phase_name"] = g.phase.map(lambda p: f"{p} {PHASES[p]}")
    t3 = g.groupby(["switch", "phase_name"]).G.agg(n="count", mean="mean", median="median",
                                                     frac_positive=lambda x: (x > 0).mean())
    t3b = g[g.phase >= 2].pivot_table(index=["switch", "phase_name"], columns="strength", values="G")
    t3c = g[g.phase >= 1].pivot_table(index=["switch", "phase_name"], columns="attack", values="G")
    t3d = (g[(g.switch == "on") & g.phase.isin([3, 4, 5])]
           .groupby(["phase_name", "attack", "strength"])[["G", "G_K", "d_acc_K", "d_atk_K", "d_atk"]].mean())
    for n, t in (("gains_by_phase", t3), ("gains_by_phase_strength", t3b), ("gains_by_phase_attack", t3c),
                 ("switch_on_effects", t3d)):
        t.to_csv(a / f"{n}.csv")
    rep += ["## 3. Gains by phase at the branch start", "", md(t3), "By strength:", "", md(t3b),
            "By attack kind:", "", md(t3c),
            "Switch on after the onset: what happens inside the 30 defended blocks (_K) and over 100:", "", md(t3d)]

    # 4. switch-on timing near the onset (8/8) -----------------------------------------------------------
    s = g[(g.strength == "8/8") & (g.switch == "on") & g.rel_onset.between(-30, 10)].copy()
    s["rel_onset_bin"] = pd.cut(s.rel_onset, [-31, -20, -10, -5, -2, 0, 2, 5, 10])
    t4 = s.groupby(["rel_onset_bin", "attack"], observed=True).G.mean().unstack()
    t4["all (n)"] = s.groupby("rel_onset_bin", observed=True).G.count()
    t4["all (mean)"] = s.groupby("rel_onset_bin", observed=True).G.mean()
    t4.to_csv(a / "switch_on_timing_8of8.csv")
    rep += ["## 4. Switch on around the onset (8/8 attacks): G by branch start - onset", "", md(t4)]

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for i, sw in enumerate(("on", "off")):
        d = g[(g.switch == sw) & (g.attack != "none")]
        for st, c in (("2/8", "tab:green"), ("4/8", "tab:orange"), ("8/8", "tab:red")):
            e = d[d.strength == st]
            ax[i].scatter(e.rel_onset, e.G, s=9, alpha=0.6, color=c, label=st)
        ax[i].axhline(0, color="k", lw=0.6)
        ax[i].axvline(0, color="grey", ls=":")
        ax[i].set_xlim(-60, 320)
        ax[i].set_title(f"switch {sw} for 30 blocks (trunk {'off' if sw == 'on' else 'on'})")
        ax[i].set_xlabel("branch start - attack onset (blocks)")
    ax[0].set_ylabel("G (100 blocks)")
    ax[0].legend(title="poisoned")
    fig.tight_layout()
    fig.savefig(a / "gain_vs_onset.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    yy = np.arange(len(byc))
    ax.barh(yy - 0.2, byc.J_off, 0.4, label="always off", color="tab:grey")
    ax.barh(yy + 0.2, byc.J_on, 0.4, label="always on", color="tab:blue")
    ax.set_yticks(yy, byc.index, fontsize=8)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("J = mean block score over 420 blocks")
    ax.legend()
    fig.tight_layout()
    fig.savefig(a / "trunks_per_config.png", dpi=110)
    plt.close(fig)

    # 5. predictability ----------------------------------------------------------------------------------
    from scipy.stats import spearmanr
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # the row of block b holds its X: signals of b's first step (before aggregation) + accuracy before b, i.e.
    # what the defender sees when it chooses W_b (the branch's own row at b has the same X as the trunk's)
    prev = tr[["setup", "trunk", "block"] + X.INPUTS]
    d = g.merge(prev, left_on=["setup", "trunk", "branch"], right_on=["setup", "trunk", "block"], how="left")
    d["W_now"] = (d.trunk == "on").astype(int)
    d["t_block"] = d.branch
    feats = X.INPUTS + ["W_now", "t_block"]
    d = d.dropna(subset=feats)
    rows = []
    models = {"ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13))),
              "boosting": HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300,
                                                        min_samples_leaf=20, random_state=0)}
    tr_d = d[d.split == "train"]
    for name, mdl in models.items():
        mdl.fit(tr_d[feats], tr_d.G)
        for sp in ("train", "val", "test"):
            e = d[d.split == sp]
            p = mdl.predict(e[feats])
            for sw in ("on", "off", "both"):
                k = e.switch == sw if sw != "both" else np.ones(len(e), bool)
                gg, pp = e.G.to_numpy()[k], p[k]
                rows.append({"model": name, "split": sp, "switch": sw, "n": int(k.sum()),
                             "spearman": spearmanr(pp, gg)[0], "sign_acc": float(((pp > 0) == (gg > 0)).mean()),
                             "value_if_flip_when_pred>0": float(np.where(pp > 0, gg, 0).mean()),
                             "never_flip": 0.0, "always_flip": float(gg.mean()),
                             "oracle": float(np.maximum(gg, 0).mean())})
    t5 = pd.DataFrame(rows).set_index(["model", "split", "switch"])
    t5.to_csv(a / "predictability.csv")
    rep += ["## 5. Predictability of G from what the defender sees at b (signals of b's first step, accuracy before b, defense state, block index)", "",
            "Fit on the train setups; value = mean realized G per branch when flipping only where the predicted "
            "G > 0 (never flip = 0; oracle = flip exactly when G > 0).", "", md(t5)]
    # same restricted to the phases a reactive controller can act on (no onset in the window)
    react = d[(d.split == "test") & ~d.phase.isin([2])]
    p = models["boosting"].predict(react[feats])
    t5b = react.assign(pred=p).groupby(["switch", "phase_name"]).apply(
        lambda e: pd.Series({"n": len(e), "mean_G": e.G.mean(), "mean_pred": e.pred.mean(),
                             "value_model": np.where(e.pred > 0, e.G, 0).mean(),
                             "oracle": np.maximum(e.G, 0).mean()}), include_groups=False)
    rep += ["Test setups, boosting, by phase (phase 2, the onset inside the window, left out: no signal can "
            "foresee an onset):", "", md(t5b)]

    # 6. attack detector + simple flip rule, with the near-onset oversampling undone --------------------
    # Branch points were drawn 4 uniform in [5, 320] + 4 in the near window [onset-20, onset+5] (attacked setups).
    # Weight = natural density (uniform decision time) / sampling density, so averages are per random block.
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    lo, hi = np.maximum(5, g.onset - 20), np.minimum(320, g.onset + 5)
    near = (g.attack != "none") & (g.branch >= lo) & (g.branch <= hi)
    dens = np.where(g.attack != "none", 4 / 316 + np.where(near, 4 / (hi - lo + 1).clip(lower=1), 0), 8 / 316)
    g["w"] = (8 / 316) / dens
    prev = tr.copy()
    det_rows = []
    trd = tr.merge(man[["setup", "config", "split"]], on="setup")
    trd["strength"] = trd.config.str.extract(r"(\d/8)")[0].fillna("none")
    for tk in ("off", "on"):
        d = trd[(trd.trunk == tk) & (trd.split == "train")]
        clf = HistGradientBoostingClassifier(max_depth=3, max_iter=300, learning_rate=0.05, random_state=0)
        clf.fit(d[X.INPUTS], d.u_active)
        for st in ("2/8", "4/8", "8/8"):
            e = trd[(trd.trunk == tk) & (trd.split == "test") & trd.strength.isin([st, "none"])]
            det_rows.append({"defense": tk, "poisoned": st,
                             "test AUC": roc_auc_score(e.u_active, clf.predict_proba(e[X.INPUTS])[:, 1])})
        k = prev.trunk == tk
        prev.loc[k, "p_attack"] = clf.predict_proba(prev.loc[k, X.INPUTS])[:, 1]
    gd = g.merge(prev[["setup", "trunk", "block", "p_attack"]], left_on=["setup", "trunk", "branch"],
                 right_on=["setup", "trunk", "block"])

    def wm(x, w):
        return float((np.asarray(x, float) * w).sum() / w.sum())

    rule_rows = []
    for sp in ("val", "test"):
        for sw in ("on", "off"):
            f = gd[(gd.split == sp) & (gd.switch == sw)]
            r = {"split": sp, "switch": sw, "always flip": wm(f.G, f.w), "never flip": 0.0,
                 "oracle": wm(np.maximum(f.G, 0), f.w)}
            for tau in (0.1, 0.3, 0.5, 0.7, 0.9):
                fl = (f.p_attack > tau) if sw == "on" else (f.p_attack < tau)
                r[f"rule tau={tau}"] = wm(np.where(fl, f.G, 0), f.w)
            rule_rows.append(r)
    t6 = pd.DataFrame(rule_rows).set_index(["split", "switch"])
    t6.to_csv(a / "detector_rule.csv")
    pd.DataFrame(det_rows).to_csv(a / "detector_auc.csv", index=False)
    rep += ["## 6. Attack detector (P(attack active at b) from what the defender sees at b, fit on train setups)", "",
            md(pd.DataFrame(det_rows).set_index(["defense", "poisoned"])),
            "Flip rule, weighted to undo the near-onset oversampling (value = mean G per random decision block). "
            "Switch on: flip when p_attack > tau. Switch off: flip when p_attack < tau.", "", md(t6, 4)]

    # 7. insurance trade-off: always on vs always off as a function of the share of attacked runs ----------
    att = J[J.attack != "none"].on_minus_off.mean()
    clean = J[J.attack == "none"].on_minus_off.mean()
    p_star = -clean / (att - clean)
    rep += ["## 7. Always on vs always off as a function of the share of attacked runs", "",
            f"Mean J_on - J_off: attacked setups {att:+.3f}, no attack {clean:+.3f}. "
            f"Always on beats always off only if more than {p_star:.0%} of runs are attacked (with this attack mix).",
            ""]
    (a / "report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))
    print(f"wrote {a}")


if __name__ == "__main__":
    main()
