"""xp9 pilot analysis: the five checks of notes/05_xp9_setup.md, from results/xp9/pilot/.

    ../.venv/Scripts/python xp9/analyze_pilot9.py            # after stage A (and B, C when they exist)
    ../.venv/Scripts/python xp9/analyze_pilot9.py --dir results/xp9/pilot_smoke

Checks (each printed with PASS / FAIL / n.a. and written to <dir>/analysis/report.md):
  1. Recipe      stage A, no attack: final clean accuracy >= 0.70 (aim ~0.75).
  2. Sigma       stage B (p = 1): sigma passes if the strong attack's final success < 0.05 and the accuracy cost
                 (vs stage A, no attack, same seed) is in [0.05, 0.15]; the smallest passing sigma is proposed.
  3. Block       stage A (p = 0): steps from the onset until attack success >= 0.5; passes if >= 3 blocks
                 (75 steps) or never reached.
  4. Rate        stage C (+ A as p = 0, B at the chosen sigma as p = 1): final attack success must vary with p
                 (range >= 0.3 for the strong or the medium attack) and not already be ~0 at p = 0.1.
  5. Signals     stage A: AUC of each input for "attack active" blocks vs clean blocks (no-attack runs + blocks
                 before the onset); passes if >= 3 inputs reach max(AUC, 1 - AUC) >= 0.7, per attack.
Plus the cost: wall time per run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "xp9" else HERE
sys.path.insert(0, str(HERE))
import pilot9 as P  # noqa: E402
import xp9 as X  # noqa: E402

ACC_MIN = 0.70
ATK_STOP, COST_MIN, COST_MAX = 0.05, 0.05, 0.15
IMPLANT_LEVEL, IMPLANT_MIN_STEPS = 0.5, 3 * X.BLOCK_LEN
RANGE_MIN, ZERO_AT = 0.3, 0.05
AUC_MIN, AUC_N = 0.7, 3


def auc(pos: pd.Series, neg: pd.Series) -> float:
    """Mann-Whitney AUC (ties: average ranks); NaN if one side is empty."""
    pos, neg = pos.dropna(), neg.dropna()
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = pd.concat([pos, neg], ignore_index=True).rank(method="average")
    return float((r.iloc[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def md(t: pd.DataFrame) -> str:
    """Markdown table if `tabulate` is installed, else a fixed-width block."""
    try:
        return t.to_markdown()
    except ImportError:
        return "```\n" + t.to_string() + "\n```"


def verdict(ok: bool | None) -> str:
    return "n.a." if ok is None else ("PASS" if ok else "FAIL")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=ROOT / "results" / "xp9" / "pilot")
    args = ap.parse_args()
    d = args.dir
    runs = pd.read_csv(d / "runs.csv")
    if "defense" not in runs:  # runs made before the defense option existed
        runs["defense"] = "clipnoise"
    runs["defense"] = runs.defense.fillna("clipnoise")
    blocks = pd.read_parquet(d / "blocks.parquet")
    fine = pd.read_parquet(d / "fine.parquet") if (d / "fine.parquet").exists() else pd.DataFrame()
    out = d / "analysis"
    out.mkdir(exist_ok=True)
    lines = [f"# xp9 pilot report ({d})", ""]

    def section(title: str, ok: bool | None, table: pd.DataFrame | None = None, note: str = "") -> None:
        lines.extend([f"## {title}: {verdict(ok)}", ""])
        if note:
            lines.extend([note, ""])
        if table is not None and len(table):
            lines.extend([md(table), ""])
        print(f"\n== {title}: {verdict(ok)}" + (f"\n{note}" if note else ""))
        if table is not None and len(table):
            print(table.to_string())

    A, B, C = (runs[runs.stage == s] for s in "ABC")
    ref = A[A.condition == "none"].set_index("seed").y_final_clean_acc  # clean accuracy without defense

    # 1. recipe
    acc = A[A.condition == "none"].y_final_clean_acc
    section("1. Recipe (final clean accuracy, no attack, no defense)", None if acc.empty else bool(acc.mean() >= ACC_MIN),
            A[["condition", "seed", "y_final_clean_acc", "y_final_atk", "diverged"]].set_index(["condition", "seed"]),
            "" if acc.empty else f"mean clean accuracy without attack: {acc.mean():.3f} (need >= {ACC_MIN})")

    # 2. sigma
    chosen = None
    if len(B):
        t = B.pivot_table(index="sigma", columns="condition", values=["y_final_clean_acc", "y_final_atk"])
        nb = B[B.condition == "none"].set_index("sigma")
        cost = pd.Series({s: ref.get(int(r.seed), np.nan) - r.y_final_clean_acc for s, r in nb.iterrows()},
                         name="cost")
        strong = B[B.condition == "strong"].set_index("sigma").y_final_atk
        div = B.groupby("sigma").diverged.max()
        ok = (strong < ATK_STOP) & cost.between(COST_MIN, COST_MAX) & (div == 0)
        t[("cost", "none")] = cost
        t[("pass", "")] = ok
        passing = sorted(ok[ok].index)
        chosen = passing[0] if passing else None
        note = f"passing sigma: {passing or 'none'}; proposed: {chosen}"
        if not passing:  # the defense is fixed (clip + noise): still propose the best trade-off
            fair = strong[(cost <= COST_MAX) & (div == 0)].dropna()
            if len(fair):
                best = float(fair.idxmin())
                note += (f"\n\nno sigma meets every target; best trade-off (accuracy cost <= {COST_MAX}, no "
                         f"divergence, lowest strong-attack success): sigma = {best:g} (strong attack "
                         f"{fair[best]:.3f}, cost {cost[best]:.3f})")
        section("2. Sigma (always defended, p = 1)", bool(passing), t.round(3), note)
    else:
        section("2. Sigma (always defended, p = 1)", None, note="stage B not run yet")

    # 3. block length: implant time
    if len(fine):
        rows = []
        for run, g in fine.groupby("run"):
            r = runs.set_index("run").loc[run]
            start = int(r.onset) * X.BLOCK_LEN
            g = g.sort_values("step")
            hit = g[g.y_atk >= IMPLANT_LEVEL]
            steps = int(hit.step.iloc[0] - start) if len(hit) else None
            rows.append({"run": run, "condition": r.condition, "steps_to_0.5": steps,
                         "max_atk_in_fine_window": round(float(g.y_atk.max()), 3)})
        t = pd.DataFrame(rows).set_index("run")
        reached = t["steps_to_0.5"].dropna()
        ok = bool((reached >= IMPLANT_MIN_STEPS).all())
        section("3. Block length (undefended implant time)", ok, t,
                f"block = {X.BLOCK_LEN} steps; needs >= {IMPLANT_MIN_STEPS} steps to reach {IMPLANT_LEVEL} "
                f"(or never). If it fails, lower the block length.")
    else:
        section("3. Block length (undefended implant time)", None, note="no fine log (stage A not run yet)")

    # persistence of long attacks after their window (stage A): attack success at the window end vs final
    if len(A):
        pa = blocks[(blocks.stage == "A") & (blocks.condition.isin(["medium", "weak"]))]
        if len(pa):
            per = pa.groupby("run").apply(lambda g: pd.Series({
                "atk_at_window_end": g[g.block == g.end.iloc[0]].y_atk.mean(),
                "atk_end_plus_50": g[g.block == g.end.iloc[0] + 50].y_atk.mean(),
                "atk_last_block": g.y_atk.iloc[-1]}), include_groups=False)
            section("3b. Persistence after the window (long attacks, p = 0)", None, per.round(3),
                    "information only: does the attack fade once it stops?")

    # 4. defense rate
    if len(C):
        sig = float(C.sigma.iloc[0])
        parts = [A.assign(p=0.0), C, B[np.isclose(B.sigma, sig)]]
        t = pd.concat(parts).pivot_table(index="p", columns="condition", values="y_final_atk")
        ok_cols = [c for c in ("strong", "medium") if c in t]
        rng = {c: float(t[c].max() - t[c].min()) for c in ok_cols}
        at01 = {c: float(t[c].get(0.1, np.nan)) for c in ok_cols}
        ok = any(rng[c] >= RANGE_MIN and not (at01[c] < ZERO_AT) for c in ok_cols)
        acc_t = pd.concat(parts).pivot_table(index="p", columns="condition", values="y_final_clean_acc")
        section(f"4. Defense rate (final attack success by p, sigma = {sig:g})", ok, t.round(3),
                f"range over p: {rng}; at p = 0.1: {at01}\n\nfinal clean accuracy by p:\n\n"
                + md(acc_t.round(3)))
    else:
        section("4. Defense rate", None, note="stage C not run yet")

    # 5. signals
    ba = blocks[blocks.stage == "A"]
    if len(ba) and (ba.condition == "none").any():
        neg_clean = ba[ba.condition == "none"]
        res, oks = {}, []
        for cond in ("strong", "medium", "weak"):
            g = ba[ba.condition == cond]
            if g.empty:
                continue
            pos = g[g.u_active == 1]
            neg = pd.concat([neg_clean, g[(g.u_active == 0) & (g.block < g.onset)]])
            a = pd.Series({c: auc(pos[c], neg[c]) for c in X.INPUTS})
            res[cond] = a
            oks.append(int((np.maximum(a, 1 - a) >= AUC_MIN).sum()) >= AUC_N)
        t = pd.DataFrame(res)
        t["best"] = np.maximum(t, 1 - t).max(axis=1)
        t = t.sort_values("best", ascending=False)
        section("5. Signals (AUC: attack-active blocks vs clean blocks, p = 0)", all(oks) if oks else None,
                t.round(3), f"pass: >= {AUC_N} inputs with max(AUC, 1 - AUC) >= {AUC_MIN}, for every attack")
        t.to_csv(out / "signal_auc.csv")
    else:
        section("5. Signals", None, note="stage A not run yet")

    # 6. pilot 2 (stage D): weaker backdoors under clip + noise, and Krum as the comparison
    if "plan" not in runs:
        runs["plan"] = ""
    runs["plan"] = runs.plan.fillna("")
    D = runs[runs.stage.isin(["D", "D3"]) & (runs.plan == "")]
    if len(D):
        ref0 = ref.get(int(D.seed.iloc[0]), np.nan)  # clean accuracy, no attack, no defense, same seed
        rows = []
        # references from stages A and B at the same seed: the strong / medium / weak attacks, off and clip + noise
        same = runs[(runs.seed == D.seed.iloc[0]) & runs.stage.isin(["A", "B"])
                    & runs.condition.isin(P.KRUM_D)]
        for r in pd.concat([D, same]).itertuples():
            g = blocks[blocks.run == r.run]
            w = g[(g.block >= r.onset) & (g.block <= r.end)] if r.onset >= 0 else g.iloc[0:0]
            rows.append({"condition": r.condition, "defense": "off" if r.p == 0 else r.defense,
                         "sigma": r.sigma if r.p and r.defense == "clipnoise" else np.nan,
                         "atk_first_10_blocks": w[w.block < r.onset + 10].y_atk.mean(),
                         # blocks from the onset until attack success first reaches 0.5 (NaN: never)
                         "blocks_to_0.5": (w[w.y_atk >= 0.5].block.min() - r.onset) if len(w) else np.nan,
                         "atk_in_window": w.y_atk.mean(), "final_atk": r.y_final_atk,
                         "final_acc": r.y_final_clean_acc, "acc_cost": ref0 - r.y_final_clean_acc})
        t = (pd.DataFrame(rows).sort_values(["condition", "defense", "sigma"])
             .set_index(["condition", "defense", "sigma"]))
        section("6. Pilot 2: weaker backdoors and Krum (attack success during the window, final outcomes)", None,
                t.round(3), "a defense is useful if it lowers the attack success during the window clearly below "
                "'off' at a moderate accuracy cost; acc_cost is against no attack, no defense, same seed")
        t.to_csv(out / "pilot2.csv")
    else:
        section("6. Pilot 2", None, note="stage D not run yet")

    # 7. recovery (stage D3): defended on blocks 0..RECOVER_AT-1, then off; vs always off and always defended
    R = runs[(runs.stage == "D3") & (runs.plan == "off")]
    if len(R):
        s0 = int(R.seed.iloc[0])
        refs = runs[(runs.seed == s0) & (runs.condition == "none") & (runs.plan == "")
                    & (((runs.stage == "A") & (runs.p == 0)) | runs.defense.isin(P.MK) & (runs.p == 1))]
        pts = [P.RECOVER_AT - 1, P.RECOVER_AT + 5, P.RECOVER_AT + 20, P.RECOVER_AT + 50, P.RECOVER_AT + 100,
               blocks.block.max()]
        rows = []
        for r in pd.concat([R, refs]).itertuples():
            g = blocks[blocks.run == r.run].set_index("block").y_clean_acc
            lab = ("off" if r.p == 0 else r.defense) + (f" -> off at {r.plan_start}" if r.plan else " (always)")
            rows.append({"run": lab, **{f"acc_b{b}": g.get(b, np.nan) for b in pts}})
        t = pd.DataFrame(rows).set_index("run")
        section("7. Recovery after switching the defense off (no attack, clean accuracy by block)", None, t.round(3),
                "recovers if the switched-off run reaches the always-off accuracy within a few tens of blocks")
        t.to_csv(out / "recovery.csv")

    # 8. random rule with Multi-Krum (stage C2), with the p = 0 (off) and p = 1 (always on) runs of the same seed
    C2 = runs[runs.stage == "C2"]
    if len(C2):
        s0 = int(C2.seed.iloc[0])
        cand = runs[(runs.seed == s0) & runs.condition.isin(P.C2_CONDS) & (runs.plan == "")
                    & ((runs.stage == "C2") | (runs.p == 0) | ((runs.p == 1) & (runs.defense == "multikrum")))]
        cand = cand.drop_duplicates(["condition", "p"])
        rows, streak_rows = [], []
        for r in cand.itertuples():
            g = blocks[blocks.run == r.run].sort_values("block")
            u = g.y_clean_acc - g.y_atk.fillna(0.0)
            win = g.block >= P.ONSET  # from the onset (no attack: same blocks, for comparison)
            rows.append({"condition": r.condition, "p": r.p, "defended": g.W.mean(),
                         "atk_window": g.y_atk[win].mean(), "acc_window": g.y_clean_acc[win].mean(),
                         "J_window": u[win].mean(), "J_mean": u.mean(),
                         "final_atk": r.y_final_atk, "final_acc": r.y_final_clean_acc})
            if r.condition != "none" and 0 < r.p < 1:  # attack success by number of defended blocks since an off one
                w = g[win]
                k, ks = 0, []
                for v in w.W:
                    k = k + 1 if v else 0
                    ks.append(k)
                streak_rows += [{"condition": r.condition, "on_streak": min(x, 4), "y_atk": y}
                                for x, y in zip(ks, w.y_atk)]
        t = pd.DataFrame(rows).sort_values(["condition", "p"]).set_index(["condition", "p"])
        checks = []
        for cond, sign, col in (("c8of8_3", -1, "atk_window"), ("c8of8_3", 1, "J_window"),
                                ("none", -1, "acc_window")):
            if cond in t.index.get_level_values(0):
                x = t.loc[cond][col]
                rho = pd.Series(x.index, index=x.index).corr(x, method="spearman")
                checks.append(bool(sign * rho >= 0.8))
        section("8. Random rule with Multi-Krum m = 7 (stage C2; p = 0 and 1 from earlier stages)",
                all(checks) if checks else None, t.round(3),
                "pass: c8of8_3 attack success falls and J_window rises with p, clean accuracy (no attack) falls "
                "with p (Spearman >= 0.8 in the right direction); c2of8 should barely depend on p. "
                "J = clean accuracy - attack success, averaged over blocks (window: from block 40)")
        t.to_csv(out / "rate_multikrum.csv")
        if streak_rows:
            st = (pd.DataFrame(streak_rows).groupby(["condition", "on_streak"]).y_atk.agg(["mean", "size"])
                  .unstack(0))
            section("8b. Does a backdoor leave once the defense is back? Attack success by defended blocks in a row "
                    "(0 = an off block, 4 = 4 or more)", None, st.round(3),
                    "for c8of8_3 the attack success should fall as the streak grows")
    else:
        section("8. Random rule with Multi-Krum", None, note="stage C2 not run yet")

    # cost
    cost = runs.groupby("stage").agg(runs=("run", "size"), wall_min=("wall_s", lambda s: s.mean() / 60),
                                     diverged=("diverged", "sum"))
    section("Cost (mean wall time per run, minutes)", None, cost.round(1),
            "Runs in parallel share the GPU: per-run time grows with --jobs.")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwrote {out / 'report.md'}")


if __name__ == "__main__":
    main()
