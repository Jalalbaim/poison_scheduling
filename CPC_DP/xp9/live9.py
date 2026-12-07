"""xp9 live test: the chosen seed of model A and of model B decides Multi-Krum at every block of new runs (test setups).

    ../.venv/Scripts/python xp9/live9.py --jobs 4        # runs + report -> results/xp9/learn/{A,B}/live/, learn/live_compare.*
    ../.venv/Scripts/python xp9/live9.py --report-only   # summaries and plots from existing runs (needs the trunks)
    ../.venv/Scripts/python xp9/live9.py --smoke         # 3 test setups x 12 blocks (pipeline check)

Each test setup (36: 24 attacked, 12 no attack) is run again from scratch with the model in charge. At block t: the
signals of the block's first step are computed (before aggregation), the model gives G_hat_t, then W_t is chosen:
W_t = 1 iff G_hat_t > 0, except that every switch is held for K = 30 blocks (the branch labels measure a switch held
for K blocks; xp8's live failure was flip-flopping). Same seed and config as the off trunk of branch9.py, so "always
off" and "always on" are the trunks themselves (no extra runs).
Check: until the model first defends, a live run must reproduce the off trunk exactly ('prefix_ok').
Score of a run: J = mean over its blocks of y_u = clean accuracy - attack success.

Output per model (learn/<A|B>/live/): runs/*.parquet, trajectories.parquet, summary.csv (one row per setup),
by_attack.csv, overview.png, plots/<setup>.png (clean accuracy, attack success, W and G_hat vs off / on).
Top level (learn/): live_compare.csv, live_compare.png, live_status.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "xp9" else HERE
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import branch9 as B  # noqa: E402
import learn9 as L  # noqa: E402
import xp9 as X  # noqa: E402

HOLD = L.K  # a switch is kept for this many blocks
COLOR = {"off": "#2a78d6", "on": "#eb6834", "A": "#1baf7a", "B": "#eda100"}
LABEL = {"off": "Multi-Krum always off", "on": "Multi-Krum always on", "A": "model A (direct gain)",
         "B": "model B (outcome CPC)"}
INK, INK2, GRID, SHADE = "#0b0b0b", "#52514e", "#e4e3df", "#efeeea"


# ============================================================================= one live run
def make_policy(ctrl: L.Controller, hold: int, log: list):
    """policy(history, b) -> W_b for xp9.simulate. G_hat from the newest row; a switch is held for `hold` blocks."""
    state = {"w": 0, "left": 0}

    def policy(history: list[dict], b: int) -> int:
        row = history[-1]
        g = ctrl.gain(np.array([row[c] for c in L.INPUTS], np.float64))
        held = state["left"] > 0
        if held:
            w = state["w"]
            state["left"] -= 1
        else:
            w = int(g > 0)
            if w != state["w"]:
                state["left"] = hold - 1  # this block + hold - 1 more
        state["w"] = w
        ctrl.update(w)
        log.append({"block": b, "g_hat": g, "held": int(held)})
        return w

    return policy


def live_cfg(cfg: X.Run9, kind: str) -> X.Run9:
    return replace(cfg, run=f"live9_{kind}_{cfg.run.replace('_off', '')}", stage="live9")


def _live_once(kind: str, cfg: X.Run9, setup: int, model_dir: str, f: Path, synthetic: bool, hold: int,
               device: str | None) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ctrl = L.Controller(Path(model_dir), torch.device(device), L.T)
    data = X.synthetic_cifar(device) if synthetic else None
    log: list[dict] = []
    rows, summary, _ = X.simulate(live_cfg(cfg, kind), data, device, policy=make_policy(ctrl, hold, log))
    df = pd.DataFrame(rows)
    df = df.merge(pd.DataFrame(log), on="block", how="left")
    df.insert(0, "setup", setup)
    df.insert(1, "model", kind)
    tmp = f.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(f)
    return {"status": "diverged" if summary["diverged"] else "done", "error": ""}


def live_job(kind: str, cfg: X.Run9, setup: int, model_dir: str, out: str, synthetic: bool = False,
             hold: int = HOLD, device: str | None = None) -> dict:
    """Worker entry point (one process per run). Never raises. A CUDA out-of-memory gets two more tries."""
    f = Path(out) / f"s{setup:03d}.parquet"
    t0 = time.time()
    res = {}
    for _ in range(3):
        try:
            res = _live_once(kind, cfg, setup, model_dir, f, synthetic, hold, device)
        except Exception:
            res = {"status": "failed", "error": traceback.format_exc(limit=5)}
        if res["status"] != "failed" or "out of memory" not in res["error"]:
            break
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        time.sleep(60)
    return {"model": kind, "setup": setup, **res, "wall_s": round(time.time() - t0, 1)}


# ============================================================================= summaries
def trunks(res: Path, setups: list[int]) -> pd.DataFrame:
    cols = ["setup", "trunk", "branch", "block", "W", *L.INPUTS, "y_clean_acc", "y_atk", "y_u"]
    df = pd.read_parquet(res / "branches" / "blocks.parquet", columns=cols, filters=[("branch", "==", -1)])
    return df[df.setup.isin(setups)].sort_values(["setup", "trunk", "block"])


def summarise(live: pd.DataFrame, tr: pd.DataFrame, man: pd.DataFrame) -> pd.DataFrame:
    rows = []
    mi = man.set_index("setup")
    for (kind, setup), g in live.groupby(["model", "setup"]):
        r = mi.loc[setup]
        g = g.sort_values("block")
        off = tr[(tr.setup == setup) & (tr.trunk == "off")]
        on = tr[(tr.setup == setup) & (tr.trunk == "on")]
        first = int(np.argmax(g.W.to_numpy() == 1)) if (g.W == 1).any() else len(g) - 1
        a = g[L.INPUTS].iloc[:first + 1].to_numpy(float)
        b = off[L.INPUTS].iloc[:first + 1].to_numpy(float)
        att = (g.block >= r.onset) & (g.block <= r.end) if r.attack != "none" else pd.Series(False, index=g.index)
        row = {"model": kind, "setup": setup, "attack": r.attack, "config": r.config, "n_attackers": r.n_attackers,
               "onset": r.onset, "end": r.end,
               "J_model": g.y_u.mean(), "J_off": off.y_u.mean(), "J_on": on.y_u.mean(),
               "acc_model": g.y_clean_acc.mean(), "acc_off": off.y_clean_acc.mean(), "acc_on": on.y_clean_acc.mean(),
               "defend_rate": g.W.mean(), "defend_rate_in_attack": g.W[att].mean() if att.any() else np.nan,
               "defend_rate_outside": g.W[~att].mean() if (~att).any() else np.nan,
               "switches": int((g.W.diff().abs() > 0).sum()),
               "first_defense": int(g.block.iloc[first]) if (g.W == 1).any() else -1,
               "prefix_exact": bool(len(a) == len(b) and np.array_equal(a, b, equal_nan=True)),
               "prefix_max_rel_diff": float(np.nanmax(np.abs(a - b) / (np.abs(b) + 1e-12))) if len(a) == len(b)
               else np.inf}
        row["prefix_ok"] = row["prefix_max_rel_diff"] < 1e-4
        if r.attack != "none":
            for k, d in (("model", g), ("off", off), ("on", on)):
                row[f"atk_mean_{k}"] = d.y_atk.fillna(0).mean()
        row["best_trunk"] = max(row["J_off"], row["J_on"])
        row["model_minus_best_trunk"] = row["J_model"] - row["best_trunk"]
        rows.append(row)
    return pd.DataFrame(rows)


def by_attack(s: pd.DataFrame) -> pd.DataFrame:
    s = s.assign(strength=s.config.str.extract(r"(\d/8)")[0].fillna("none"))
    agg = dict(n=("setup", "size"), J_off=("J_off", "mean"), J_on=("J_on", "mean"), J_model=("J_model", "mean"),
               defend_rate=("defend_rate", "mean"), defend_in_attack=("defend_rate_in_attack", "mean"),
               defend_outside=("defend_rate_outside", "mean"), switches=("switches", "mean"),
               beats_both=("model_minus_best_trunk", lambda v: (v > 0).mean()))
    f = s.groupby("strength").agg(**agg)
    tot = s.assign(k="all").groupby("k").agg(**agg)
    return pd.concat([f, tot])


# ============================================================================= plots
def _style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def plot_setup(kind: str, g: pd.DataFrame, off: pd.DataFrame, on: pd.DataFrame, r, srow: dict, f: Path) -> None:
    attacked = r.attack != "none"
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.2), sharex=True, gridspec_kw={"height_ratios": [3, 2, 1.6]})
    fig.patch.set_facecolor("#fcfcfb")
    for ax in axes:
        ax.set_facecolor("#fcfcfb")
        _style(ax)
        if attacked and r.onset <= g.block.max():
            ax.axvspan(r.onset, min(r.end, g.block.max()), color=SHADE, lw=0, zorder=0)
    series = (("off", off), ("on", on), (kind, g))
    for k, d in series:
        axes[0].plot(d.block, d.y_clean_acc, color=COLOR[k], lw=2 if k == kind else 1.4, label=LABEL[k])
    axes[0].set_ylabel("clean accuracy", color=INK2, fontsize=9)
    if attacked:
        for k, d in series:
            axes[1].plot(d.block, d.y_atk.fillna(0), color=COLOR[k], lw=2 if k == kind else 1.4)
        axes[1].set_ylabel("attack success", color=INK2, fontsize=9)
        axes[1].set_ylim(-0.03, 1.03)
    else:
        diff = g.y_clean_acc.to_numpy() - off.y_clean_acc.to_numpy()[:len(g)]
        axes[1].plot(g.block, diff, color=COLOR[kind], lw=2)
        axes[1].axhline(0, color=COLOR["off"], lw=1.4)
        axes[1].set_ylabel("clean acc\nminus always off", color=INK2, fontsize=9)
    ax = axes[2]
    w = np.r_[0, g.W.to_numpy(), 0]
    starts, ends = np.flatnonzero(np.diff(w) == 1), np.flatnonzero(np.diff(w) == -1)
    blocks = g.block.to_numpy()
    for a, b in zip(starts, ends):  # defense on (model's decision): coloured background over each defended stretch
        ax.axvspan(blocks[a], blocks[b - 1] + 1, color=COLOR[kind], alpha=0.3, lw=0, zorder=0.5)
    ax.plot(g.block, g.g_hat, color=INK, lw=1)
    ax.axhline(0, color=INK2, lw=0.8, ls=":")
    ax.set_ylabel("predicted gain\n(coloured: defense on)", color=INK2, fontsize=9)
    ax.set_xlabel("block (25 SGD steps)" + ("   (shaded: attack active)" if attacked else ""), color=INK2,
                  fontsize=9)
    axes[0].legend(loc="lower right", fontsize=8, frameon=False)
    fig.suptitle(f"{r.config}  ·  {r.n_attackers} attacker(s)  ·  setup {r.name}", color=INK, fontsize=11,
                 x=0.06, ha="left")
    fig.text(0.06, 0.935, f"score  model {srow['J_model']:.3f}  ·  always off {srow['J_off']:.3f}  ·  "
             f"always on {srow['J_on']:.3f}  ·  defended {srow['defend_rate']:.0%} of blocks, "
             f"{srow['switches']} switches", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(f, dpi=110)
    plt.close(fig)


def plot_bars(tab: pd.DataFrame, keys: list[str], f: Path, title: str) -> None:
    """Grouped bars: mean run score per attack strength, one bar per policy (fixed colours)."""
    groups = [x for x in tab.index if x != "all"] + ["all"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    _style(ax)
    w = 0.8 / len(keys)
    for i, k in enumerate(keys):
        xs = np.arange(len(groups)) + (i - (len(keys) - 1) / 2) * w
        ax.bar(xs, tab.loc[groups, f"J_{k}"], width=w - 0.02, color=COLOR[k], label=LABEL[k])
    ax.set_xticks(np.arange(len(groups)), [g if g in ("all", "none") else f"{g} poisoned" for g in groups])
    ax.set_ylabel("mean score of the run\n(clean acc - attack success)", color=INK2, fontsize=9)
    lo = float(np.nanmin(tab[[f"J_{k}" for k in keys]].to_numpy()))
    ax.set_ylim(min(0.0, lo - 0.05), 1.0)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.legend(fontsize=8, frameon=False, ncol=len(keys), loc="upper left")
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(f, dpi=110)
    plt.close(fig)


def report(res: Path, learn: Path, models: list[str], man: pd.DataFrame) -> None:
    test = man[man.split == "test"]
    tr = trunks(res, test.setup.tolist())
    compare = {}
    for kind in models:
        live_dir = learn / kind / "live"
        files = sorted((live_dir / "runs").glob("s*.parquet"))
        if not files:
            print(f"== {kind}: no live run finished", flush=True)
            continue
        live = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        live.to_parquet(live_dir / "trajectories.parquet", index=False)
        s = summarise(live, tr, man)
        s.to_csv(live_dir / "summary.csv", index=False)
        fam = by_attack(s)
        fam.round(4).to_csv(live_dir / "by_attack.csv")
        compare[kind] = fam
        (live_dir / "plots").mkdir(exist_ok=True)
        mi = man.set_index("setup")
        for srow in s.to_dict("records"):
            st = srow["setup"]
            plot_setup(kind, live[live.setup == st].sort_values("block"), tr[(tr.setup == st) & (tr.trunk == "off")],
                       tr[(tr.setup == st) & (tr.trunk == "on")], mi.loc[st], srow,
                       live_dir / "plots" / f"s{st:03d}_{mi.loc[st].config.replace(' ', '_').replace('/', 'of')}.png")
        plot_bars(fam.rename(columns={"J_model": f"J_{kind}"}), ["off", "on", kind], live_dir / "overview.png",
                  f"Live test, model {kind}: mean score per attack strength")
        print(f"== {kind}: {len(s)} live runs; prefix vs off trunk: exact {int(s.prefix_exact.sum())}, "
              f"within 1e-4 {int(s.prefix_ok.sum())}, max rel diff {s.prefix_max_rel_diff.max():.1e}\n"
              f"{fam.round(3).to_string()}", flush=True)
    if compare:
        k0 = next(iter(compare))
        tab = compare[k0][["n", "J_off", "J_on"]].copy()
        for kind, fam in compare.items():
            tab[f"J_{kind}"] = fam.J_model
            tab[f"defend_rate_{kind}"] = fam.defend_rate
            tab[f"beats_both_{kind}"] = fam.beats_both
        tab.round(4).to_csv(learn / "live_compare.csv")
        plot_bars(tab, ["off", "on", *compare], learn / "live_compare.png",
                  "Live test on the test setups: mean score per attack strength")
        print(tab.round(3).to_string(), flush=True)


# ============================================================================= driver
def test_jobs(smoke: bool) -> tuple[pd.DataFrame, list[B.Job]]:
    """The off-trunk job of every test setup (its cfg is the live run's cfg; the policy sets every W)."""
    man, jobs = B.plan(smoke=smoke)
    return man, [j for j in jobs if j.trunk == "off" and j.split == "test"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", type=Path, default=L.RES, help="folder with branches/ (trunks, for the report)")
    ap.add_argument("--learn", type=Path, default=None, help="learn9.py output (default res/learn[_smoke])")
    ap.add_argument("--models", nargs="+", default=["A", "B"], choices=["A", "B"])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--max-hours", type=float, default=None, help="stop launching new runs after this many hours")
    ap.add_argument("--smoke", action="store_true", help="3 test setups, 12 blocks of 3 steps, hold 3")
    ap.add_argument("--synthetic", action="store_true", help="random data with CIFAR shapes (no download)")
    ap.add_argument("--report-only", action="store_true", help="summaries and plots from existing runs")
    ap.add_argument("--no-report", action="store_true", help="runs only (Kaggle: the trunks are not there)")
    args = ap.parse_args()
    learn = args.learn or args.res / ("learn_smoke" if args.smoke else "learn")
    man, jobs = test_jobs(args.smoke)
    hold = 3 if args.smoke else HOLD
    dirs = {}
    for kind in args.models:
        best = json.loads((learn / kind / "best.json").read_text())
        dirs[kind] = learn / kind / best["folder"]
        (learn / kind / "live" / "runs").mkdir(parents=True, exist_ok=True)
    todo = [(k, j) for k in args.models for j in jobs
            if not (learn / k / "live" / "runs" / f"s{j.setup:03d}.parquet").exists()]
    print(f"live: {len(jobs)} test setups x {args.models} = {len(jobs) * len(args.models)} runs, {len(todo)} to run, "
          f"{args.jobs} parallel, hold {hold}; models {({k: str(v.name) for k, v in dirs.items()})}", flush=True)
    t0 = time.time()
    deadline = t0 + 3600 * args.max_hours if args.max_hours else float("inf")
    status_file = learn / "live_status.csv"
    status = pd.read_csv(status_file).to_dict("records") if status_file.exists() else []
    if todo and not args.report_only:
        if not args.synthetic:
            X.prepare_cifar()
        queue = list(todo)
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn")) as pool:
            futs, done_n = set(), 0
            while queue or futs:
                while queue and len(futs) < args.jobs and time.time() < deadline:
                    k, j = queue.pop(0)
                    futs.add(pool.submit(live_job, k, j.cfg, j.setup, str(dirs[k]),
                                         str(learn / k / "live" / "runs"), args.synthetic, hold))
                if not futs:
                    break
                fin, futs = wait(futs, return_when=FIRST_COMPLETED)
                for fu in fin:
                    try:
                        r = fu.result()
                    except Exception:
                        r = {"model": "?", "setup": -1, "status": "failed", "error": traceback.format_exc(limit=3),
                             "wall_s": 0.0}
                    status.append(r)
                    done_n += 1
                    pd.DataFrame(status).to_csv(status_file, index=False)
                    err = r["error"].strip().splitlines()[-1] if r["status"] == "failed" else ""
                    print(f"[{done_n}/{len(todo)}] {r['model']} s{r['setup']:03d} {r['status']} "
                          f"{r['wall_s']:.0f}s (elapsed {(time.time() - t0) / 60:.0f} min) {err}", flush=True)
        if queue:
            print(f"== time limit: {len(queue)} runs not started (run again to finish)", flush=True)
    if not args.no_report:
        report(args.res, learn, args.models, man)
    print(f"== live done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
