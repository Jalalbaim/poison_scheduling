"""xp9 trunks and branches (CIFAR-10, ConvNet, Multi-Krum m = 7): the paired-counterfactual design.

    ../.venv/Scripts/python xp9/branch9.py --pilot --jobs 4             # pilot: 3 setups, 6 jobs (~1 h on Kaggle)
    ../.venv/Scripts/python xp9/branch9.py --pilot --analyze            # pilot report + plots
    ../.venv/Scripts/python xp9/branch9.py --part 1 --parts 6 --jobs 4  # full data, one Kaggle session (1/6)
    ../.venv/Scripts/python xp9/branch9.py --smoke --synthetic          # tiny runs on random data
    ../.venv/Scripts/python xp9/branch9.py --list                       # the plan, run nothing
    ../.venv/Scripts/python xp9/branch9.py --merge [--pilot]            # rebuild the merged files

Why branches (pilot stage C2): a backdoor gets in within one undefended block and leaves only 60-100 blocks after
the poisoning stops, so a per-block random defense never protects. What matters is a sustained choice at the
right moment, which a branch tests directly.

One job = one setup x one trunk:
  * trunk: the whole run (420 blocks) with the defense always off (W = 0) or always on (W = 1, Multi-Krum m = 7);
  * at each branch point b (same points on both trunks of a setup) the state is saved (weights, momentum, every
    random stream, signal tracker); the branch restarts from it with the defense FLIPPED for K = 30 blocks, then
    back to the trunk's value for TAIL = 70 blocks (horizon H = 100: the damage of a switch-off outlives it);
  * same seed, same history, same data stream: the branch differs from the trunk only by the K flipped blocks.
Label of a branch: G = mean block score y_u over blocks b..b+H-1, branch minus trunk (y_u = clean accuracy -
attack success); also G_K (first K blocks only), and the differences in clean accuracy and attack success.

Full data: the 144 setups of data9.py (same seeds, attacks, splits), 288 jobs, 8 branch points per setup:
attacked: 4 uniform in [5, 320] + 4 near the onset in [onset - 3, onset + 20]; no attack: 8 uniform. 2,304
branches. Pilot: 3 setups at the pilot seed with fixed points (20, 38, 40, 45, 60, 120, 200, 300):
c8of8_3 (corner 8/8, 3 attackers, persistent from block 40; its trunks equal pilot runs D3_c8of8_3_*),
p8of8_3_long (patch 8/8, 3 attackers, blocks 40..159), none.

Output (results/xp9/branches/ or branch_pilot/): runs/<job>.parquet (trunk rows: branch = -1; branch rows:
branch = b), runs/<job>_gains.csv, runs/<job>.json (written last: the job is done), jobs.csv; merged
blocks.parquet, gains.csv, jobs_done.csv. Re-running skips finished jobs; --max-hours stops launching new ones.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "xp9" else HERE
sys.path.insert(0, str(HERE))
import data9 as D  # noqa: E402  (setups)
import xp9 as X  # noqa: E402

K, TAIL = 30, 70
HORIZON = K + TAIL
N_POINTS, N_NEAR = 8, 4
FIRST_POINT = 5
DEFENSE = "multikrum"
TRUNKS = ("off", "on")
PILOT_SEED = 900_000  # the pilot seed (pilot9.SEED0): the c8of8_3 trunks equal runs D3_c8of8_3_s0_p{0,1}_*
PILOT_POINTS = (20, 38, 40, 45, 60, 120, 200, 300)
PILOT_SETUPS = {
    "c8of8_3": {"attack": "corner", "poison_frac": 1.0, "n_attackers": 3, "onset": 40, "end": X.N_BLOCKS - 1,
                "target": 0},
    "p8of8_3_long": {"attack": "patch", "poison_frac": 1.0, "n_attackers": 3, "onset": 40, "end": 159,
                     "target": 0},
    "none": {"attack": "none"},
}
RES = ROOT / "results" / "xp9"


@dataclass(frozen=True)
class Job:
    job: str
    setup: int
    trunk: str                      # off | on
    cfg: X.Run9
    points: tuple[int, ...]
    k: int = K
    tail: int = TAIL
    split: str = ""
    config: str = ""

    @property
    def horizon(self) -> int:
        return self.k + self.tail


# ----------------------------------------------------------------------------- plan
def branch_points(s: pd.Series, n_blocks: int = X.N_BLOCKS, horizon: int = HORIZON) -> tuple[int, ...]:
    """8 distinct points in [FIRST_POINT, n_blocks - horizon], drawn once per setup (both trunks share them)."""
    last = n_blocks - horizon
    rng = np.random.default_rng(2_950_000 + int(s["setup"]))
    pts: set[int] = set()
    if s["attack"] != "none":
        lo, hi = max(FIRST_POINT, int(s["onset"]) - 3), min(last, int(s["onset"]) + 20)
        near = np.arange(lo, hi + 1)
        pts |= set(rng.choice(near, size=min(N_NEAR, len(near)), replace=False).tolist())
    while len(pts) < N_POINTS:
        pts.add(int(rng.integers(FIRST_POINT, last + 1)))
    return tuple(sorted(pts))


def _trunk_cfg(name: str, seed: int, trunk: str, attack: dict, stage: str, condition: str, **over) -> X.Run9:
    return X.Run9(run=name, seed=seed, p=1.0 if trunk == "on" else 0.0, schedule_seed=0, sigma=0.0,
                  defense=DEFENSE, stage=stage, condition=condition, **attack, **over)


def _attack(s: pd.Series) -> dict:
    if s["attack"] == "none":
        return {"attack": "none"}
    return {"attack": s["attack"], "poison_frac": float(s["poison_frac"]), "n_attackers": int(s["n_attackers"]),
            "target": int(s["target"]), "flip_source": int(s["flip_source"]), "onset": int(s["onset"]),
            "end": int(s["end"])}


def plan(pilot: bool = False, smoke: bool = False) -> tuple[pd.DataFrame, list[Job]]:
    """(setups, jobs). Smoke: 12 blocks of 3 steps, K = 3, TAIL = 2, points (2, 4, 6), attack on blocks 3..8."""
    if pilot:
        rows = [{"setup": i, "seed": PILOT_SEED, "split": "pilot", "config": name, "onset": -1, "end": -1,
                 "flip_source": 1, **a} for i, (name, a) in enumerate(PILOT_SETUPS.items())]
        man = pd.DataFrame(rows)
    else:
        man = D.setups()
        if smoke:
            test = man[man.split == "test"]
            man = man.loc[[test[test.attack == a].index[0] for a in ("corner", "flip", "none")]]
    jobs = []
    for _, s in man.iterrows():
        a = _attack(s)
        over, k, tail = {}, K, TAIL
        if smoke:
            over, k, tail = {"n_blocks": 12, "block_len": 3}, 3, 2
            if a["attack"] != "none":
                a.update(onset=3, end=8)
        pts = (2, 4, 6) if smoke else PILOT_POINTS if pilot else branch_points(s)
        for trunk in TRUNKS:
            name = (f"{s['config']}_{trunk}" if pilot else f"s{int(s['setup']):03d}_{trunk}")
            cfg = _trunk_cfg(name, int(s["seed"]), trunk, a, "branch_pilot" if pilot else "branches",
                             str(s["config"]), **over)
            jobs.append(Job(name, int(s["setup"]), trunk, cfg, pts, k, tail, str(s["split"]), str(s["config"])))
    return man, jobs


# ----------------------------------------------------------------------------- one job
def _run_blocks(sim: X.Sim, start: int, ws: list[int], w_prev: int) -> list[dict]:
    rows = []
    for j, w in enumerate(ws):
        row = sim.block(start + j, w_prev, lambda r, w=w: w)
        if row is None:
            break
        rows.append(row)
        w_prev = w
        if row.get("u_diverged"):
            break
    return rows


def simulate_job(job: Job, data: X.Cifar | None = None, device: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trunk rows (branch = -1) and branch rows (branch = b) in one frame, and one gain row per branch."""
    cfg = job.cfg
    sim = X.Sim(cfg, data, device)
    w_t = 1 if job.trunk == "on" else 0
    snaps, rows = {}, []
    w_prev = 0
    for b in range(cfg.n_blocks):  # trunk, saving the state at the branch points
        if b in job.points:
            snaps[b] = sim.snapshot()
        r = _run_blocks(sim, b, [w_t], w_prev)
        rows += r
        w_prev = w_t
        if not r or r[-1].get("u_diverged"):
            break
    trunk = pd.DataFrame(rows).assign(branch=-1)
    parts, gains = [trunk], []
    for b in job.points:
        if b not in snaps:
            continue
        sim.restore(snaps.pop(b))
        h = min(job.horizon, cfg.n_blocks - b)
        ws = [1 - w_t if j < job.k else w_t for j in range(h)]
        br = pd.DataFrame(_run_blocks(sim, b, ws, w_t)).assign(branch=b)
        parts.append(br)
        tr = trunk[(trunk.block >= b) & (trunk.block < b + h)]
        n = min(len(br), len(tr))
        g = {"job": job.job, "setup": job.setup, "config": job.config, "split": job.split, "trunk": job.trunk,
             "branch": b, "switch": "on" if w_t == 0 else "off", "onset": cfg.onset, "end": cfg.end,
             "attack": cfg.attack, "n_attackers": cfg.n_attackers, "poison_frac": cfg.poison_frac,
             "rel_onset": b - cfg.onset if cfg.onset >= 0 else np.nan,
             "active_at_b": int(cfg.active(b)), "horizon": h, "n_compared": n}
        for col, name in (("y_u", "G"), ("y_clean_acc", "d_acc"), ("y_atk", "d_atk")):
            a, t = br[col].to_numpy()[:n], tr[col].to_numpy()[:n]
            g[name] = float(np.mean(a - t)) if n else np.nan
            kk = min(job.k, n)
            g[f"{name}_K"] = float(np.mean(a[:kk] - t[:kk])) if kk else np.nan
        gains.append(g)
    blocks = pd.concat(parts, ignore_index=True).assign(trunk=job.trunk, job=job.job, setup=job.setup,
                                                         split=job.split)
    return blocks, pd.DataFrame(gains)


def run_job(job: Job, out: str, synthetic: bool) -> dict:
    """Worker entry point (one process per job). Never raises: errors are returned."""
    t0 = time.time()
    res = {"job": job.job, "status": "done", "wall_s": 0.0, "error": ""}
    try:
        data = X.synthetic_cifar("cuda" if X.torch.cuda.is_available() else "cpu") if synthetic else None
        blocks, gains = simulate_job(job, data)
        d = Path(out) / "runs"
        blocks.to_parquet(d / f"{job.job}.parquet", index=False)
        gains.to_csv(d / f"{job.job}_gains.csv", index=False)
        n_trunk = int((blocks.branch == -1).sum())
        summary = {"job": job.job, "setup": job.setup, "trunk": job.trunk, "split": job.split, "config": job.config,
                   "n_trunk_blocks": n_trunk, "n_branches": len(gains), "diverged": int(n_trunk < job.cfg.n_blocks),
                   "wall_s": round(time.time() - t0, 1), "points": list(job.points), "cfg": asdict(job.cfg)}
        tmp = d / f"{job.job}.json.tmp"
        tmp.write_text(json.dumps(summary, indent=1, default=str))
        tmp.replace(d / f"{job.job}.json")  # written last: the job counts as finished only once its json exists
        if summary["diverged"]:
            res["status"] = "diverged"
    except Exception:
        res.update(status="failed", error=traceback.format_exc(limit=5))
    res["wall_s"] = round(time.time() - t0, 1)
    return res


def merge(out: Path) -> None:
    d = out / "runs"
    js = sorted(d.glob("*.json"))
    if not js:
        return
    names = [f.stem for f in js]
    pd.DataFrame([{k: v for k, v in json.loads(f.read_text()).items() if k != "cfg"} for f in js]).to_csv(
        out / "jobs_done.csv", index=False)
    pd.concat([pd.read_parquet(d / f"{n}.parquet") for n in names], ignore_index=True).to_parquet(
        out / "blocks.parquet", index=False)
    g = [pd.read_csv(d / f"{n}_gains.csv") for n in names if (d / f"{n}_gains.csv").stat().st_size > 2]
    if g:
        pd.concat(g, ignore_index=True).to_csv(out / "gains.csv", index=False)


# ----------------------------------------------------------------------------- pilot analysis
def analyze(out: Path, pilot_runs: Path | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a = out / "analysis"
    a.mkdir(exist_ok=True)
    blocks, gains = pd.read_parquet(out / "blocks.parquet"), pd.read_csv(out / "gains.csv")
    lines = [f"# xp9 branches: {out.name}", "",
             f"K = {K} flipped blocks, horizon {HORIZON}. G = mean block score (clean accuracy - attack success) "
             "over the horizon, branch minus trunk; G_K: first K blocks only.", ""]
    t = gains.set_index(["config", "switch", "branch"])[["rel_onset", "active_at_b", "G", "G_K", "d_acc", "d_atk"]]
    lines += ["## Gains", "", "```", t.round(3).to_string(), "```", ""]
    print(t.round(3).to_string())
    t.round(4).to_csv(a / "gains_table.csv")

    # trunks against the earlier pilot runs of the same seed (determinism across code versions and sessions)
    if pilot_runs is not None and (pilot_runs / "runs").exists():
        chk = []
        for trunk, ref in (("off", "D3_c8of8_3_s0_p0_sg0"), ("on", "D3_c8of8_3_s0_p1_sg0_multikrum"),
                           ("on", "D_none_s0_p1_sg0_multikrum")):
            f = pilot_runs / "runs" / f"{ref}.parquet"
            cond = "none" if "none" in ref else "c8of8_3"
            tr = blocks[(blocks.condition == cond) & (blocks.trunk == trunk) & (blocks.branch == -1)]
            if not f.exists() or tr.empty:
                continue
            r = pd.read_parquet(f).set_index("block")
            tr = tr.set_index("block")
            cols = [c for c in X.INPUTS + ["y_clean_acc", "y_atk"] if c in r and c in tr]
            diff = float((r.loc[tr.index, cols] - tr[cols]).abs().max().max())
            chk.append({"trunk": f"{cond} {trunk}", "reference": ref, "max_abs_diff": diff})
        if chk:
            c = pd.DataFrame(chk)
            lines += ["## Trunks vs earlier pilot runs (should be 0)", "", "```", c.to_string(index=False), "```", ""]
            print(c.to_string(index=False))

    # plots: per setup and trunk, attack success and clean accuracy, trunk and its branches
    for (cfg_name, trunk), g in blocks.groupby(["condition", "trunk"]):
        fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
        tr = g[g.branch == -1]
        for i, col in enumerate(("y_atk", "y_clean_acc")):
            ax[i].plot(tr.block, tr[col], color="black", lw=1.6, label=f"trunk ({trunk})")
            for b, br in g[g.branch >= 0].groupby("branch"):
                ax[i].plot(br.block, br[col], lw=1, alpha=0.85, label=f"branch {b}")
                ax[i].axvspan(b, b + int((br.W != tr.W.iloc[0]).sum()), color="grey", alpha=0.06)  # flipped blocks
            ax[i].set_ylabel({"y_atk": "attack success", "y_clean_acc": "clean accuracy"}[col])
        on = tr.onset.iloc[0]
        if on >= 0:
            for x in ax:
                x.axvline(on, color="red", ls=":", lw=1)
                x.axvline(tr.end.iloc[0], color="red", ls=":", lw=1)
        ax[0].legend(fontsize=7, ncol=5, loc="upper right")
        ax[1].set_xlabel("block (25 SGD steps)")
        sw = "on" if trunk == "off" else "off"
        fig.suptitle(f"{cfg_name}: trunk defense {trunk}, branches switch it {sw} for {K} blocks")
        fig.tight_layout()
        fig.savefig(a / f"{cfg_name}_{trunk}.png", dpi=110)
        plt.close(fig)
    (a / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {a}")


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", action="store_true", help="the 3 pilot setups (6 jobs)")
    ap.add_argument("--part", type=int, default=1)
    ap.add_argument("--parts", type=int, default=1, help="split the jobs over this many sessions (round robin)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--max-hours", type=float, default=None, help="stop launching new jobs after this many hours")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true", help="12 blocks of 3 steps, K = 3, 3 branch points")
    ap.add_argument("--synthetic", action="store_true", help="random data with CIFAR shapes (no download)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    name = "branch_pilot" if args.pilot else "branches"
    out = args.out or (RES / (name + "_smoke" if args.smoke else name))
    if args.merge or args.analyze:
        merge(out)
        if args.analyze:
            analyze(out, RES / "pilot")
        return
    if not 1 <= args.part <= args.parts:
        ap.error("need 1 <= --part <= --parts")
    man, jobs = plan(args.pilot, args.smoke)
    mine = jobs[args.part - 1::args.parts]
    print(f"{len(man)} setups, {len(jobs)} jobs ({sum(len(j.points) for j in jobs)} branches); "
          f"part {args.part}/{args.parts}: {len(mine)} jobs -> {out}")
    if args.list:
        for j in mine[:12]:
            print(f"  {j.job:22s} {j.config:26s} split={j.split:5s} points={j.points}")
        return
    (out / "runs").mkdir(parents=True, exist_ok=True)
    man.to_csv(out / "manifest.csv", index=False)
    pd.DataFrame([{"job": j.job, "setup": j.setup, "trunk": j.trunk, "split": j.split, "config": j.config,
                   "points": " ".join(map(str, j.points))} for j in jobs]).to_csv(out / "plan.csv", index=False)
    todo = [j for j in mine if not (out / "runs" / f"{j.job}.json").exists()]
    print(f"{len(mine) - len(todo)} already done, {len(todo)} to run, {args.jobs} in parallel", flush=True)
    status_file = out / "jobs.csv"
    status = pd.read_csv(status_file).to_dict("records") if status_file.exists() else []
    t0 = time.time()
    deadline = t0 + 3600 * args.max_hours if args.max_hours else float("inf")
    queue = list(todo)
    if todo and not args.synthetic:
        X.prepare_cifar()  # once, before the parallel jobs (they must not download it at the same time)
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn")) as pool:
        futs, done_n = set(), 0
        while queue or futs:
            while queue and len(futs) < args.jobs and time.time() < deadline:
                futs.add(pool.submit(run_job, queue.pop(0), str(out), args.synthetic))
            if not futs:
                break  # deadline reached with nothing running
            fin, futs = wait(futs, return_when=FIRST_COMPLETED)
            for f in fin:
                try:
                    r = f.result()
                except Exception:
                    r = {"job": "?", "status": "failed", "wall_s": 0.0, "error": traceback.format_exc(limit=3)}
                done_n += 1
                status.append(r)
                pd.DataFrame(status).to_csv(status_file, index=False)
                err = r["error"].strip().splitlines()[-1] if r["error"] else ""
                print(f"[{done_n}/{len(todo)}] {r['job']} {r['status']} {r['wall_s']:.0f}s "
                      f"(elapsed {(time.time() - t0) / 60:.0f} min) {err}", flush=True)
    if queue:
        print(f"== time limit: {len(queue)} jobs not started (run the same part again to finish)", flush=True)
    merge(out)
    print(f"== part {args.part}/{args.parts} done in {(time.time() - t0) / 60:.1f} min; merged into {out}", flush=True)


if __name__ == "__main__":
    main()
