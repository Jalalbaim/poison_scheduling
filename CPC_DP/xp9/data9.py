"""xp9 data: the 720 logged runs (random, recorded defense) + 132 ground-truth runs on the test setups.

    ../.venv/Scripts/python xp9/data9.py --list                       # plan and counts, run nothing
    ../.venv/Scripts/python xp9/data9.py --part 1 --parts 6 --jobs 4  # one Kaggle session (1/6)
    ../.venv/Scripts/python xp9/data9.py --smoke --synthetic          # tiny runs on random data
    ../.venv/Scripts/python xp9/data9.py --merge                      # rebuild the merged files

Defense (W_b = 1): Multi-Krum, f = 3, m = 7 (the library default n - 2f - 3), chosen by the pilot (stages D-D3):
it stops fully poisoned workers (<= 3 attackers) and costs ~0.13 clean accuracy while on; off, the accuracy
comes back within ~50 blocks. Outcome for labels: the block score y_u = clean accuracy - attack success,
averaged over blocks (J_mean; from the plan start for ground-truth runs: J_mean_from_plan), not the final value
(both the backdoor and the defense cost fade once they stop).

Setups (manifest.csv, one row each). A setup = one seed + one attack draw, shared by its 5 logged runs:
  * 24 attack configurations x 4 seeds = 96 attacked setups; 48 no-attack setups.
  * Attack draw per setup: attackers in {1, 3, 5}, target class, flip source class (!= target), onset.
    Onset (blocks): short / long ~ U[10, 290]; persistent ~ U[5, 100] (to the end of the run).
  * Split by seed index: 0, 1 -> train; 2 -> val; 3 -> test. No attack: index % 4, same rule.
Logged runs ("logged", training data): every setup at every p in {0, 0.1, 0.2, 0.3, 0.5}: W_b ~ Bernoulli(p),
  recorded. Same seed across the 5 runs of a setup: same initialisation, data stream and noise (paired across p).
  96 x 5 + 48 x 5 = 720 runs.
Ground-truth runs ("gt", evaluation only, never training data), on the 36 test setups:
  * always on (p = 1): the missing fixed baseline (p = 0 is the logged always-off run);      36 runs
  * from the setup's p = 0.2 logged run, same history until block b0, then a plan:
      attacked (b0 = onset): on to the end / off to the end / on for 30 blocks then off;     72 runs
      no attack (b0 random in [50, 300]): on to the end / off to the end.                     24 runs
  Same seed and same schedule before b0: the run equals the logged run before b0, so model B's prediction for
  that plan, from that history, can be checked against what really happens.
Total 852 runs.

Output (results/xp9/data/): manifest.csv, plan.csv, runs/<run>.parquet + .json, jobs.csv; merged blocks.parquet
and runs.csv. Re-running skips finished runs. --max-hours stops launching new runs (Kaggle's 12 h limit).
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "xp9" else HERE
sys.path.insert(0, str(HERE))
import pilot9 as P  # noqa: E402  (run_one, merge)
import xp9 as X  # noqa: E402

SEED0 = 950_000
P_LOG = (0.0, 0.1, 0.2, 0.3, 0.5)
N_SEEDS, N_NONE = 4, 48
GT_BASE_P = 0.2
DEFENSE = "multikrum"  # m = 7
SHORT, LONG = 30, 120
ATTACKERS = (1, 3, 5)
SPLIT = {0: "train", 1: "train", 2: "val", 3: "test"}
RES = ROOT / "results" / "xp9" / "data"


def configs() -> list[dict]:
    """The 24 attack configurations."""
    out = []
    for fam in ("corner", "patch"):
        for k in (2, 4, 8):
            for dur in ("short", "long", "persistent"):
                out.append({"config": f"{fam} {k}/8 {dur}", "attack": fam, "poison_frac": k / 8, "duration": dur})
    for k in (4, 8):
        for dur in ("short", "long", "persistent"):
            out.append({"config": f"flip {k}/8 {dur}", "attack": "flip", "poison_frac": k / 8, "duration": dur})
    return out


def setups() -> pd.DataFrame:
    rows = []
    groups = [(c, N_SEEDS) for c in configs()] + [(None, N_NONE)]
    for c, n in groups:
        for k in range(n):
            i = len(rows)
            rng = np.random.default_rng(1_950_000 + i)
            row = {"setup": i, "seed": SEED0 + i, "seed_index": k, "split": SPLIT[k % 4],
                   "config": "no attack", "attack": "none", "duration": "none", "poison_frac": 0.0,
                   "n_attackers": 0, "target": 0, "flip_source": 1, "onset": -1, "end": -1,
                   "gt_start": int(rng.integers(50, 301))}
            if c is not None:
                dur = c["duration"]
                onset = int(rng.integers(5, 101)) if dur == "persistent" else int(rng.integers(10, 291))
                end = X.N_BLOCKS - 1 if dur == "persistent" else onset + (SHORT if dur == "short" else LONG) - 1
                target = int(rng.integers(10))
                src = int(rng.choice([v for v in range(10) if v != target]))
                row.update(config=c["config"], attack=c["attack"], duration=dur, poison_frac=c["poison_frac"],
                           n_attackers=int(rng.choice(ATTACKERS)), target=target, flip_source=src,
                           onset=onset, end=end, gt_start=onset)
            rows.append(row)
    return pd.DataFrame(rows)


def _cfg(s, p: float, stage: str, plan: str = "", smoke: bool = False) -> X.Run9:
    attacked = s["attack"] != "none"
    onset, end, start = int(s["onset"]), int(s["end"]), int(s["gt_start"])
    over = {}
    if smoke:  # 8 blocks of 4 steps; attack on blocks 2..5 (persistent: 2..7); plans start at block 2 (or 3)
        over = {"n_blocks": 8, "block_len": 4}
        if attacked:
            onset, end = 2, 7 if s["duration"] == "persistent" else 5
        start = onset if attacked else 3
    i = int(s["setup"])
    name = f"{stage}_s{i:03d}_p{p:g}" + (f"_{plan}{start}" if plan else "")
    return X.Run9(run=name, seed=int(s["seed"]), p=p, schedule_seed=8_000_000 + 1_000 * i + int(round(p * 100)),
                  sigma=0.0, defense=DEFENSE, attack=s["attack"], poison_frac=float(s["poison_frac"]),
                  n_attackers=int(s["n_attackers"]), target=int(s["target"]), flip_source=int(s["flip_source"]),
                  onset=onset if attacked else -1, end=end if attacked else -1, stage=stage,
                  condition=s["config"], plan=plan, plan_start=start if plan else -1, **over)


def plan(smoke: bool = False) -> tuple[pd.DataFrame, list[X.Run9]]:
    s = setups()
    if smoke:  # the test setup of one configuration per family + one no-attack test setup
        test = s[s.split == "test"]
        pick = [test[test.attack == a].index[0] for a in ("corner", "patch", "flip", "none")]
        s = s.loc[pick]
    runs = [_cfg(r, p, "logged", smoke=smoke) for _, r in s.iterrows() for p in P_LOG]
    for _, r in s[s.split == "test"].iterrows():
        runs.append(_cfg(r, 1.0, "gt", smoke=smoke))                       # always on
        plans = ("on", "off", "on30") if r["attack"] != "none" else ("on", "off")
        runs += [_cfg(r, GT_BASE_P, "gt", pl, smoke) for pl in plans]
    return s, runs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", type=int, default=1)
    ap.add_argument("--parts", type=int, default=1, help="split the runs over this many sessions (round robin)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--max-hours", type=float, default=None, help="stop launching new runs after this many hours")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true", help="4 test setups, 8 blocks of 4 steps")
    ap.add_argument("--synthetic", action="store_true", help="random data with CIFAR shapes (no download)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    out = args.out or (RES.parent / "data_smoke" if args.smoke else RES)
    if args.merge:
        P.merge(out)
        print(f"merged {out}")
        return
    if not 1 <= args.part <= args.parts:
        ap.error("need 1 <= --part <= --parts")
    man, runs = plan(args.smoke)
    mine = runs[args.part - 1::args.parts]
    n_log = sum(r.stage == "logged" for r in runs)
    print(f"{len(man)} setups ({man.split.value_counts().to_dict()}); {len(runs)} runs = {n_log} logged + "
          f"{len(runs) - n_log} ground truth; part {args.part}/{args.parts}: {len(mine)} runs -> {out}")
    if args.list:
        print(man.groupby(["config", "split"]).size().unstack(fill_value=0).to_string())
        return
    (out / "runs").mkdir(parents=True, exist_ok=True)
    man.to_csv(out / "manifest.csv", index=False)
    pd.DataFrame([asdict(r) for r in runs]).to_csv(out / "plan.csv", index=False)
    todo = [r for r in mine if not (out / "runs" / f"{r.run}.json").exists()]
    print(f"{len(mine) - len(todo)} already done, {len(todo)} to run, {args.jobs} in parallel", flush=True)
    status_file = out / "jobs.csv"
    status = pd.read_csv(status_file).to_dict("records") if status_file.exists() else []
    t0 = time.time()
    deadline = t0 + 3600 * args.max_hours if args.max_hours else float("inf")
    queue = list(todo)
    if todo and not args.synthetic:
        X.prepare_cifar()  # once, before the parallel runs (they must not download it at the same time)
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn")) as pool:
        futs = set()
        done_n = 0
        while queue or futs:
            while queue and len(futs) < args.jobs and time.time() < deadline:
                futs.add(pool.submit(P.run_one, queue.pop(0), str(out), args.synthetic))
            if not futs:
                break  # deadline reached with nothing running
            fin, futs = wait(futs, return_when=FIRST_COMPLETED)
            for f in fin:
                try:
                    r = f.result()
                except Exception:
                    r = {"run": "?", "stage": "", "status": "failed", "wall_s": 0.0,
                         "error": traceback.format_exc(limit=3)}
                done_n += 1
                status.append(r)
                pd.DataFrame(status).to_csv(status_file, index=False)
                err = r["error"].strip().splitlines()[-1] if r["error"] else ""
                print(f"[{done_n}/{len(todo)}] {r['run']} {r['status']} {r['wall_s']:.0f}s "
                      f"(elapsed {(time.time() - t0) / 60:.0f} min) {err}", flush=True)
    if queue:
        print(f"== time limit: {len(queue)} runs not started (run the same part again to finish)", flush=True)
    P.merge(out)
    print(f"== part {args.part}/{args.parts} done in {(time.time() - t0) / 60:.1f} min; merged into {out}", flush=True)


if __name__ == "__main__":
    main()
