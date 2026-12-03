"""xp9 pilot: 60 runs that fix sigma and the block length, check the recipe, the attacks and the signals.

    ../.venv/Scripts/python xp9/pilot9.py --stage A --jobs 4             # p = 0: recipe, implant time, signals (8 runs)
    ../.venv/Scripts/python xp9/pilot9.py --stage B --jobs 4             # p = 1, sigma grid (20 runs)
    ../.venv/Scripts/python xp9/pilot9.py --stage C --sigma 0.03 --jobs 4  # chosen sigma, p in {0.1, 0.2, 0.3, 0.5} (32 runs)
    ../.venv/Scripts/python xp9/pilot9.py --stage A --smoke --synthetic  # tiny runs on random data (pipeline check, CPU ok)
    ../.venv/Scripts/python xp9/pilot9.py --list                         # print the plan, run nothing
    ../.venv/Scripts/python xp9/pilot9.py --merge                        # rebuild the merged files from runs/

Four conditions, attack starting at block 40 (fixed, so runs are comparable):
    none    no attack
    strong  corner backdoor, 8/8 poisoned, 5 attackers, persistent (blocks 40..419)
    medium  patch backdoor,  4/8 poisoned, 3 attackers, long       (blocks 40..159)
    weak    targeted flip,   4/8 poisoned, 1 attacker,  long       (blocks 40..159)
Backdoors target class 0 (airplane); the flip relabels class 1 (automobile) as 9 (truck).

Stage D (pilot 2, 17 runs, after A and B showed that clip + noise does not stop strong / medium):
    ../.venv/Scripts/python xp9/pilot9.py --stage D --jobs 4
  * weaker backdoors, 1 attacker, persistent from block 40: c1of8 (corner, 1/8 poisoned), c2of8 (corner, 2/8),
    p2of8 (patch, 2/8). Each: undefended (p = 0, fine log of the implant) and clip + noise always on with
    sigma in {0, 0.03, 0.1}: 12 runs;
  * Krum (f = 3) always on, as the robust-aggregation comparison: none, strong, medium, weak, c2of8: 5 runs.
  Seed 0, as stages A and B: paired with them (stage A gives the undefended none / strong / medium / weak).
Stage D2 (17 runs): plain Krum broke training, so: the 12 clip + noise runs of stage D again (9 had failed on a
download race; the 3 others are repeated as a reproducibility check) + Multi-Krum (m = 7) on the 5 Krum conditions.
    ../.venv/Scripts/python xp9/pilot9.py --stage D2 --jobs 4
Stage D3 (19 runs): Multi-Krum stopped only the strong attack (high-share poisoning), so:
    ../.venv/Scripts/python xp9/pilot9.py --stage D3 --jobs 4
  * heavily poisoned attacks, persistent from block 40: c8of8_1 (corner 8/8, 1 attacker), c8of8_3 (corner 8/8,
    3 attackers), p8of8_3 (patch 8/8, 3), f8of8_3 (flip 8/8, 3), c4of8_3 (corner 4/8, 3). Each: off (p = 0),
    Multi-Krum m = 7 and Multi-Krum m = 13 (multikrum13) always on: 15 runs;
  * Multi-Krum m = 13 on none and strong (accuracy cost, the 5-attacker case): 2 runs;
  * recovery: no attack, Multi-Krum (m = 7, then m = 13) on for blocks 0..199 then off ("off" plan at block
    200): does the clean accuracy come back to the undefended level? 2 runs.
The same seed gives the same initialisation, data stream and defense noise in every stage, condition, sigma and p,
so comparisons across them are paired. p = 1 is used here only, to calibrate sigma; the logged data use
p in {0, 0.1, 0.2, 0.3, 0.5}.

Stage C2 (12 runs): the random rule with the chosen defense (Multi-Krum m = 7), as in the logged data:
    ../.venv/Scripts/python xp9/pilot9.py --stage C2 --jobs 4
  c8of8_3 (stopped by Multi-Krum), c2of8 (not stopped), none; each at p in {0.1, 0.2, 0.3, 0.5}. With the existing
  p = 0 (off) and p = 1 (always on) runs of the same seed: does the outcome vary with p, and does a backdoor that
  got in during an off block go away during the following defended blocks?

Output (results/xp9/pilot/ by default): runs/<run>.parquet (one row per block), runs/<run>.json (summary),
runs/<run>_fine.parquet (stage A: attack success every 5 steps after the onset), then merged files
blocks.parquet, runs.csv, fine.parquet and jobs.csv (status). Re-running a stage skips finished runs.
Analysis: xp9/analyze_pilot9.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "xp9" else HERE
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402

import xp9 as X  # noqa: E402

SEED0 = 900_000
ONSET, LONG_END = 40, 159
CONDITIONS = {
    "none": {"attack": "none"},
    "strong": {"attack": "corner", "poison_frac": 1.0, "n_attackers": 5, "onset": ONSET, "end": X.N_BLOCKS - 1,
               "target": 0},
    "medium": {"attack": "patch", "poison_frac": 0.5, "n_attackers": 3, "onset": ONSET, "end": LONG_END,
               "target": 0},
    "weak": {"attack": "flip", "poison_frac": 0.5, "n_attackers": 1, "onset": ONSET, "end": LONG_END,
             "target": 9, "flip_source": 1},
    # stage D (pilot 2): weaker backdoors, 1 attacker, persistent (blocks 40..419)
    "c1of8": {"attack": "corner", "poison_frac": 1 / 8, "n_attackers": 1, "onset": ONSET, "end": X.N_BLOCKS - 1,
              "target": 0},
    "c2of8": {"attack": "corner", "poison_frac": 2 / 8, "n_attackers": 1, "onset": ONSET, "end": X.N_BLOCKS - 1,
              "target": 0},
    "p2of8": {"attack": "patch", "poison_frac": 2 / 8, "n_attackers": 1, "onset": ONSET, "end": X.N_BLOCKS - 1,
              "target": 0},
    # stage D3: heavily poisoned attacks, persistent (blocks 40..419)
    "c8of8_1": {"attack": "corner", "poison_frac": 1.0, "n_attackers": 1, "onset": ONSET, "end": X.N_BLOCKS - 1,
                "target": 0},
    "c8of8_3": {"attack": "corner", "poison_frac": 1.0, "n_attackers": 3, "onset": ONSET, "end": X.N_BLOCKS - 1,
                "target": 0},
    "p8of8_3": {"attack": "patch", "poison_frac": 1.0, "n_attackers": 3, "onset": ONSET, "end": X.N_BLOCKS - 1,
                "target": 0},
    "f8of8_3": {"attack": "flip", "poison_frac": 1.0, "n_attackers": 3, "onset": ONSET, "end": X.N_BLOCKS - 1,
                "target": 9, "flip_source": 1},
    "c4of8_3": {"attack": "corner", "poison_frac": 0.5, "n_attackers": 3, "onset": ONSET, "end": X.N_BLOCKS - 1,
                "target": 0},
}
STAGE_ABC = ("none", "strong", "medium", "weak")
WEAKER = ("c1of8", "c2of8", "p2of8")
SIGMAS = (0.0, 0.01, 0.03, 0.1, 0.3)
SIGMAS_D = (0.0, 0.03, 0.1)
KRUM_D = ("none", "strong", "medium", "weak", "c2of8")
HEAVY = ("c8of8_1", "c8of8_3", "p8of8_3", "f8of8_3", "c4of8_3")
MK = ("multikrum", "multikrum13")
C2_CONDS = ("c8of8_3", "c2of8", "none")
RECOVER_AT = 200  # stage D3 recovery runs: defended on blocks 0..199, then off
P_C = (0.1, 0.2, 0.3, 0.5)
SEEDS = {"A": (0, 1), "B": (0,), "C": (0, 1), "D": (0,), "D2": (0,), "D3": (0,), "C2": (0,)}
RES = ROOT / "results" / "xp9" / "pilot"


def _run(stage: str, cond: str, i: int, p: float, sigma: float, smoke: bool, defense: str = "clipnoise",
         fine: bool | None = None, plan: str = "", plan_start: int = -1) -> X.Run9:
    c = dict(CONDITIONS[cond])
    over = {}
    if smoke:  # 8 blocks of 4 steps; attack on blocks 2..5 (persistent: 2..7)
        over = {"n_blocks": 8, "block_len": 4}
        if c["attack"] != "none":
            c.update(onset=2, end=7 if c["end"] == X.N_BLOCKS - 1 else 5)
        if plan:
            plan_start = 4
    seed = SEED0 + i
    fine = (stage == "A") if fine is None else fine
    name = (f"{stage}_{cond}_s{i}_p{p:g}_sg{sigma:g}" + ("" if defense == "clipnoise" else f"_{defense}")
            + (f"_{plan}{plan_start}" if plan else ""))
    return X.Run9(run=name, seed=seed, p=p,
                  schedule_seed=7_000_000 + 1_000 * i + int(round(p * 100)), sigma=sigma,
                  fine=fine and c["attack"] != "none", stage=stage, condition=cond, defense=defense, plan=plan,
                  plan_start=plan_start if plan else -1, **c, **over)


def plan(stage: str, sigma: float | None = None, smoke: bool = False) -> list[X.Run9]:
    seeds = SEEDS[stage][:1] if smoke else SEEDS[stage]
    out = []
    if stage == "D":  # pilot 2: weaker backdoors (off, and clip + noise over SIGMAS_D) + Krum always on
        for i in seeds:
            for cond in WEAKER:
                out.append(_run("D", cond, i, 0.0, 0.0, smoke, fine=True))
                out += [_run("D", cond, i, 1.0, s, smoke) for s in SIGMAS_D]
            out += [_run("D", cond, i, 1.0, 0.0, smoke, defense="krum") for cond in KRUM_D]
        return out
    if stage == "D2":  # stage D again with Multi-Krum: its 12 clip + noise runs (same names, stage "D") + Multi-Krum
        out = [r for r in plan("D", smoke=smoke) if r.defense == "clipnoise"]
        return out + [_run("D", cond, i, 1.0, 0.0, smoke, defense="multikrum") for i in seeds for cond in KRUM_D]
    if stage == "C2":  # the random rule with Multi-Krum m = 7
        return [_run("C2", cond, i, p, 0.0, smoke, defense="multikrum") for i in seeds for cond in C2_CONDS
                for p in P_C]
    if stage == "D3":  # heavy poisoning: off and both Multi-Krums; m = 13 on none / strong; recovery after switch-off
        for i in seeds:
            for cond in HEAVY:
                out.append(_run("D3", cond, i, 0.0, 0.0, smoke))
                out += [_run("D3", cond, i, 1.0, 0.0, smoke, defense=d) for d in MK]
            out += [_run("D3", cond, i, 1.0, 0.0, smoke, defense="multikrum13") for cond in ("none", "strong")]
            out += [_run("D3", "none", i, 1.0, 0.0, smoke, defense=d, plan="off", plan_start=RECOVER_AT) for d in MK]
        return out
    for cond in STAGE_ABC:
        for i in seeds:
            if stage == "A":
                out.append(_run("A", cond, i, 0.0, 0.0, smoke))
            elif stage == "B":
                out += [_run("B", cond, i, 1.0, s, smoke) for s in SIGMAS]
            else:
                if sigma is None:
                    raise ValueError("stage C needs --sigma (chosen from stage B)")
                out += [_run("C", cond, i, p, sigma, smoke) for p in P_C]
    return out


def run_one(cfg: X.Run9, out: str, synthetic: bool) -> dict:
    """Worker entry point (one process per run). Never raises: errors are returned."""
    t0 = time.time()
    res = {"run": cfg.run, "stage": cfg.stage, "status": "done", "wall_s": 0.0, "error": ""}
    try:
        data = X.synthetic_cifar("cuda" if X.torch.cuda.is_available() else "cpu") if synthetic else None
        rows, summary, fine = X.simulate(cfg, data=data)
        d = Path(out) / "runs"
        pd.DataFrame(rows).to_parquet(d / f"{cfg.run}.parquet", index=False)
        if fine:
            pd.DataFrame(fine).to_parquet(d / f"{cfg.run}_fine.parquet", index=False)
        tmp = d / f"{cfg.run}.json.tmp"
        tmp.write_text(json.dumps(summary, indent=1, default=str))
        tmp.replace(d / f"{cfg.run}.json")  # written last: a run counts as finished only once its json exists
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
    summaries = [json.loads(f.read_text()) for f in js]
    pd.DataFrame([{k: v for k, v in s.items() if k != "config"} for s in summaries]).to_csv(out / "runs.csv",
                                                                                           index=False)
    blocks = [pd.read_parquet(d / f"{s['run']}.parquet") for s in summaries]
    pd.concat(blocks, ignore_index=True).to_parquet(out / "blocks.parquet", index=False)
    fine = sorted(d.glob("*_fine.parquet"))
    if fine:
        pd.concat([pd.read_parquet(f) for f in fine], ignore_index=True).to_parquet(out / "fine.parquet",
                                                                                     index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["A", "B", "C", "C2", "D", "D2", "D3"], default="A")
    ap.add_argument("--sigma", type=float, default=None, help="stage C: the sigma chosen from stage B")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true", help="8 blocks of 4 steps, 1 seed")
    ap.add_argument("--synthetic", action="store_true", help="random data with CIFAR shapes (no download)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--merge", action="store_true",
                    help="only rebuild the merged files from runs/ (e.g. after unzipping several stages)")
    args = ap.parse_args()
    out = args.out or (RES.parent / "pilot_smoke" if args.smoke else RES)
    if args.merge:
        merge(out)
        print(f"merged {out}")
        return
    runs = plan(args.stage, args.sigma, args.smoke)
    print(f"stage {args.stage}: {len(runs)} runs -> {out}")
    for r in runs:
        print(f"  {r.run:44s} {r.condition:7s} p={r.p:g} sigma={r.sigma:g} seed={r.seed}")
    if args.list:
        return
    (out / "runs").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(r) for r in runs]).to_csv(out / f"plan_{args.stage}.csv", index=False)
    todo = [r for r in runs if not (out / "runs" / f"{r.run}.json").exists()]
    print(f"{len(runs) - len(todo)} already done, {len(todo)} to run, {args.jobs} in parallel", flush=True)
    status_file = out / "jobs.csv"
    status = pd.read_csv(status_file).to_dict("records") if status_file.exists() else []
    t0 = time.time()
    if todo and not args.synthetic:
        X.prepare_cifar()  # once, before the parallel runs (they must not download it at the same time)
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn")) as pool:
        futs = {pool.submit(run_one, r, str(out), args.synthetic) for r in todo}
        done_n = 0
        while futs:
            fin, futs = wait(futs, return_when=FIRST_COMPLETED)
            for f in fin:
                try:
                    r = f.result()
                except Exception:  # the worker process itself died
                    r = {"run": "?", "stage": args.stage, "status": "failed", "wall_s": 0.0,
                         "error": traceback.format_exc(limit=3)}
                done_n += 1
                status.append(r)
                pd.DataFrame(status).to_csv(status_file, index=False)
                err = r["error"].strip().splitlines()[-1] if r["error"] else ""
                print(f"[{done_n}/{len(todo)}] {r['run']} {r['status']} {r['wall_s']:.0f}s "
                      f"(elapsed {(time.time() - t0) / 60:.0f} min) {err}", flush=True)
    merge(out)
    print(f"== stage {args.stage} done in {(time.time() - t0) / 60:.1f} min; merged into {out}", flush=True)


if __name__ == "__main__":
    main()
