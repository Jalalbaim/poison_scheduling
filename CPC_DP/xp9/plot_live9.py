"""xp9 live test: one figure per test setup with the 4 policies together (always off, always on, A, B).
Port of xp8/plot_live8.py.

    ../.venv/Scripts/python xp9/plot_live9.py

Panels: clean accuracy | attack success (attacked) or clean acc minus always off (no attack)
        | Multi-Krum on/off chosen by A and by B | predicted gain of A and of B.
Output: results/xp9/learn/plots_AB/sNNN_<config>.png, overview_score.png, grid_<attack>.png, live_AB_by_setup.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import live9 as V  # noqa: E402

COLOR, INK, INK2, SHADE = V.COLOR, V.INK, V.INK2, V.SHADE
LABEL = {"off": "always off", "on": "always on", "A": "model A", "B": "model B"}
BG = "#fcfcfb"
RATIOS = [3, 2.2, 0.9, 1.8]


def _bands(ax, w: np.ndarray, x: np.ndarray, y0: float, h: float, color: str) -> None:
    w = np.r_[0, w, 0]
    starts, ends = np.flatnonzero(np.diff(w) == 1), np.flatnonzero(np.diff(w) == -1)
    ax.broken_barh([(x[a], x[b - 1] + 1 - x[a]) for a, b in zip(starts, ends)], (y0, h), facecolor=color, lw=0)


def plot_setup(r, live: dict, off: pd.DataFrame, on: pd.DataFrame, srow: dict, f: Path | None, axes=None) -> None:
    attacked = r.attack != "none"
    own = axes is None
    if own:
        fig, axes = plt.subplots(4, 1, figsize=(10, 8.4), sharex=True, gridspec_kw={"height_ratios": RATIOS})
        fig.patch.set_facecolor(BG)
    n = len(off)
    for ax in axes:
        ax.set_facecolor(BG)
        V._style(ax)
        if attacked and r.onset < n:
            ax.axvspan(r.onset, min(r.end, n - 1), color=SHADE, lw=0, zorder=0)
    series = [("off", off), ("on", on), ("A", live["A"]), ("B", live["B"])]
    for k, d in series:
        axes[0].plot(d.block, d.y_clean_acc, color=COLOR[k], lw=1.8 if k in "AB" else 1.3, label=LABEL[k])
    axes[0].set_ylabel("clean accuracy", color=INK2, fontsize=9)
    if attacked:
        for k, d in series:
            axes[1].plot(d.block, d.y_atk.fillna(0), color=COLOR[k], lw=1.8 if k in "AB" else 1.3)
        axes[1].set_ylabel("attack success", color=INK2, fontsize=9)
        axes[1].set_ylim(-0.03, 1.03)
    else:
        base = off.y_clean_acc.to_numpy()
        for k, d in series:
            axes[1].plot(d.block, d.y_clean_acc.to_numpy() - base[:len(d)], color=COLOR[k],
                         lw=1.8 if k in "AB" else 1.3)
        axes[1].set_ylabel("clean acc\nminus always off", color=INK2, fontsize=9)
    ax = axes[2]
    for i, k in enumerate(("A", "B")):
        y0 = 1 - i
        ax.broken_barh([(0, n)], (y0 + 0.1, 0.8), facecolor="#ecebe7", lw=0)
        _bands(ax, live[k].W.to_numpy(), live[k].block.to_numpy(), y0 + 0.1, 0.8, COLOR[k])
    ax.set_yticks([1.5, 0.5], ["A", "B"])
    ax.set_ylim(0, 2)
    ax.grid(False)
    ax.set_ylabel("Multi-Krum on\n(coloured)", color=INK2, fontsize=9)
    ax = axes[3]
    for k in ("A", "B"):
        ax.plot(live[k].block, live[k].g_hat, color=COLOR[k], lw=1)
    ax.axhline(0, color=INK2, lw=0.8, ls=":")
    ax.set_ylabel("predicted gain\n(> 0: on)", color=INK2, fontsize=9)
    ax.set_xlabel("block (25 SGD steps)" + ("   (grey: attack active)" if attacked else ""), color=INK2, fontsize=9)
    title = f"{r.config}  ·  {r.n_attackers} attacker(s)  ·  setup {int(r.setup)}"
    sub = (f"score  off {srow['J_off']:.3f} · on {srow['J_on']:.3f} · A {srow['J_A']:.3f} · "
           f"B {srow['J_B']:.3f}   |   Multi-Krum on: A {srow['defend_rate_A']:.0%} ({srow['switches_A']} switches), "
           f"B {srow['defend_rate_B']:.0%} ({srow['switches_B']} switches)")
    if own:
        axes[0].legend(loc="lower right", fontsize=8, frameon=False, ncol=4)
        fig.suptitle(title, color=INK, fontsize=11, x=0.06, ha="left")
        fig.text(0.06, 0.94, sub, color=INK2, fontsize=8.5)
        fig.tight_layout(rect=(0, 0, 1, 0.935))
        fig.savefig(f, dpi=110)
        plt.close(fig)
    else:
        axes[0].set_title(f"{r.config} · {r.n_attackers} att. · s{int(r.setup)}\nJ: off {srow['J_off']:.2f} "
                          f"on {srow['J_on']:.2f} A {srow['J_A']:.2f} B {srow['J_B']:.2f}",
                          fontsize=8, color=INK, loc="left")


def overview(s: pd.DataFrame, f: Path) -> None:
    """Per test setup: score of A and of B minus the better of the two fixed policies (0 = as good as the best)."""
    s = s.sort_values(["attack", "config", "setup"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    V._style(ax)
    best = s[["J_off", "J_on"]].max(axis=1)
    x = np.arange(len(s))
    for k, dx in (("A", -0.2), ("B", 0.2)):
        ax.bar(x + dx, s[f"J_{k}"] - best, width=0.38, color=COLOR[k], label=f"{LABEL[k]} minus best fixed policy")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, [f"{c} (s{int(i)})" for c, i in zip(s.config, s.setup)], rotation=75, ha="right", fontsize=7)
    ax.set_ylabel("score minus best of\n(always off, always on)", color=INK2, fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.set_title(f"Live test, {len(s)} test setups: how far each model is from the better fixed policy (in hindsight)",
                 color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(f, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=Path, default=V.ROOT / "results" / "xp9")
    args = ap.parse_args()
    learn = args.res / "learn"
    out = learn / "plots_AB"
    out.mkdir(exist_ok=True)
    man = pd.read_csv(args.res / "branches" / "manifest.csv").drop_duplicates("setup").set_index("setup", drop=False)
    traj = {k: pd.read_parquet(learn / k / "live" / "trajectories.parquet") for k in ("A", "B")}
    summ = {k: pd.read_csv(learn / k / "live" / "summary.csv").set_index("setup") for k in ("A", "B")}
    s = summ["A"][["attack", "config", "n_attackers", "J_off", "J_on"]].copy()
    for k in ("A", "B"):
        s[f"J_{k}"] = summ[k].J_model
        s[f"defend_rate_{k}"] = summ[k].defend_rate
        s[f"switches_{k}"] = summ[k].switches
    s["setup"] = s.index
    s.index.name = None
    setups = sorted(s.index)
    tr = V.trunks(args.res, setups)
    data = {}
    for sid in setups:
        live = {k: traj[k][traj[k].setup == sid].sort_values("block") for k in ("A", "B")}
        off, on = tr[(tr.setup == sid) & (tr.trunk == "off")], tr[(tr.setup == sid) & (tr.trunk == "on")]
        assert len(off) == len(on) == len(live["A"]) == len(live["B"]), sid
        data[sid] = (live, off, on)
        r = man.loc[sid]
        name = str(r.config).replace(" ", "_").replace("/", "of")
        plot_setup(r, live, off, on, s.loc[sid].to_dict(), out / f"s{sid:03d}_{name}.png")
    overview(s, out / "overview_score.png")
    # one grid per attack kind: the 4 panels for every test setup of that kind
    for fam, g in s.groupby("attack"):
        ids = list(g.sort_values(["config", "setup"]).index)
        cols = 3
        rows = int(np.ceil(len(ids) / cols))
        fig = plt.figure(figsize=(5.2 * cols, 4.6 * rows))
        fig.patch.set_facecolor(BG)
        sub = fig.add_gridspec(rows, cols, hspace=0.45, wspace=0.25)
        for i, sid in enumerate(ids):
            inner = sub[i // cols, i % cols].subgridspec(4, 1, height_ratios=RATIOS, hspace=0.08)
            axes = [fig.add_subplot(inner[j]) for j in range(4)]
            for a in axes[:-1]:
                a.tick_params(labelbottom=False)
            live, off, on = data[sid]
            plot_setup(man.loc[sid], live, off, on, s.loc[sid].to_dict(), None, axes=axes)
            for a in axes:
                a.set_ylabel("")
                a.set_xlabel("")
        handles = [plt.Line2D([], [], color=COLOR[k], lw=2) for k in ("off", "on", "A", "B")]
        fig.legend(handles, [LABEL[k] for k in ("off", "on", "A", "B")], loc="upper right", ncol=4, frameon=False,
                   fontsize=9)
        second = "attack success" if fam != "none" else "acc minus off"
        fig.suptitle(f"{fam}: rows = clean acc · {second} · Multi-Krum on (A, B) · predicted gain   (x: block)",
                     color=INK, fontsize=11, x=0.02, ha="left")
        fig.savefig(out / f"grid_{fam}.png", dpi=90, bbox_inches="tight", facecolor=BG)
        plt.close(fig)
    s.to_csv(out / "live_AB_by_setup.csv", index=False)
    print(f"wrote {len(setups)} setup plots + overview + {s.attack.nunique()} grids to {out}")


if __name__ == "__main__":
    main()
