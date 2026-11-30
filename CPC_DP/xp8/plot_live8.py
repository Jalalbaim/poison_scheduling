"""xp8 live test: one figure per test setup with the 4 policies together (always off, always on, A, B).

    ../.venv/Scripts/python xp8/plot_live8.py --learn results/xp8/xp8_learn/learn

Panels: clean accuracy | attack success (targeted) or clean acc minus always off (ALIE, SignFlip, none)
        | Krum on/off chosen by A and by B | predicted gain of A and of B.
Output: <learn>/plots_AB/sNNN_<config>.png, <learn>/plots_AB/overview_utility.png, <learn>/plots_AB/grid_<family>.png.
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
import live8 as V  # noqa: E402

COLOR, INK, INK2, SHADE = V.COLOR, V.INK, V.INK2, V.SHADE
LABEL = {"off": "always off", "on": "always on", "A": "model A", "B": "model B"}
BG = "#fcfcfb"


def _bands(ax, w: np.ndarray, steps: np.ndarray, y0: float, h: float, color: str) -> None:
    w = np.r_[0, w, 0]
    starts, ends = np.flatnonzero(np.diff(w) == 1), np.flatnonzero(np.diff(w) == -1)
    ax.broken_barh([(steps[a], steps[b - 1] + 1 - steps[a]) for a, b in zip(starts, ends)], (y0, h),
                   facecolor=color, lw=0)


def plot_setup(r, live: dict, off: pd.DataFrame, on: pd.DataFrame, srow: dict, f: Path, axes=None) -> None:
    targeted = r.attack in V.L.TARGETED
    own = axes is None
    if own:
        fig, axes = plt.subplots(4, 1, figsize=(10, 8.4), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 2.2, 0.9, 1.8]})
        fig.patch.set_facecolor(BG)
    n = len(off)
    for ax in axes:
        ax.set_facecolor(BG)
        V._style(ax)
        if r.family != "none" and r.onset < n:
            ax.axvspan(r.onset, min(r.end, n - 1), color=SHADE, lw=0, zorder=0)
    series = [("off", off), ("on", on), ("A", live["A"]), ("B", live["B"])]
    for k, d in series:
        axes[0].plot(d.step, d.y_clean_acc, color=COLOR[k], lw=1.8 if k in "AB" else 1.3, label=LABEL[k])
    axes[0].set_ylabel("clean accuracy", color=INK2, fontsize=9)
    if targeted:
        for k, d in series:
            axes[1].plot(d.step, d.y_atk.fillna(0), color=COLOR[k], lw=1.8 if k in "AB" else 1.3)
        axes[1].set_ylabel("attack success", color=INK2, fontsize=9)
        axes[1].set_ylim(-0.03, 1.03)
    else:
        base = off.y_clean_acc.to_numpy()
        for k, d in series:
            axes[1].plot(d.step, d.y_clean_acc.to_numpy() - base[:len(d)], color=COLOR[k],
                         lw=1.8 if k in "AB" else 1.3)
        axes[1].set_ylabel("clean acc\nminus always off", color=INK2, fontsize=9)
    ax = axes[2]
    for i, k in enumerate(("A", "B")):
        y0 = 1 - i
        ax.broken_barh([(0, n)], (y0 + 0.1, 0.8), facecolor="#ecebe7", lw=0)
        _bands(ax, live[k].W.to_numpy(), live[k].step.to_numpy(), y0 + 0.1, 0.8, COLOR[k])
    ax.set_yticks([1.5, 0.5], ["A", "B"])
    ax.set_ylim(0, 2)
    ax.grid(False)
    ax.set_ylabel("Krum on\n(coloured)", color=INK2, fontsize=9)
    ax = axes[3]
    for k in ("A", "B"):
        ax.plot(live[k].step, live[k].g_hat, color=COLOR[k], lw=1)
    ax.axhline(0, color=INK2, lw=0.8, ls=":")
    ax.set_ylabel("predicted gain\n(> 0: Krum on)", color=INK2, fontsize=9)
    ax.set_xlabel("SGD step" + ("   (grey: attack active)" if r.family != "none" else ""), color=INK2, fontsize=9)
    title = f"{r.config}  ·  {r.n_attackers} attacker(s)  ·  setup {int(r.setup)}"
    sub = (f"utility  off {srow['U_off']:.3f} · on {srow['U_on']:.3f} · A {srow['U_A']:.3f} · "
           f"B {srow['U_B']:.3f}   |   Krum on: A {srow['defend_rate_A']:.0%} ({srow['switches_A']} switches), "
           f"B {srow['defend_rate_B']:.0%} ({srow['switches_B']} switches)")
    if own:
        axes[0].legend(loc="lower right", fontsize=8, frameon=False, ncol=4)
        fig.suptitle(title, color=INK, fontsize=11, x=0.06, ha="left")
        fig.text(0.06, 0.94, sub, color=INK2, fontsize=8.5)
        fig.tight_layout(rect=(0, 0, 1, 0.935))
        fig.savefig(f, dpi=110)
        plt.close(fig)
    else:
        axes[0].set_title(f"{r.config} · {r.n_attackers} att.\nU: off {srow['U_off']:.2f} on {srow['U_on']:.2f} "
                          f"A {srow['U_A']:.2f} B {srow['U_B']:.2f}", fontsize=8, color=INK, loc="left")


def overview(s: pd.DataFrame, f: Path) -> None:
    """Per test setup: utility of A and of B minus the better of the two fixed policies (0 = as good as the best)."""
    s = s.sort_values(["family", "config", "setup"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    V._style(ax)
    best = s[["U_off", "U_on"]].max(axis=1)
    x = np.arange(len(s))
    for k, dx in (("A", -0.2), ("B", 0.2)):
        ax.bar(x + dx, s[f"U_{k}"] - best, width=0.38, color=COLOR[k], label=f"{LABEL[k]} minus best fixed policy")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, [f"{c} ({n})" for c, n in zip(s.config, s.n_attackers)], rotation=75, ha="right", fontsize=7)
    ax.set_ylabel("utility minus best of\n(always off, always on)", color=INK2, fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.set_title("Live test, 44 test setups: how far each model is from the better fixed policy (in hindsight)",
                 color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(f, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--learn", type=Path, default=V.ROOT / "results" / "xp8" / "xp8_learn" / "learn")
    ap.add_argument("--res", type=Path, default=V.ROOT / "results" / "xp8")
    args = ap.parse_args()
    out = args.learn / "plots_AB"
    out.mkdir(exist_ok=True)
    man = pd.concat([pd.read_csv(p / "manifest.csv") for p in sorted(args.res.glob("part[12]"))])
    man = man.drop_duplicates("setup").set_index("setup", drop=False)
    traj = {k: pd.read_parquet(args.learn / k / "live" / "trajectories.parquet") for k in ("A", "B")}
    summ = {k: pd.read_csv(args.learn / k / "live" / "summary.csv").set_index("setup") for k in ("A", "B")}
    s = summ["A"][["family", "config", "n_attackers", "U_off", "U_on"]].copy()
    for k in ("A", "B"):
        s[f"U_{k}"] = summ[k].U_model
        s[f"defend_rate_{k}"] = summ[k].defend_rate
        s[f"switches_{k}"] = summ[k].switches
    s["setup"] = s.index
    s.index.name = None
    setups = sorted(s.index)
    n = int(traj["A"].step.max()) + 1
    tr = V.trunks(args.res, setups, n)
    data = {}
    for sid in setups:
        live = {k: traj[k][traj[k].setup == sid].sort_values("step") for k in ("A", "B")}
        off, on = tr[(tr.setup == sid) & (tr.trunk == 0)], tr[(tr.setup == sid) & (tr.trunk == 1)]
        data[sid] = (live, off, on)
        r = man.loc[sid]
        name = str(r.config).replace(" ", "_").replace("/", "-")
        plot_setup(r, live, off, on, s.loc[sid].to_dict(), out / f"s{sid:03d}_{name}.png")
    overview(s, out / "overview_utility.png")
    # one grid per family: clean accuracy (top) and attack panel (bottom) for every test setup of that family
    for fam, g in s.groupby("family"):
        ids = list(g.sort_values(["config"]).index)
        cols = min(3, len(ids))
        rows = int(np.ceil(len(ids) / cols))
        fig = plt.figure(figsize=(5.2 * cols, 4.6 * rows))
        fig.patch.set_facecolor(BG)
        sub = fig.add_gridspec(rows, cols, hspace=0.45, wspace=0.25)
        for i, sid in enumerate(ids):
            inner = sub[i // cols, i % cols].subgridspec(4, 1, height_ratios=[3, 2.2, 0.9, 1.8], hspace=0.08)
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
        fig.suptitle(f"{fam}: rows = clean acc · attack success (or acc minus off) · Krum on (A, B) · predicted gain",
                     color=INK, fontsize=11, x=0.02, ha="left")
        fig.savefig(out / f"grid_{fam}.png", dpi=90, bbox_inches="tight", facecolor=BG)
        plt.close(fig)
    s.to_csv(out / "live_AB_by_setup.csv", index=False)
    print(f"wrote {len(setups)} setup plots + overview + {s.family.nunique()} family grids to {out}")


if __name__ == "__main__":
    main()
