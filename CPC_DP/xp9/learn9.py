"""xp9 learning: WHEN to switch Multi-Krum on, learned from the trunks + branches data. Models A and B (as xp8).

    ../.venv/Scripts/python xp9/learn9.py                # A and B, 3 seeds each -> results/xp9/learn/{A,B}/
    ../.venv/Scripts/python xp9/learn9.py --smoke        # few setups, few epochs (pipeline check)

Data: results/xp9/branches/ (blocks.parquet, manifest.csv, gains.csv from branch9.py).

Inputs at block t (what a defender sees before choosing W_t; outcomes never enter):
    the 25 gradient signals of block t's first step + validation accuracy before block t (signed log, normalised
    on the train trunks, clipped to +-10), W_{t-1}, t / T.
Block score: y_u = clean accuracy - attack success (0 without attack).
Gain of defending at a branch point t, from a trunk in state s (s = 0 off, 1 on):
    G_t = U(defense on over [t, t+K), then s) - U(defense off over [t, t+K), then s),
    U = mean of y_u over blocks t..t+H-1 (H = 100). From branch9: G_t = +G (trunk off) or -G (trunk on).

Model A (direct gain): a GRU reads the input rows; its head at row t predicts G_t. Trained on the measured G_t of
    the train branch points (MSE), early stopping on the val branch points.
Model B (outcome model, Causal CPC): CPC + InfoMax pretraining of the encoder on the train trunks; then a decoder
    predicts [clean acc, attack success] at every future block under an on/off plan; trained on every train
    trajectory (trunks + branches; factual MSE), early stopping on val. G_hat_t = U_hat(plan on) - U_hat(plan off).
Decision rule (both): defend at block t iff G_hat_t > 0 (live9.py holds every switch for K blocks).

A branch trajectory = its trunk's rows before t + its own rows t..t+H-1; it has no rows after t+H (n_valid).
Splits by setup (manifest 'split': 72 train / 36 val / 36 test setups). Per model and seed: weights,
normalisation, config, training history, val / test predictions. The seed with the lowest val regret is the
model used for the offline test tables and the live test (live9.py).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "xp9" else HERE  # local: CPC_DP/xp9/; Kaggle: files flat in $WORK
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from cpc import train as CT  # noqa: E402  (stage 1: CPC + InfoMax pretraining)
from cpc.model import CausalCPC  # noqa: E402

T = 420          # blocks per run (xp9.N_BLOCKS)
K, H = 30, 100   # branch9: flipped blocks, horizon
INPUTS = [  # xp9.INPUTS (the 25 xp8 signals + x_val_acc_pre), listed here so this file needs no CIFAR code
    "x_norm_mean", "x_norm_std", "x_pdist_mean", "x_maxdist_median", "x_cos_avg_median", "x_frac_clipped",
    "x_train_loss", "x2_loss_max_ratio", "x2_loss_top3_ratio", "x2_loss_tail_frac", "x2_label_hiloss_max",
    "x2_label_loss_gap", "x2_krum_top_ratio", "x2_mb_loss_max_ratio", "x2_norm_max_ratio", "x2_sv_ratio",
    "x2_sv_top_share", "x2_outlier_consistency", "x2_outlier_proj_max", "x2_z_loss_max_ratio",
    "x2_z_krum_top_ratio", "x2_z_sv_ratio", "x2_z_mb_loss_max_ratio", "x2_z_norm_std", "x2_z_train_loss",
    "x_val_acc_pre"]
N_IN = len(INPUTS) + 2  # + W_{t-1}, t / T
CLIP = 10.0
SCALE = 10.0  # model A predicts SCALE * G (gains are ~0.01-0.9)
SEEDS = (0, 1, 2)
RES = ROOT / "results" / "xp9"
PHASES = {0: "no attack", 1: "before onset", 2: "window covers onset", 3: "onset+1..+5", 4: "during attack",
          5: "after attack"}


def signed_log(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def phase(attack: str, onset: int, end: int, t: int) -> str:
    """Moment of a branch point relative to the attack (same phases as analyze_branches9.py)."""
    if attack == "none":
        p = 0
    elif t + K <= onset:
        p = 1
    elif t <= onset:
        p = 2
    elif t <= onset + 5:
        p = 3
    else:
        p = 4 if t <= end else 5
    return f"{p} {PHASES[p]}"


# ============================================================================= data
@dataclass
class Bank:
    """Every trajectory as full arrays. A branch = its trunk's rows before t + its own rows t..t+H-1."""
    x: np.ndarray        # (N, n, F) inputs, signed log (not normalised)
    W: np.ndarray        # (N, n) defense per block
    y: np.ndarray        # (N, n, 2) [clean acc, attack success]
    n_valid: np.ndarray  # (N,) rows 0..n_valid-1 are real (branches stop at t + H)
    meta: pd.DataFrame   # one row per trajectory (index = position in the arrays)
    labels: pd.DataFrame  # one row per branch point: traj (its trunk), branch, t, trunk, gain, setup info

    @property
    def n(self) -> int:
        return self.x.shape[1]


SETUP_COLS = ["seed", "split", "config", "attack", "duration", "poison_frac", "n_attackers", "onset", "end"]


def read_data(res: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = res / "branches"
    cols = ["setup", "trunk", "branch", "block", "W", *INPUTS, "y_clean_acc", "y_u"]
    df = pd.read_parquet(d / "blocks.parquet", columns=cols)
    return df, pd.read_csv(d / "manifest.csv"), pd.read_csv(d / "gains.csv")


def build_bank(df: pd.DataFrame, man: pd.DataFrame, gains: pd.DataFrame, n: int = T, h: int = H) -> Bank:
    man = man.set_index("setup")
    gi = gains.set_index(["setup", "trunk", "branch"]).G
    df = df.sort_values(["setup", "trunk", "branch", "block"], kind="stable")
    xs, ws, ys, nv, meta, labels = [], [], [], [], [], []

    def arrays(rows: pd.DataFrame):
        x = signed_log(rows[INPUTS].to_numpy(np.float64)).astype(np.float32)
        acc = rows.y_clean_acc.to_numpy(np.float32)
        return x, rows.W.to_numpy(np.float32), np.stack([acc, acc - rows.y_u.to_numpy(np.float32)], -1)

    for (setup, trunk), g in df.groupby(["setup", "trunk"], sort=True):
        r = man.loc[setup]
        s = 1 if trunk == "on" else 0
        tr = g[g.branch == -1]
        if list(tr.block) != list(range(n)):
            raise ValueError(f"setup {setup} trunk {trunk}: blocks are not 0..{n - 1}")
        tx, tw, ty = arrays(tr)
        if not (tw == s).all():
            raise ValueError(f"setup {setup} trunk {trunk}: W is not constant")
        ti = len(meta)
        xs.append(tx); ws.append(tw); ys.append(ty); nv.append(n)
        meta.append({"setup": setup, "trunk": s, "t_branch": -1})
        u_tr = ty[:, 0] - ty[:, 1]
        for t, b in g[g.branch >= 0].groupby("branch"):
            t = int(t)
            m = min(h, n - t)
            if list(b.block) != list(range(t, t + m)):
                raise ValueError(f"setup {setup} trunk {trunk} branch {t}: blocks are not {t}..{t + m - 1}")
            bx, bw, by = arrays(b)
            x, w, y = tx.copy(), tw.copy(), ty.copy()  # rows after t + m are not real (masked by n_valid)
            x[t:t + m], w[t:t + m], y[t:t + m] = bx, bw, by
            bi = len(meta)
            xs.append(x); ws.append(w); ys.append(y); nv.append(t + m)
            meta.append({"setup": setup, "trunk": s, "t_branch": t})
            u_b = y[:, 0] - y[:, 1]
            sign = 1.0 if s == 0 else -1.0  # + = defended path minus undefended path
            gain = float(sign * (u_b[t:t + m].mean() - u_tr[t:t + m].mean()))
            if not np.isclose(gain, sign * gi.loc[(setup, trunk, t)], atol=1e-5):
                raise ValueError(f"setup {setup} trunk {trunk} branch {t}: gain differs from gains.csv")
            labels.append({"traj": ti, "branch": bi, "setup": setup, "trunk": s, "t": t, "gain": gain,
                           "moment": phase(r.attack, int(r.onset), int(r.end), t)})
    meta = pd.DataFrame(meta).join(man[SETUP_COLS], on="setup")
    labels = pd.DataFrame(labels).join(man[SETUP_COLS], on="setup")
    return Bank(np.stack(xs), np.stack(ws), np.stack(ys), np.array(nv), meta, labels)


def smoke_subset(df: pd.DataFrame, man: pd.DataFrame, per: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A few setups per (attack, split): the smallest real dataset that exercises every code path."""
    keep = man.groupby(["attack", "split"]).head(per).setup
    return df[df.setup.isin(keep)], man[man.setup.isin(keep)]


@dataclass
class Norm:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "Norm":
        f = x.reshape(-1, x.shape[-1]).astype(np.float64)
        m, s = np.nanmean(f, 0), np.nanstd(f, 0)
        s[~(s > 1e-6)] = 1.0
        return cls(m.astype(np.float32), s.astype(np.float32))

    def _z(self, x: np.ndarray) -> np.ndarray:
        return np.clip(np.nan_to_num((x - self.mean) / self.std, nan=0.0, posinf=CLIP, neginf=-CLIP), -CLIP, CLIP)

    def enc(self, x: np.ndarray, W: np.ndarray) -> np.ndarray:
        """x (..., n, F) signed-log inputs, W (..., n) -> encoder rows (..., n, F + 2): [z, W_{t-1}, t / T]."""
        n = x.shape[-2]
        wp = np.concatenate([np.zeros_like(W[..., :1]), W[..., :-1]], -1)
        t = np.broadcast_to(np.arange(n, dtype=np.float32) / T, W.shape)
        return np.concatenate([self._z(x), wp[..., None], t[..., None]], -1).astype(np.float32)

    def row(self, x_t: np.ndarray, w_prev: float, t: int) -> np.ndarray:
        """One encoder row from one block's signed-log inputs (live use). Same values as enc()[..., t, :]."""
        return np.concatenate([self._z(x_t), [w_prev, t / T]]).astype(np.float32)

    def save(self, f: Path) -> None:
        np.savez(f, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, f: Path) -> "Norm":
        d = np.load(f)
        return cls(d["mean"], d["std"])


# ============================================================================= models
class GainGRU(nn.Module):
    """Model A: input rows -> GRU -> SCALE * G_t at every row (row t has seen the signals of blocks 0..t)."""

    def __init__(self, in_dim: int = N_IN, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(in_dim, hidden), nn.SELU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.SELU(), nn.Linear(hidden, 1))

    def forward(self, enc: torch.Tensor, h: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        c, h = self.gru(self.local(enc), h)
        return self.head(c)[..., 0], h


def plan_gain(model: CausalCPC, h0: torch.Tensor, w_prev0: torch.Tensor, t: torch.Tensor, s: torch.Tensor,
              n: int) -> torch.Tensor:
    """Model B: G_hat = U_hat(on over [t, t+K) then s) - U_hat(off over [t, t+K) then s), U over t..t+H-1.

    h0 (L, H) encoder state at row t; w_prev0 (L,) = W_{t-1}; t, s (L,) long. Returns (L,)."""
    j = torch.arange(H, device=h0.device)
    steps = t[:, None] + j[None]
    valid = (steps < n).float()
    tt = steps.clamp(max=n - 1).float() / T
    first = j[None] < K
    out = []
    for on in (1.0, 0.0):
        plan = torch.where(first, torch.full_like(tt, on), s[:, None].float().expand_as(tt))
        w_prev = torch.cat([w_prev0[:, None].float(), plan[:, :-1]], 1)
        y, _ = model.decode(h0, w_prev, plan, tt)
        u = y[..., 0] - y[..., 1]
        out.append((u * valid).sum(1) / valid.sum(1))
    return out[0] - out[1]


def decode_cuts(model: CausalCPC, c: torch.Tensor, W: torch.Tensor, cuts: torch.Tensor, n_valid: torch.Tensor):
    """Factual predictions from row `cut` (per trajectory) for H blocks under the trajectory's own W.

    c (B, n, H), W (B, n), cuts (B, C) long, n_valid (B,). Returns y (B, C, H, 2), valid (B, C, H), idx (B, C, H)."""
    B, n = W.shape
    raw = cuts[..., None] + torch.arange(H, device=W.device)
    valid, idx = raw < n_valid[:, None, None], raw.clamp(max=n - 1)
    wp = torch.cat([torch.zeros_like(W[:, :1]), W[:, :-1]], 1)
    bi = torch.arange(B, device=W.device)[:, None, None]
    h0 = c[torch.arange(B, device=W.device)[:, None], cuts]
    C = cuts.shape[1]
    y, _ = model.decode(h0.reshape(B * C, -1), wp[bi, idx].reshape(B * C, H), W[bi, idx].reshape(B * C, H),
                        (idx.float() / T).reshape(B * C, H))
    return y.reshape(B, C, H, -1), valid, idx


# ============================================================================= training
@dataclass
class HP:
    hidden: int = 64
    lr: float = 1e-3
    wd: float = 1e-2
    batch: int = 32
    dropout: float = 0.1
    a_epochs: int = 400
    a_patience: int = 40
    pre_epochs: int = 300     # B stage 1 (CPC + InfoMax)
    pre_patience: int = 30
    b_lr: float = 5e-4
    b_epochs: int = 150       # B stage 2 (decoder)
    b_patience: int = 20
    b_cuts: int = 8           # random cuts per trajectory per batch (+ the setup's branch points)


def _label_tensors(bank: Bank, norm: Norm, split: str):
    L = bank.labels[bank.labels.split == split]
    trajs = sorted(L.traj.unique())
    pos = {t: i for i, t in enumerate(trajs)}
    enc = torch.tensor(norm.enc(bank.x[trajs], bank.W[trajs]))
    G = torch.full((len(trajs), bank.n), float("nan"))
    for r in L.itertuples():
        G[pos[r.traj], r.t] = r.gain * SCALE
    return enc, G


def _masked_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    m = ~torch.isnan(target)
    return ((pred - target.nan_to_num()) ** 2)[m].mean()


def train_A(bank: Bank, norm: Norm, seed: int, hp: HP, device, log=print) -> tuple[GainGRU, dict]:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    tr_enc, tr_G = _label_tensors(bank, norm, "train")
    va_enc, va_G = _label_tensors(bank, norm, "val")
    va_enc, va_G = va_enc.to(device), va_G.to(device)
    model = GainGRU(N_IN, hp.hidden, hp.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp.lr, weight_decay=hp.wd)
    best, best_state, patience, hist = math.inf, None, 0, []
    for epoch in range(hp.a_epochs):
        model.train()
        losses = []
        for rows in torch.randperm(len(tr_enc), generator=gen).split(hp.batch):
            loss = _masked_mse(model(tr_enc[rows].to(device))[0], tr_G[rows].to(device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            v = float(_masked_mse(model(va_enc)[0], va_G))
        hist.append({"epoch": epoch, "train_mse": float(np.mean(losses)), "val_mse": v})
        if v < best - 1e-6:
            best, patience = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            patience += 1
        if epoch % 20 == 0 or patience >= hp.a_patience:
            log(f"  A seed {seed} epoch {epoch}: train {hist[-1]['train_mse']:.4f} val {v:.4f} (best {best:.4f})")
        if patience >= hp.a_patience:
            break
    model.load_state_dict(best_state)
    return model.eval(), {"epochs": hist, "best_val_mse": best}


class _Seqs:
    """Duck-typed view for cpc.train.pretrain: .enc (N, n, F) and .seed (N,)."""

    def __init__(self, enc: torch.Tensor, seed: torch.Tensor):
        self.enc, self.seed = enc, seed

    def __len__(self) -> int:
        return len(self.enc)


def _traj_tensors(bank: Bank, norm: Norm, idx: np.ndarray):
    enc = torch.tensor(norm.enc(bank.x[idx], bank.W[idx]))
    return enc, torch.tensor(bank.W[idx]), torch.tensor(bank.y[idx]), torch.tensor(bank.n_valid[idx])


def _branch_points(bank: Bank, idx: np.ndarray, width: int = 8) -> torch.Tensor:
    """(len(idx), width): the branch points of each trajectory's setup and trunk (padded by repetition), kept
    inside the trajectory's real rows."""
    bps = bank.labels.groupby(["setup", "trunk"]).t.apply(lambda v: sorted(set(v))).to_dict()
    out = []
    for s, tk, nv in zip(bank.meta.setup.to_numpy()[idx], bank.meta.trunk.to_numpy()[idx], bank.n_valid[idx]):
        p = [min(t, int(nv) - 1) for t in (bps.get((s, tk), [0]) or [0])]
        out.append((p * width)[:width])
    return torch.tensor(out, dtype=torch.long)


def _factual_mse(model: CausalCPC, enc, W, Y, nv, cuts, device) -> tuple[torch.Tensor, torch.Tensor]:
    c = model.encode(enc.to(device))[1]
    W, Y, nv = W.to(device), Y.to(device), nv.to(device)
    y, valid, idx = decode_cuts(model, c, W, cuts.to(device), nv)
    B = len(W)
    Yt = Y[torch.arange(B, device=device)[:, None, None], idx]
    m = valid[..., None].float()
    return (((y - Yt) ** 2) * m).sum(), m.sum() * y.shape[-1]


def train_B(bank: Bank, norm: Norm, seed: int, hp: HP, device, log=print) -> tuple[CausalCPC, dict]:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    meta = bank.meta
    model = CausalCPC(N_IN, hp.hidden, tau=20, feedback=False, n_out=2).to(device)
    # stage 1: CPC + InfoMax on the trunks (same-seed trajectories are never negatives of each other)
    seqs = {}
    for split in ("train", "val"):
        idx = meta.index[(meta.split == split) & (meta.t_branch == -1)].to_numpy()
        seqs[split] = _Seqs(_traj_tensors(bank, norm, idx)[0], torch.tensor(meta.seed.to_numpy()[idx]))
    cfg = CT.Config(hidden=hp.hidden, pretrain=True, infomax=True, pre_epochs=hp.pre_epochs,
                    pre_patience=hp.pre_patience, lr=hp.b_lr, batch=hp.batch, seed=seed)
    h1 = CT.pretrain(model, seqs["train"], seqs["val"], cfg, device, log=lambda m: log(f"  B seed {seed}{m}"))
    # stage 2: decoder on every trajectory (trunks + branches), factual MSE on [clean acc, attack success]
    tr = meta.index[meta.split == "train"].to_numpy()
    va = meta.index[meta.split == "val"].to_numpy()
    tr_enc, tr_W, tr_Y, tr_nv = _traj_tensors(bank, norm, tr)
    va_enc, va_W, va_Y, va_nv = _traj_tensors(bank, norm, va)
    tr_bp, va_bp = _branch_points(bank, tr), _branch_points(bank, va)
    n = bank.n
    fixed = torch.arange(0, n - 1, max(1, n // 10))
    va_cuts = torch.cat([va_bp, torch.minimum(fixed[None], va_nv[:, None] - 1)], 1)
    opt = torch.optim.AdamW([{"params": model.encoder_params(), "lr": hp.b_lr * 0.5},
                             {"params": model.decoder_params(), "lr": hp.b_lr}], weight_decay=hp.wd)
    best, best_state, patience, hist = math.inf, None, 0, []
    for epoch in range(hp.b_epochs):
        model.train()
        losses = []
        for rows in torch.randperm(len(tr), generator=gen).split(hp.batch):
            rnd = (torch.rand(len(rows), hp.b_cuts, generator=gen) * tr_nv[rows, None]).long()  # inside real rows
            cuts = torch.cat([tr_bp[rows], rnd], 1)
            num, den = _factual_mse(model, tr_enc[rows], tr_W[rows], tr_Y[rows], tr_nv[rows], cuts, device)
            loss = num / den
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        model.eval()
        num = den = 0.0
        with torch.no_grad():
            for rows in torch.arange(len(va)).split(hp.batch):
                a, b = _factual_mse(model, va_enc[rows], va_W[rows], va_Y[rows], va_nv[rows], va_cuts[rows], device)
                num, den = num + float(a), den + float(b)
        v = num / den
        hist.append({"epoch": epoch, "train_mse": float(np.mean(losses)), "val_mse": v})
        if v < best - 1e-7:
            best, patience = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            patience += 1
        if epoch % 5 == 0 or patience >= hp.b_patience:
            log(f"  B seed {seed} stage 2 epoch {epoch}: train {hist[-1]['train_mse']:.5f} val {v:.5f} "
                f"(best {best:.5f})")
        if patience >= hp.b_patience:
            break
    model.load_state_dict(best_state)
    return model.eval(), {"stage1": h1, "stage2": hist, "best_val_mse": best}


# ============================================================================= prediction
@torch.no_grad()
def predict(kind: str, model: nn.Module, bank: Bank, norm: Norm, labels: pd.DataFrame, device,
            chunk: int = 32) -> np.ndarray:
    """G_hat at each labelled branch point (from its trunk's history, the trunk's state as s)."""
    pred = np.full(len(labels), np.nan)
    L = labels.reset_index(drop=True)
    for trajs in np.array_split(np.array(sorted(L.traj.unique())), max(1, math.ceil(L.traj.nunique() / chunk))):
        enc = torch.tensor(norm.enc(bank.x[trajs], bank.W[trajs])).to(device)
        pos = {t: i for i, t in enumerate(trajs)}
        sel = L.index[L.traj.isin(trajs)].to_numpy()
        rows = torch.tensor([pos[t] for t in L.traj.to_numpy()[sel]], device=device)
        ts = torch.tensor(L.t.to_numpy()[sel], device=device)
        if kind == "A":
            pred[sel] = (model(enc)[0][rows, ts] / SCALE).cpu().numpy()
        else:
            c = model.encode(enc)[1]
            Wt = torch.tensor(bank.W[trajs], device=device)
            w_prev0 = torch.where(ts > 0, Wt[rows, (ts - 1).clamp(min=0)], torch.zeros_like(ts, dtype=Wt.dtype))
            s = torch.tensor(L.trunk.to_numpy()[sel], device=device)
            pred[sel] = plan_gain(model, c[rows, ts], w_prev0, ts, s, bank.n).cpu().numpy()
    return pred


class Controller:
    """Live use: feed one block at a time (raw signals in INPUTS order), get G_hat_t, then report the chosen W_t."""

    def __init__(self, folder: Path, device, n_blocks: int = T):
        self.kind, self.model, self.norm, self.meta = load_model(folder, device)
        self.device, self.n = device, n_blocks
        self.h, self.w_prev, self.t = None, 0.0, 0

    @torch.no_grad()
    def gain(self, x_raw: np.ndarray) -> float:
        row = torch.tensor(self.norm.row(signed_log(np.asarray(x_raw, np.float64)).astype(np.float32),
                                         self.w_prev, self.t), device=self.device)[None, None]
        if self.kind == "A":
            out, self.h = self.model(row, self.h)
            return float(out[0, 0]) / SCALE
        z = self.model.local(row)
        c, self.h = self.model.ar(z, self.h)
        d = self.device
        return float(plan_gain(self.model, c[:, 0], torch.tensor([self.w_prev], device=d),
                               torch.tensor([self.t], device=d), torch.tensor([int(self.w_prev)], device=d),
                               self.n)[0])

    def update(self, w: int) -> None:
        self.w_prev, self.t = float(w), self.t + 1


# ============================================================================= evaluation
def decisions(L: pd.DataFrame) -> pd.DataFrame:
    d = L.copy()
    d["defend"] = d.pred > 0
    d["right"] = d.defend == (d.gain > 0)
    d["value"] = np.where(d.defend, d.gain, 0.0)  # gain obtained relative to not defending
    d["oracle"] = d.gain.clip(lower=0.0)
    d["regret"] = d.oracle - d.value
    return d


def summarise(d: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    def one(x):
        c = np.corrcoef(x.pred, x.gain)[0, 1] if len(x) > 2 and x.pred.std() > 0 and x.gain.std() > 0 else np.nan
        return pd.Series({"n": len(x), "right_decisions": x.right.mean(), "model": x.value.mean(),
                          "always_on": x.gain.mean(), "always_off": 0.0, "oracle": x.oracle.mean(),
                          "regret": x.regret.mean(), "defend_rate": x.defend.mean(),
                          "true_defend_rate": (x.gain > 0).mean(), "corr": c, "mae": (x.pred - x.gain).abs().mean()})
    if not by:
        return one(d).to_frame().T
    return d.groupby(by).apply(one, include_groups=False)


# ============================================================================= save / load
def save_model(folder: Path, kind: str, model: nn.Module, norm: Norm, seed: int, hp: HP, hist: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "model.pt")
    norm.save(folder / "norm.npz")
    (folder / "config.json").write_text(json.dumps({
        "kind": kind, "seed": seed, "hp": asdict(hp), "inputs": INPUTS, "in_dim": N_IN, "T": T, "K": K, "H": H,
        "scale": SCALE, "rule": "defend at block t iff G_hat_t > 0"}, indent=1))
    (folder / "history.json").write_text(json.dumps(hist, indent=1))


def load_model(folder: Path, device):
    meta = json.loads((folder / "config.json").read_text())
    hp = HP(**meta["hp"])
    if meta["kind"] == "A":
        model = GainGRU(meta["in_dim"], hp.hidden, hp.dropout)
    else:
        model = CausalCPC(meta["in_dim"], hp.hidden, tau=20, feedback=False, n_out=2)
    model.load_state_dict(torch.load(folder / "model.pt", map_location=device))
    return meta["kind"], model.to(device).eval(), Norm.load(folder / "norm.npz"), meta


# ============================================================================= driver
def run(kind: str, bank: Bank, norm: Norm, out: Path, seeds, hp: HP, device, log=print) -> dict:
    rows = []
    for seed in seeds:
        t0 = time.time()
        log(f"== {kind} seed {seed}")
        model, hist = (train_A if kind == "A" else train_B)(bank, norm, seed, hp, device, log)
        folder = out / kind / f"seed{seed}"
        save_model(folder, kind, model, norm, seed, hp, hist)
        res = {"seed": seed, "best_val_mse": hist["best_val_mse"], "train_minutes": round((time.time() - t0) / 60, 1)}
        for split in ("val", "test"):
            L = bank.labels[bank.labels.split == split].copy()
            L["pred"] = predict(kind, model, bank, norm, L, device)
            d = decisions(L)
            d.to_csv(folder / f"pred_{split}.csv", index=False)
            s = summarise(d).iloc[0]
            res.update({f"{split}_{k}": float(s[k]) for k in ("regret", "right_decisions", "model", "corr")})
        rows.append(res)
        log(f"   {kind} seed {seed}: val regret {res['val_regret']:.4f} right {res['val_right_decisions']:.3f} | "
            f"test regret {res['test_regret']:.4f} right {res['test_right_decisions']:.3f} "
            f"({res['train_minutes']} min)")
    seeds_df = pd.DataFrame(rows)
    seeds_df.to_csv(out / kind / "seeds.csv", index=False)
    best = int(seeds_df.sort_values(["val_regret", "best_val_mse"]).iloc[0].seed)
    (out / kind / "best.json").write_text(json.dumps({"best_seed": best, "chosen_by": "lowest val regret",
                                                      "folder": f"seed{best}"}, indent=1))
    d = pd.read_csv(out / kind / f"seed{best}" / "pred_test.csv")
    test = out / kind / "test"
    test.mkdir(exist_ok=True)
    d.to_csv(test / "branch_points.csv", index=False)
    summarise(d).to_csv(test / "overall.csv", index=False)
    for by in (["attack"], ["moment"], ["trunk", "moment"], ["config"], ["attack", "n_attackers"]):
        summarise(d, by).round(4).to_csv(test / f"by_{'_'.join(by)}.csv")
    log(f"== {kind}: best seed {best}\n{summarise(d, ['trunk', 'moment']).round(3).to_string()}")
    return {"kind": kind, "best_seed": best, **summarise(d).iloc[0].to_dict()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", type=Path, default=RES, help="folder with branches/")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--models", nargs="+", default=["A", "B"], choices=["A", "B"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--smoke", action="store_true", help="1 setup per (attack, split), few epochs")
    args = ap.parse_args()
    out = args.out or args.res / ("learn_smoke" if args.smoke else "learn")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    df, man, gains = read_data(args.res)
    hp = HP()
    seeds = args.seeds
    if args.smoke:
        df, man = smoke_subset(df, man)
        hp = HP(a_epochs=3, a_patience=2, pre_epochs=2, pre_patience=1, b_epochs=2, b_patience=1)
        seeds = seeds[:2]
    bank = build_bank(df, man, gains)
    del df
    m = bank.meta
    norm = Norm.fit(bank.x[m.index[(m.split == "train") & (m.t_branch == -1)].to_numpy()])
    print(f"bank: {len(m)} trajectories x {bank.n} blocks, {len(bank.labels)} branch points "
          f"{bank.labels.split.value_counts().to_dict()}, device {device} ({time.time() - t0:.0f} s)", flush=True)
    bank.labels.to_csv(out / "branch_points_all.csv", index=False)
    log = lambda s: print(s, flush=True)  # noqa: E731
    summary = [run(kind, bank, norm, out, seeds, hp, device, log) for kind in args.models]
    pd.DataFrame(summary).to_csv(out / "offline_test.csv", index=False)
    print(pd.DataFrame(summary).round(4).to_string(), f"\n== learn done in {(time.time() - t0) / 60:.1f} min",
          flush=True)


if __name__ == "__main__":
    main()
