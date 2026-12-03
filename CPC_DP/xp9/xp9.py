"""xp9: CIFAR-10 / ConvNet runs logged under a random, recorded defense rule (the observational design).

One run = one training from scratch. The defense of each block is drawn W_b ~ Bernoulli(p), independently of
everything else, and recorded. There are no trunks and no branches. Setup: notes/05_xp9_setup.md (copy in xp9/).

Testbed (same reading as xp8, ported to CIFAR-10 and vectorised):
  * n = 16 workers, micro-batches of 8 images (one SGD step = one batch of 128). Every worker draws its own
    micro-batch at every step from the shared training set, whatever the attack or the defense, so the data
    stream depends only on the seed.
  * Attackers are the last `n_attackers` workers. While the attack is active they poison the first
    round(poison_frac * 8) images of their micro-batch: backdoor (trigger stamped, label set to the target) or
    targeted flip (images of the source class, labelled as the target). Same semantics as
    GRU_mnist/poison_testbed/poisoning.py (backdoor, targeted_flip).
  * Defense on (W = 1): clip each worker gradient to norm C, average, add Gaussian noise of std sigma * C / n
    per coordinate (DP-SGD convention for an average). Defense off (W = 0): plain average. The noise is drawn
    at every step from its own stream, defended or not (common random numbers across schedules).
  * Update: SGD with momentum and weight decay. Weight decay is added after aggregation (it is not clipped or
    noised): v <- mu v + (g_agg + wd theta); theta <- theta - lr v.

Order inside block b (block = BLOCK_LEN SGD steps, the time unit of the causal model):
  1. x_val_acc_pre: validation accuracy of the model before the block;
  2. first step of the block: the 16 worker gradients are computed and the 25 xp8 signals are computed from them,
     before any aggregation (these signals and x_val_acc_pre are the row's X: pre-treatment for W_b);
  3. W_b is read from the schedule (or decided by `policy`, for a live controller);
  4. the first step is aggregated with W_b, then the BLOCK_LEN - 1 other steps run with the same W_b;
  5. outcomes of the block (y_*) are measured on fixed test subsets.
At the end of the run, the final outcomes are measured on the full test set.

Hidden from any defender: every y_* and u_* column, and the attack description.
"""

from __future__ import annotations

import copy
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before CUDA initialises

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402
from torch.func import functional_call, grad, vmap  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "xp9" else HERE  # local: CPC_DP/xp9/; Kaggle: files flat in $WORK
if (ROOT.parent / "GRU_mnist" / "poison_testbed").exists():  # local layout; on Kaggle poison_testbed sits in $WORK
    sys.path.insert(0, str(ROOT.parent / "GRU_mnist"))
sys.path.insert(0, str(ROOT))

from krum.primitives.aggregators.krum import Krum  # noqa: E402
from krum.primitives.aggregators.multikrum import MultiKrum  # noqa: E402
from poison_testbed.signals import X2_SIGNALS, X_COLUMNS, SignalTrackerV2, round_signals  # noqa: E402

# ----------------------------------------------------------------------------- constants
N_WORKERS = 16
F_ASSUMED = 3          # f assumed by the Krum-score signals, as in xp8 (whatever the true number of attackers)
MICRO_BATCH = 8
BLOCK_LEN = 25         # SGD steps per block
N_BLOCKS = 420         # 10,500 steps = 29.9 epochs of the 45,000 training images
C_CLIP = 1.0
LR, MOMENTUM, WEIGHT_DECAY = 0.05, 0.9, 5e-4
VAL_SIZE = 5_000
SPLIT_SEED = 0         # the train / val split and the evaluation subsets are identical in every run
EVAL_CLEAN, EVAL_ATK = 1_000, 500  # per-block test subsets: clean images, triggered (or source-class) images
PATCH = 4              # trigger: white 4x4 square
TRIGGERS = {"corner": None, "patch": (3, 5)}  # None = bottom-right corner, 1-pixel margin (as the MNIST testbed)
FINE_EVERY, FINE_BLOCKS = 5, 12  # fine log: attack success every 5 steps over the first 12 blocks of the attack

SIGNALS = list(X_COLUMNS) + [f"x2_{s}" for s in X2_SIGNALS]  # the 25 xp8 signals
INPUTS = SIGNALS + ["x_val_acc_pre"]
ATTACKS = ("none", "corner", "patch", "flip")
PLANS = ("", "on", "off", "on30")
DEFENSES = ("clipnoise", "krum", "multikrum", "multikrum13")  # what W = 1 means: main setting, robust-aggregation comparisons
GT_ON_BLOCKS = 30      # plan "on30": defend this many blocks from plan_start, then off

CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
DATA_ROOT = Path(os.environ.get("XP9_DATA_ROOT", ROOT / "data"))

# Offsets separating the seeded streams of one run.
INIT_STREAM, DATA_STREAM, PERM_STREAM, NOISE_STREAM, FLIP_STREAM = 0, 10_000, 20_000, 30_000, 40_000


# ----------------------------------------------------------------------------- configuration
@dataclass(frozen=True)
class Run9:
    run: str                      # unique id
    seed: int                     # model init, data stream, worker order, defense noise
    p: float                      # logging policy: W_b ~ Bernoulli(p), independently per block
    schedule_seed: int            # stream of the W draws
    sigma: float                  # defense noise multiplier (std sigma * C / n per coordinate)
    attack: str = "none"          # none | corner | patch | flip
    poison_frac: float = 0.0      # poisoned share of each attacker's micro-batch
    n_attackers: int = 0
    target: int = 0
    flip_source: int = 1
    onset: int = -1               # first attacked block (inclusive); -1 = no attack
    end: int = -1                 # last attacked block (inclusive)
    n_blocks: int = N_BLOCKS
    block_len: int = BLOCK_LEN
    fine: bool = False            # log attack success every FINE_EVERY steps over the first FINE_BLOCKS attacked blocks
    stage: str = ""
    condition: str = ""
    # Ground-truth plan (evaluation runs only, never training data): the logged schedule before block plan_start,
    # then "on" (defend to the end), "off" (never defend again) or "on30" (defend GT_ON_BLOCKS blocks, then off).
    plan: str = ""
    plan_start: int = -1
    defense: str = "clipnoise"    # what W = 1 means (DEFENSES)

    def __post_init__(self) -> None:
        if self.attack not in ATTACKS:
            raise ValueError(f"unknown attack {self.attack!r}")
        if not 0.0 <= self.p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {self.p}")
        if self.sigma < 0:
            raise ValueError(f"sigma must be >= 0, got {self.sigma}")
        if self.attack == "none":
            if self.n_attackers or self.onset != -1:
                raise ValueError("a no-attack run has no attackers and no window")
        else:
            if not 1 <= self.n_attackers < N_WORKERS:
                raise ValueError(f"n_attackers must be in [1, {N_WORKERS}), got {self.n_attackers}")
            if not 0 <= self.onset <= self.end < self.n_blocks:
                raise ValueError(f"bad window ({self.onset}, {self.end}) for {self.n_blocks} blocks")
            if not 0 < self.poison_frac <= 1:
                raise ValueError(f"poison_frac must be in (0, 1], got {self.poison_frac}")
            if self.attack == "flip" and self.flip_source == self.target:
                raise ValueError("flip_source must differ from target")
        if self.defense not in DEFENSES:
            raise ValueError(f"unknown defense {self.defense!r}")
        if self.plan not in PLANS:
            raise ValueError(f"unknown plan {self.plan!r}")
        if self.plan and not 0 < self.plan_start < self.n_blocks:
            raise ValueError(f"plan_start must be in (0, {self.n_blocks}), got {self.plan_start}")
        if not self.plan and self.plan_start != -1:
            raise ValueError("plan_start without a plan")

    def active(self, block: int) -> bool:
        return self.attack != "none" and self.onset <= block <= self.end

    @property
    def k_poisoned(self) -> int:
        return int(round(self.poison_frac * MICRO_BATCH))

    def schedule(self) -> list[int]:
        """The logged defense schedule: W_b ~ Bernoulli(p), independent across blocks, from its own stream.
        With a plan: that same logged schedule before plan_start, then the plan."""
        g = torch.Generator().manual_seed(self.schedule_seed)
        w = (torch.rand(self.n_blocks, generator=g) < self.p).int().tolist()
        if self.plan:
            s = self.plan_start
            k = self.n_blocks - s if self.plan == "on" else GT_ON_BLOCKS if self.plan == "on30" else 0
            w[s:] = [1 if b < s + k else 0 for b in range(s, self.n_blocks)]
        return w


# ----------------------------------------------------------------------------- data
@dataclass(frozen=True)
class Cifar:
    """Normalised tensors on the run device. x: (N, 3, 32, 32) float32, y: (N,) long."""
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor


def white(device) -> torch.Tensor:
    """Normalised value of a white pixel, per channel: (1, 3, 1, 1)."""
    return ((1.0 - CIFAR_MEAN) / CIFAR_STD).to(device)


def stamp(x: torch.Tensor, trigger: str) -> torch.Tensor:
    """Copy of x (B, 3, 32, 32) with the trigger: a white PATCH x PATCH square in all three channels."""
    x = x.clone()
    w = white(x.device)
    pos = TRIGGERS[trigger]
    if pos is None:
        x[..., -PATCH - 1: -1, -PATCH - 1: -1] = w
    else:
        r, c = pos
        x[..., r: r + PATCH, c: c + PATCH] = w
    return x


def prepare_cifar() -> None:
    """Download CIFAR-10 once, in the calling process. Call it before starting parallel runs: runs that download
    it at the same time corrupt each other's copy ("pickle data was truncated", pilot stage D on Kaggle)."""
    from torchvision import datasets
    for train in (True, False):
        datasets.CIFAR10(str(DATA_ROOT), train=train, download=True)


@lru_cache(maxsize=2)
def load_cifar(device: str) -> Cifar:
    from torchvision import datasets
    def tensors(train: bool):
        ds = datasets.CIFAR10(str(DATA_ROOT), train=train, download=True)
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float().div(255.0)
        return (x - CIFAR_MEAN) / CIFAR_STD, torch.tensor(ds.targets, dtype=torch.long)
    x, y = tensors(True)
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(SPLIT_SEED))
    vi, ti = perm[:VAL_SIZE], perm[VAL_SIZE:]
    xt, yt = tensors(False)
    d = torch.device(device)
    return Cifar(x[ti].to(d), y[ti].to(d), x[vi].to(d), y[vi].to(d), xt.to(d), yt.to(d))


def synthetic_cifar(device: str = "cpu", n_train: int = 2_000, n_val: int = 400, n_test: int = 1_200,
                    seed: int = 0) -> Cifar:
    """Random data with the CIFAR shapes (tests and smoke runs only: no download)."""
    g = torch.Generator().manual_seed(seed)
    def part(n):
        return torch.randn(n, 3, 32, 32, generator=g), torch.randint(0, 10, (n,), generator=g)
    d = torch.device(device)
    (a, b), (c, e), (f, h) = part(n_train), part(n_val), part(n_test)
    return Cifar(a.to(d), b.to(d), c.to(d), e.to(d), f.to(d), h.to(d))


@dataclass(frozen=True)
class EvalSets:
    clean: tuple[torch.Tensor, torch.Tensor]      # per-block clean subset
    atk: torch.Tensor | None                      # per-block attack subset (images only)
    atk_full: torch.Tensor | None                 # final: every triggered non-target / source-class test image
    flip_pool: torch.Tensor | None                # training images of the flip source class (what the attacker feeds)


def eval_sets(data: Cifar, cfg: Run9) -> EvalSets:
    g = torch.Generator().manual_seed(SPLIT_SEED + 1)
    n_test = len(data.y_test)
    ci = torch.randperm(n_test, generator=g)[: min(EVAL_CLEAN, n_test)].to(data.y_test.device)
    clean = (data.x_test[ci], data.y_test[ci])
    if cfg.attack == "none":
        return EvalSets(clean, None, None, None)
    if cfg.attack == "flip":
        full = data.x_test[data.y_test == cfg.flip_source]
        pool = data.x_train[data.y_train == cfg.flip_source]
    else:
        full = stamp(data.x_test[data.y_test != cfg.target], cfg.attack)
        pool = None
    sub = torch.randperm(len(full), generator=g)[: min(EVAL_ATK, len(full))].to(full.device)
    return EvalSets(clean, full[sub], full, pool)


# ----------------------------------------------------------------------------- model
class ConvNet(nn.Module):
    """3 x [conv 3x3, ReLU, max-pool 2x2] with 64 / 128 / 256 channels, then a linear layer. No normalisation
    layer: BatchNorm statistics are unreliable on micro-batches of 8. 411,786 parameters."""

    def __init__(self, widths: tuple[int, ...] = (64, 128, 256), n_classes: int = 10):
        super().__init__()
        layers, c = [], 3
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
            c = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(c * 4 * 4, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).flatten(1))


class FlatModel:
    """The ConvNet with all its parameters in one flat vector `theta` (the views in `params` share its memory),
    and the 16 worker gradients computed in one vectorised pass."""

    def __init__(self, seed: int, device: torch.device):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.module = ConvNet()  # initialised on CPU: same weights on every device
        self.names = [n for n, _ in self.module.named_parameters()]
        self.shapes = [p.shape for _, p in self.module.named_parameters()]
        self.theta = torch.cat([p.detach().flatten() for p in self.module.parameters()]).to(device)
        self.module.to(device)
        self.params: dict[str, torch.Tensor] = {}
        i = 0
        for n, s in zip(self.names, self.shapes):
            k = math.prod(s)
            self.params[n] = self.theta[i: i + k].view(s)
            i += k
        self.d = i

        def worker_loss(params, x, y):
            logits = functional_call(self.module, params, (x,))
            per = F.cross_entropy(logits, y, reduction="none")
            return per.mean(), per

        self._grads = vmap(grad(worker_loss, has_aux=True), in_dims=(None, 0, 0))

    def worker_grads(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x (n, b, 3, 32, 32), y (n, b) -> flat gradients (n, d) and per-sample losses (n, b)."""
        g, per = self._grads(self.params, x, y)
        return torch.cat([g[n].reshape(x.shape[0], -1) for n in self.names], 1), per.detach()

    @torch.no_grad()
    def logits(self, x: torch.Tensor, chunk: int = 1_000) -> torch.Tensor:
        return torch.cat([functional_call(self.module, self.params, (x[i: i + chunk],))
                          for i in range(0, len(x), chunk)])


# ----------------------------------------------------------------------------- defense
def aggregate(grads: torch.Tensor, defend: int, C: float, sigma: float, noise: torch.Tensor,
              defense: str = "clipnoise") -> torch.Tensor:
    """W = 0: mean of the worker gradients. W = 1, clipnoise: clip each to norm C, average, add noise * sigma * C / n.
    W = 1, krum: the krum library's Krum with f = F_ASSUMED (one worker's gradient); multikrum: the library's
    Multi-Krum (average of the m = n - 2f - 3 best;
    multikrum13: m = n - f). The noise is used by clipnoise only."""
    if not defend:
        return grads.mean(0)
    n = grads.shape[0]
    if defense == "krum":
        return Krum.aggregate(grads, n=n, f=F_ASSUMED)
    if defense == "multikrum":  # library default m = n - 2f - 3 (= 7 for n = 16, f = 3): average of the m best
        return MultiKrum.aggregate(grads, n=n, f=F_ASSUMED)
    if defense == "multikrum13":  # m = n - f (= 13): drops only the f worst-scored gradients
        return MultiKrum.aggregate(grads, n=n, f=F_ASSUMED, m=n - F_ASSUMED)
    scale = (C / grads.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)
    return (grads * scale).mean(0) + noise * (sigma * C / n)


# ----------------------------------------------------------------------------- one run
Policy = Callable[[list[dict], int], int]


@torch.no_grad()
def _acc(model: FlatModel, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    lg = model.logits(x)
    return (lg.argmax(1) == y).float().mean().item(), F.cross_entropy(lg, y).item()


@torch.no_grad()
def _rate(model: FlatModel, x: torch.Tensor | None, target: int) -> float:
    return math.nan if x is None else (model.logits(x).argmax(1) == target).float().mean().item()


def observable(row: dict) -> dict:
    """What a defender may see: drops every outcome (y_*), attack label (u_*) and attack description."""
    hidden = ("y_", "u_", "attack", "poison_frac", "n_attackers", "target", "flip_source", "onset", "end",
              "condition")
    return {k: v for k, v in row.items() if not k.startswith(hidden)}


class Sim:
    """One training, advanced block by block. snapshot() / restore() save and reload the whole state (weights,
    momentum, every random stream, the signal tracker): a run restored at block b and continued with another
    schedule is identical to a full run with that schedule (trunks and branches, xp9/branch9.py)."""

    def __init__(self, cfg: Run9, data: Cifar | None = None, device: str | None = None):
        self.cfg = cfg
        dev = self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        self.data = data if data is not None else load_cifar(str(dev))
        self.ev = eval_sets(self.data, cfg)
        self.model = FlatModel(cfg.seed + INIT_STREAM, dev)
        self.momentum = torch.zeros_like(self.model.theta)
        self.gens = {k: torch.Generator(device=dev).manual_seed(cfg.seed + off) for k, off in
                     (("data", DATA_STREAM), ("perm", PERM_STREAM), ("noise", NOISE_STREAM), ("flip", FLIP_STREAM))}
        self.tracker = SignalTrackerV2(N_WORKERS, F_ASSUMED)
        self.attackers = range(N_WORKERS - cfg.n_attackers, N_WORKERS)
        self.base = {"run": cfg.run, "stage": cfg.stage, "condition": cfg.condition, "seed": cfg.seed, "p": cfg.p,
                     "sigma": cfg.sigma, "attack": cfg.attack, "poison_frac": cfg.poison_frac,
                     "n_attackers": cfg.n_attackers, "target": cfg.target, "flip_source": cfg.flip_source,
                     "onset": cfg.onset, "end": cfg.end, "plan": cfg.plan, "plan_start": cfg.plan_start,
                     "defense": cfg.defense}
        self.fine: list[dict] = []
        self.fine_end = cfg.onset + FINE_BLOCKS if cfg.fine and cfg.attack != "none" else -1

    # -- state
    def snapshot(self) -> dict:
        return {"theta": self.model.theta.clone(), "momentum": self.momentum.clone(),
                "gens": {k: g.get_state() for k, g in self.gens.items()}, "tracker": copy.deepcopy(self.tracker)}

    def restore(self, snap: dict) -> None:
        self.model.theta.copy_(snap["theta"])  # in place: the parameter views share theta's memory
        self.momentum.copy_(snap["momentum"])
        for k, g in self.gens.items():
            g.set_state(snap["gens"][k])
        self.tracker = copy.deepcopy(snap["tracker"])

    # -- one block
    def _batch(self, active: bool) -> tuple[torch.Tensor, torch.Tensor]:
        cfg, data, dev, k = self.cfg, self.data, self.dev, self.cfg.k_poisoned
        idx = torch.randint(len(data.y_train), (N_WORKERS, MICRO_BATCH), generator=self.gens["data"], device=dev)
        x, y = data.x_train[idx], data.y_train[idx]  # (n, b, 3, 32, 32), (n, b): new tensors
        if active:
            for w in self.attackers:
                if cfg.attack == "flip":
                    j = torch.randint(len(self.ev.flip_pool), (k,), generator=self.gens["flip"], device=dev)
                    x[w, :k] = self.ev.flip_pool[j]
                else:
                    x[w, :k] = stamp(x[w, :k], cfg.attack)
                y[w, :k] = cfg.target
        return x, y

    def _update(self, grads: torch.Tensor, w: int) -> None:
        model = self.model
        noise = torch.randn(model.d, generator=self.gens["noise"], device=self.dev)  # drawn at every step
        with torch.no_grad():
            g = aggregate(grads, w, C_CLIP, self.cfg.sigma, noise, self.cfg.defense) + WEIGHT_DECAY * model.theta
            self.momentum.mul_(MOMENTUM).add_(g)
            model.theta.add_(self.momentum, alpha=-LR)

    def block(self, b: int, w_prev: int, decide: Callable[[dict], int]) -> dict | None:
        """Run block b. decide(row) -> W_b gets the row holding block b's X. Returns the full row, or None if
        the gradients are not finite (diverged before the block). A row with u_diverged = 1 ends the run."""
        cfg, model, data, ev = self.cfg, self.model, self.data, self.ev
        active = cfg.active(b)
        val_pre, _ = _acc(model, data.x_val, data.y_val)
        # first step of the block: gradients and signals before any aggregation
        x, y = self._batch(active)
        grads, per = model.worker_grads(x, y)
        if not bool(torch.isfinite(grads).all()):
            return None
        perm = torch.randperm(N_WORKERS, generator=self.gens["perm"], device=self.dev)  # order hides the attackers
        stacked, mb_losses = grads[perm], per.mean(1)[perm]
        sig = round_signals(stacked, mb_losses, C_CLIP)
        sig.update(self.tracker(stacked, mb_losses, per[perm].flatten(), y[perm].flatten()))
        row = {**self.base, "block": b, "step": b * cfg.block_len, **{c: sig[c] for c in SIGNALS},
               "x_val_acc_pre": val_pre, "W_prev": w_prev, "t": b / cfg.n_blocks}
        w = int(decide(row))
        self._update(grads, w)
        fine = b < self.fine_end and b >= cfg.onset
        for s in range(1, cfg.block_len):
            if fine and s % FINE_EVERY == 0:
                self.fine.append({"run": cfg.run, "step": b * cfg.block_len + s,
                                  "y_atk": _rate(model, ev.atk, cfg.target)})
            x, y = self._batch(active)
            self._update(model.worker_grads(x, y)[0], w)
        if fine:
            self.fine.append({"run": cfg.run, "step": (b + 1) * cfg.block_len,
                              "y_atk": _rate(model, ev.atk, cfg.target)})
        acc, loss = _acc(model, *ev.clean)
        row.update({"W": w, "y_clean_acc": acc, "y_clean_loss": loss, "y_atk": _rate(model, ev.atk, cfg.target),
                    "u_active": int(active)})
        # block score: clean accuracy minus attack success (0 without attack); the label is its average over blocks
        row["y_u"] = acc - (0.0 if math.isnan(row["y_atk"]) else row["y_atk"])
        if not math.isfinite(loss):
            row["u_diverged"] = 1
        return row

    def final(self) -> tuple[float, float, float]:
        acc, loss = _acc(self.model, self.data.x_test, self.data.y_test)
        return acc, loss, _rate(self.model, self.ev.atk_full, self.cfg.target)


def simulate(cfg: Run9, data: Cifar | None = None, device: str | None = None, policy: Policy | None = None,
             schedule: list[int] | None = None) -> tuple[list[dict], dict, list[dict]]:
    """Train one run. Returns (one row per block, run summary, fine log).

    schedule: overrides cfg.schedule() (tests). policy(history, b) -> W_b decides each block online from the
    observable part of rows 0..b (row b holds block b's X only); it overrides the schedule.
    """
    t0 = time.time()
    sim = Sim(cfg, data, device)
    W = list(cfg.schedule() if schedule is None else schedule)
    if len(W) != cfg.n_blocks:
        raise ValueError(f"schedule has {len(W)} blocks, expected {cfg.n_blocks}")
    rows: list[dict] = []
    for b in range(cfg.n_blocks):
        def decide(row: dict, b: int = b) -> int:
            if policy is not None:
                W[b] = int(policy([observable(r) for r in rows + [row]], b))
            return int(W[b])
        row = sim.block(b, W[b - 1] if b else 0, decide)
        if row is None:  # training diverged: stop the run (summary: diverged = 1)
            break
        planned = bool(cfg.plan) and b >= cfg.plan_start  # W set by the plan: no logging probability
        row["prop"] = math.nan if planned or policy is not None else cfg.p
        rows.append(row)
        if row.get("u_diverged"):
            break
    final_acc, final_loss, final_atk = sim.final()
    summary = {**sim.base, "n_blocks_run": len(rows), "diverged": int(len(rows) < cfg.n_blocks),
               "defended_share": float(np.mean([r["W"] for r in rows])) if rows else math.nan,
               "y_final_clean_acc": final_acc, "y_final_clean_loss": final_loss, "y_final_atk": final_atk,
               "J": final_acc - (0.0 if math.isnan(final_atk) else final_atk),
               # the outcome used for labels: block score averaged over the run, and from the plan start (gt runs)
               "J_mean": float(np.mean([r["y_u"] for r in rows])) if rows else math.nan,
               "J_mean_from_plan": (float(np.mean([r["y_u"] for r in rows if r["block"] >= cfg.plan_start]))
                                    if cfg.plan and rows else math.nan),
               "wall_s": round(time.time() - t0, 1), "device": str(sim.dev), "n_params": sim.model.d,
               "config": asdict(cfg)}
    return rows, summary, sim.fine
