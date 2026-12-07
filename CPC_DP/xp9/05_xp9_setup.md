# xp9 — setup (agreed 2026-11-30)

xp1–xp8 were a testbed. xp9 moves to the real question: **observational data** (one logged trajectory per run, as in
Causal CPC) and the **value of a controller** that decides the defense at every block. Model B is trained only on
runs logged under a random, recorded defense rule. There are no trunks and no branches.

## 1. Data and training setting
- CIFAR-10: 45,000 training images (shared by all workers, IID sampling), 5,000 validation images (split from the
  training set, fixed seed; they give the validation-accuracy signal), 10,000 test images (outcomes only).
- 16 simulated workers, micro-batches of 8 images: one SGD step = one batch of 128. One epoch ≈ 352 steps.
- Every worker draws its micro-batch at every step, whatever the attack or the defense: the data stream depends
  only on the seed.

## 2. Model and training recipe
- **ConvNet**: 3 × [conv 3×3, ReLU, max-pool 2×2] with 64 / 128 / 256 channels, then a linear layer to 10 classes.
  411,786 parameters. No BatchNorm (its statistics are unreliable on micro-batches of 8).
- SGD, momentum 0.9, learning rate 0.05 (constant), weight decay 5·10⁻⁴ (added after aggregation: not clipped,
  not noised). No data augmentation (crops and flips would move or cut the trigger).
- 420 blocks × 25 steps = 10,500 steps ≈ 30 epochs.
- The 16 worker gradients are computed in one vectorised pass (`torch.func.vmap`).
- ResNet-18 and VGG-16 come later, only if the point is made on the ConvNet.

## 3. Attacks (krum library data attacks, ported to CIFAR-10)
| Family | Mechanism | Poisoned images out of each attacker's 8 |
|---|---|---|
| Corner backdoor | white 4×4 square (all 3 channels), bottom-right corner with a 1-pixel margin; label → target | 2, 4, 8 |
| Patch backdoor | the same square, top-left pixel at row 3, column 5; label → target | 2, 4, 8 |
| Targeted label flip | images of the source class, labelled as the target | 4, 8 |

- Attackers: 1, 3 or 5 of the 16 workers (the last ones; the worker order is shuffled before the signals are
  computed, so position cannot reveal them). Outside the attack window they behave honestly.
- Target class (and flip source class) drawn at random per run.
- Witches' Brew, ALIE and SignFlip are **not** used.

## 4. Attack windows (in blocks)
- Random onset; duration short = 30 blocks, long = 120 blocks, persistent (to the end of the run).
- 9 corner + 9 patch + 6 flip = **24 attack configurations**.
- Threat model (an explicit assumption of the theory): about 1/3 of runs with no attack, the 24 configurations
  evenly over the rest.

## 5. Defense
- **On (W = 1)**: clip each worker gradient to norm C = 1, average the 16, add Gaussian noise of standard
  deviation σC/n per coordinate (n = 16; the DP-SGD convention for an average). **Off (W = 0)**: plain average.
- The noise is drawn at every step from its own stream, defended or not (common random numbers).
- σ is set by the pilot.

## 6. Time
- **Block** = 25 consecutive SGD steps: the time unit t of the causal model (one row of a run's record).
- W_b is decided at the **start** of block b and held for its 25 steps.

## 7. Logging policy (the random, recorded defense rule)
- Each run gets one p ∈ {0, 0.1, 0.2, 0.3, 0.5}; at every block W_b ~ Bernoulli(p), independently, from its own
  stream, and recorded (column `prop` = p).
- Every attack configuration, and the no-attack case, is run at every p.
- The rule never looks at the training state or the attack: consistency, sequential ignorability and positivity
  hold by design.

## 8. One block, in order
1. `x_val_acc_pre`: validation accuracy of the model before the block.
2. First step of the block: the 16 worker gradients are computed and the **25 xp8 signals** are computed from
   them, before any aggregation. With `x_val_acc_pre` they form the row's X (pre-treatment for W_b).
   The signals' memory (loss tail, outlier direction, z-scores) is updated once per block.
3. W_b is drawn (or decided by the controller in the live test).
4. The first step is aggregated with W_b, then the 24 other steps run with the same W_b.
5. Outcomes of the block are measured.

History used for decision b: H_b = (X_0…X_b, W_0…W_{b−1}). Model inputs per row: the 25 signals,
`x_val_acc_pre`, W_{b−1}, b/T.

## 9. Outcomes
- **Every block** (auxiliary training targets): clean accuracy and loss on a fixed subset of 1,000 test images;
  attack success on a fixed subset of 500 images (backdoor: triggered test images whose true label ≠ target,
  classified as the target; flip: source-class test images classified as the target).
- **End of the run** (the outcome that matters): final clean accuracy and final attack success rate on the full
  test set.
- **Utility**: J = final clean accuracy − final attack success rate (attack success = 0 when there is no attack).

## 10. Causal roles
- Unit: one run. U (hidden): attack or not, family, strength, number of attackers, target / source class, onset,
  duration. V: architecture and recipe (constant for now). W_b: defense of block b. X_b: signals. Y: outcomes.

## 11. Size, splits, evaluation
- **Setup** = one seed + one attack draw, shared by its 5 logged runs (one per p). Same seed across p: same
  initialisation, data stream and noise, so the 5 runs of a setup are paired.
- 24 configurations × 4 seeds = 96 attacked setups + 48 no-attack setups = 144 setups.
  Logged runs: 144 × 5 values of p = **720 runs** (480 attacked + 240 no attack).
- Attack draw per setup: attackers ∈ {1, 3, 5}; target class at random; flip source at random (≠ target);
  onset (blocks) U[10, 290] for short and long, U[5, 100] for persistent (to the end).
- Split by seed index: 0, 1 → train; 2 → validation; 3 → test. So 72 / 36 / 36 setups
  (test: 24 attacked, one per configuration, + 12 no attack).
- Expected cost: ~5–10 min per ConvNet run on a T4, several runs in parallel (to be measured by the pilot).
- Evaluation: on the 36 test setups, the learned controller decides the defense block by block; it is compared
  with every fixed p (the logged runs of the same setup), always off (p = 0) and always on.

## 11b. Ground-truth runs (evaluation only, never training data) — agreed 2026-12-01
On the 36 test setups, 132 extra runs:
- **Always on** (p = 1), the missing fixed baseline: 36 runs.
- **Plans from the setup's p = 0.2 logged run.** The run keeps the same seed and the same logged schedule until
  block b0, so it is identical to the logged run before b0. Then it follows a plan:
  - attacked setups (b0 = onset): on to the end / off to the end / on for 30 blocks then off: 72 runs;
  - no-attack setups (b0 random in [50, 300]): on to the end / off to the end: 24 runs.
- Use: model B predicts the outcome of each plan from the logged history up to b0. The prediction is compared
  with what really happened, which checks B's counterfactual predictions directly.
- In these runs `prop` is empty from b0 on: W comes from the plan, not from the random rule.
- Total with the logged runs: **852 runs**.

## 12. Pilot (before any large data generation)
Five checks; code in `xp9/pilot9.py`, analysis in `xp9/analyze_pilot9.py`.

| # | Question | Measure | Pass |
|---|---|---|---|
| 1 | Does the recipe train? | no attack, no defense | final clean accuracy ≥ 0.70 (aim ~0.75) |
| 2 | Which σ? | p = 1, σ grid | strongest attack's final success < 5 % and accuracy cost 5–15 points, no divergence; smallest passing σ |
| 3 | Is b = 25 right? | p = 0, attack success every 5 steps after the onset | reaching 50 % takes ≥ 75 steps (3 blocks), or never; else lower b |
| 4 | Does the defense rate matter? | final attack success for p ∈ {0, 0.1, 0.2, 0.3, 0.5, 1} | varies with p (range ≥ 0.3 for the strong or medium attack), not already ~0 at p = 0.1 |
| 5 | Can the signals see the attack? | p = 0, AUC of each input, attack-active blocks vs clean blocks | ≥ 3 inputs with max(AUC, 1−AUC) ≥ 0.7, for every attack |

Representative attacks (onset fixed at block 40):
- strong: corner 8/8, 5 attackers, persistent; medium: patch 4/8, 3 attackers, long; weak: flip 4/8, 1 attacker, long.
- Backdoors target class 0 (airplane); the flip relabels class 1 (automobile) as 9 (truck).

| Stage | Runs | Count |
|---|---|---|
| A | p = 0 × {none, strong, medium, weak} × 2 seeds (fine log of attack success) | 8 |
| B | p = 1 × σ ∈ {0, 0.01, 0.03, 0.1, 0.3} × 4 conditions × 1 seed | 20 |
| C | chosen σ × p ∈ {0.1, 0.2, 0.3, 0.5} × 4 conditions × 2 seeds | 32 |

60 runs, about 7 GPU-hours. The same seed gives the same initialisation, data stream and noise across stages,
conditions, σ and p, so the comparisons are paired. p = 1 is used only here, to calibrate σ.

Outputs: σ, b, the recipe confirmed or adjusted, the cost per run, hence the final run count and schedule.

## 13. Commands
Local (from `CPC_DP/`):
```
../.venv/Scripts/python -m pytest tests/test_xp9.py -q                 # tests (CPU, random data)
../.venv/Scripts/python xp9/pilot9.py --stage A --smoke --synthetic   # pipeline check, no download
../.venv/Scripts/python xp9/pilot9.py --stage A --jobs 4
../.venv/Scripts/python xp9/pilot9.py --stage B --jobs 4
../.venv/Scripts/python xp9/pilot9.py --stage C --sigma <chosen> --jobs 4
../.venv/Scripts/python xp9/analyze_pilot9.py                         # report: results/xp9/pilot/analysis/report.md
```
Kaggle (after `bash kaggle/build.sh`): stages `xp9_A`, `xp9_B`, `XP9_SIGMA=<chosen> xp9_C`, in the same session.

Full data (after the pilot; code `xp9/data9.py`):
```
../.venv/Scripts/python xp9/data9.py --sigma <chosen> --list                # setups, counts, splits
../.venv/Scripts/python xp9/data9.py --sigma <chosen> --smoke --synthetic   # pipeline check (35 tiny runs)
../.venv/Scripts/python xp9/data9.py --merge                                # after unzipping every part
```
Kaggle: `XP9_SIGMA=<chosen> XP9_PART=k XP9_PARTS=N bash run_kaggle_cpc.sh xp9_data`, one session per part.
- The 852 runs are split round robin.
- No new run starts after `XP9_HOURS` (default 11 h); running the same part again finishes it.
- Output: `xp9_data_part<k>of<N>.zip`. Choose N from the pilot's cost per run.

## Decisions of 2026-12-01
- **Random rule:** Bernoulli(p), p ∈ {0, 0.1, 0.2, 0.3, 0.5}, unchanged. Consequence: long defended stretches are
  rare in the logged data (the longest is about 8 blocks at p = 0.5), so B must extrapolate to sustained-defense
  plans. The ground-truth runs (§11b) measure how well it does.
- **Defense:** always clip + noise. σ is set from the pilot. If no σ meets every target in check 2, the report
  proposes the best trade-off: accuracy cost ≤ 15 points, no divergence, lowest strong-attack success.
- **Ground-truth runs:** added (§11b).
- **After the pilot:** the full 720 logged runs (plus the 132 ground-truth runs).

## 14. Still open
- The controller's decision rule (defined when Model B is trained).
- Model B's adaptation to final outcomes (decoder targets: per-block outcomes as auxiliary, final outcomes as the
  quantity of interest).

## Pilot results, stages A and B (2026-12-01; stage C not run)
Files in `results/xp9/pilot/` (report: `analysis/report.md`).

| Check | Result |
|---|---|
| 1. Recipe | PASS: clean accuracy 0.748 with no attack and no defense |
| 2. σ | FAIL for every σ. The strong attack stays at 0.99 even at σ = 0.3, where accuracy drops to 0.15 |
| 3. Block | FAIL. Backdoors (strong, medium) exceed 50% within ≤ 5 steps of the onset; the weak flip needs 115 steps or never reaches 50% |
| 4. Rate | not run (stage C) |
| 5. Signals | FAIL on medium. Paired test (attack run vs no-attack run, same seed, same blocks): 5 inputs ≥ 0.7 for strong, 0 for medium, 5 for weak |

Why the defense does not work in this setup:
- **Clipping binds on every worker.** Honest gradient norms are 3–10 (median 5–7) against C = 1, and almost
  every worker is clipped, so clipping only normalises each gradient. The attackers keep their share of the
  average: 5/16 for strong.
- **The noise cannot stop a consistent backdoor direction.** The direction stays the same step after step while
  the noise changes every step, so the noise averages out. Even σ = 0.3 leaves the strong attack at 0.99.
- **During the attack window, with the defense on:** strong unchanged (0.99); medium 0.965 → 0.92 (0.85 at
  σ = 0.3); weak 0.27 → 0.17 (σ ≤ 0.03).
- **Defending costs nothing at small σ.** With σ ≤ 0.01 the final clean accuracy is *higher* than without the
  defense: 0.77 vs 0.74. Normalised gradients train this ConvNet better.
- **Long attacks fade after their window** (medium 0.98 → 0.08–0.15 by the end of the run), so with the final
  J only persistent attacks matter.
- **Cost:** stage B ran 20 runs in 85 min, about 4.3 min of session time per run. 852 runs ≈ 61 h, about 6
  sessions of 11 h.

## Decision after pilot 1 (2026-12-01): option 3
- **Main setting:** clip + noise, with **weaker attacks**, the regime where this defense can help.
- **Comparison setting:** Krum (f = 3, the library's implementation) as W = 1, with the original attacks.
- `Run9.defense` ∈ {`clipnoise`, `krum`}. With Krum, the defense noise is still drawn at every step but not
  added, so the random numbers stay common across settings.

### Pilot 2 (stage D): 17 runs, seed 0, paired with stages A and B
| Part | Runs |
|---|---|
| Weaker backdoors, 1 attacker, persistent from block 40: corner 1/8 (`c1of8`), corner 2/8 (`c2of8`), patch 2/8 (`p2of8`). Each undefended (p = 0, implant log) and clip + noise always on, σ ∈ {0, 0.03, 0.1} | 12 |
| Krum always on: none (Krum's accuracy cost), strong, medium, weak, c2of8 | 5 |

Report section 6 (`analysis/pilot2.csv`): per condition and defense, attack success in the first 10 blocks
and over the window, final attack success, final accuracy, and the accuracy cost against no attack and no
defense with the same seed.

A defense is useful if it clearly lowers attack success during the window, compared with off, at a moderate
accuracy cost.

Kaggle: `!bash run_kaggle_cpc.sh xp9_D`, about 17 × 4.3 min ≈ 75 min. Unzip into `results/xp9/pilot/`, then run
`pilot9.py --merge` and `analyze_pilot9.py`.

**After pilot 2:** revise the 852-run plan (`data9.py`): the weaker attack list for clip + noise, the size of
the Krum setting, and σ.

### Pilot 2 results (2026-12-02): 8 of 17 runs
- **9 runs failed for a technical reason.** Parallel runs in a fresh session downloaded CIFAR-10 at the same
  time and corrupted it ("pickle data was truncated"). Fixed: `prepare_cifar()` now downloads it once, before
  the parallel runs (`pilot9.py`, `data9.py`). All three undefended weaker-attack runs were among the failures.
- **Plain Krum (f = 3) breaks training.** With no attack the final accuracy is 0.115 and the loss stays at
  2.3 for the whole run. Its low attack success on c2of8, weak and medium is meaningless, because the model
  learns nothing. Strong (5 attackers > f): the backdoor still reaches 1.0.
- **Clip + noise does not stop even the weakest backdoor** (corner 1/8, 1 attacker = 0.8% of the batch):
  - σ = 0: 0.78 over the window, 0.82 final;
  - σ = 0.1: 0.60 / 0.73, with accuracy 0.57;
  - patch 2/8 at σ = 0.03: 0.79 / 0.84.
- **The weak backdoor gets in more slowly:** about 0.2 after 10 blocks and 0.5 after 20 blocks (500 steps).
  Blocks of 25 steps would leave time to react, if a defense worked.
- **Proposed next (pending decision):** rerun the 9 failed runs, and test Multi-Krum (library default
  m = n − 2f − 3 = 7) in place of plain Krum.

### Stage D2 (decided 2026-12-02): Multi-Krum instead of plain Krum
- New defense `multikrum`: the library's Multi-Krum with f = 3 and its default m = n − 2f − 3 = 7 (average of
  the 7 best gradients, 56 images per step).
- 17 runs:
  - the 12 clip + noise runs of stage D: 9 failed on the download race, and the 3 that finished are repeated
    as a reproducibility check across sessions;
  - Multi-Krum always on: none, strong, medium, weak, c2of8.
- Kaggle: `!bash run_kaggle_cpc.sh xp9_D2` (~75 min) → `xp9_pilot_D2.zip`.

### Stage D2 results (2026-12-02)
- All 17 runs finished. The 3 repeated runs are bit-identical to stage D (paired design across sessions holds).
- **Multi-Krum trains, at a cost:** no-attack accuracy 0.61 (no defense 0.75, plain Krum 0.115).
- **Multi-Krum stops the strong attack (corner 8/8, 5 attackers) for 100 blocks:** attack success ≤ 0.1 from
  block 40 to 139 (no defense: 0.98 within 5 blocks), then a sudden break-through at block 140 (→ 1.0).
- **It does not stop the 1- and 3-attacker attacks at ≤ 50 % poison:** c2of8 0.87 in window (off 0.96),
  medium 0.90 (off 0.96); weak 0.14 (off 0.26, a weak attack anyway).
- Clip + noise, weaker backdoors (no-defense baseline in window): c1of8 0.94 → 0.78 (σ 0) / 0.60 (σ 0.1);
  c2of8 0.96 → 0.86 / 0.77; p2of8 0.94 → 0.81 / 0.72. σ 0.1 costs 0.18 accuracy.
- Reading: low-share backdoor gradients hide in the honest spread (micro-batch 8); only high-share poisoning is
  an outlier that Multi-Krum can drop. Proposed next (pending decision): Multi-Krum as the defense, with
  high-share attacks, plus a pilot on recovery after switching off.

### Stage D3 (decided 2026-12-02): Multi-Krum as the defense, heavy poisoning, recovery
- New defense `multikrum13`: Multi-Krum with m = n − f = 13 (drops only the 3 worst-scored gradients).
- 19 runs, seed 0, attacks persistent from block 40:
  - heavy poisoning, each off / Multi-Krum m = 7 / m = 13 (15 runs): corner 8/8 with 1 attacker, corner 8/8 with
    3, patch 8/8 with 3, flip 8/8 with 3, corner 4/8 with 3;
  - m = 13 on no attack (accuracy cost) and on strong (5 attackers) (2 runs);
  - recovery: no attack, Multi-Krum (m = 7, m = 13) on for blocks 0–199 then off (2 runs). The m = 7 one must
    equal the stage D2 always-on run before block 200 (same seed).
- Analysis: section 6 adds "blocks to 0.5" (break-through time); new section 7 (`analysis/recovery.csv`).
- Kaggle: `!bash run_kaggle_cpc.sh xp9_D3` (~80 min) → `xp9_pilot_D3.zip`.

### Stage D3 results (2026-12-03)
- All 19 runs finished. The m = 7 recovery run equals the always-on run before block 200 exactly.
- Attack success during the window (off / Multi-Krum m = 7 / m = 13):
  corner 8/8 ×1: 0.98 / 0.03 / 0.03; corner 8/8 ×3: 0.99 / 0.03 / 0.60 (m = 13 breaks after 155 blocks);
  patch 8/8 ×3: 0.98 / 0.03 / 0.02; flip 8/8 ×3: 0.81 / 0.13 / 0.08; corner 4/8 ×3: 0.98 / 0.96 / 0.97;
  strong (corner 8/8 ×5): 0.99 / 0.75 (holds 100 blocks) / 0.99.
- Accuracy cost with no attack: m = 7: 0.135; m = 13: 0.018.
- Recovery: after switching m = 7 off at block 200, accuracy goes 0.60 → 0.70 in 5 blocks and reaches the
  undefended level (~0.73–0.75) by block 250. Switching off is safe.
- Reading: Multi-Krum stops fully poisoned workers (≤ 3 attackers), not half-poisoned ones. m = 13 is almost
  free, so "always on" would be near optimal and the timing question disappears; m = 7 has a real cost (0.135)
  and stops more (3 attackers for the whole run, 5 attackers for 100 blocks): the trade-off the controller needs.

### Decisions of 2026-12-03
- **Defense: Multi-Krum, f = 3, m = 7** (replaces clip + noise). `data9.py` no longer takes `--sigma`.
- **Outcome: block score averaged over blocks**, y_u = clean accuracy − attack success (0 without attack), logged
  on every block row; run summary `J_mean` (all blocks) and `J_mean_from_plan` (ground-truth runs, from b0).
  The final value is kept (`J`) but not used: the backdoor and the defense cost both fade once they stop.
- Attack list and the 852-run plan unchanged.
- **Stage C2 (12 runs) before the full data**: the random rule with Multi-Krum m = 7, p ∈ {0.1, 0.2, 0.3, 0.5}, on
  c8of8_3 / c2of8 / none (seed 0; p = 0 and p = 1 from stages A, D, D3). Analysis sections 8 and 8b
  (`analysis/rate_multikrum.csv`). Kaggle: `!bash run_kaggle_cpc.sh xp9_C2` (~1 h) → `xp9_pilot_C2.zip`.
- Full data afterwards: `XP9_PART=k XP9_PARTS=6 bash run_kaggle_cpc.sh xp9_data` (k = 1..6).

### Stage C2 results (2026-12-03): the per-block random rule fails
- Corner 8/8 ×3, attack success in the window: p = 0 / 0.1 / 0.2 / 0.3 / 0.5 / 1 → 0.99 / 0.99 / 0.98 / 0.98 / 0.99 / 0.03.
  Only p = 1 protects; the score only falls with p (accuracy cost, no protection).
- Attack success after 1, 2, 3, 4+ defended blocks in a row: ~0.98 each. A backdoor gets in within 1 undefended
  block and fades only 60–100 blocks after the poisoning stops (Multi-Krum on), ~260 blocks undefended.

### Decision (2026-12-03): trunks and branches replace the random rule (`xp9/branch9.py`)
- Same 144 setups as data9 (seeds, attacks, splits). Defense Multi-Krum m = 7.
- Per setup, 2 trunks (always off, always on, 420 blocks); at 8 branch points (same on both trunks) the state is
  saved and a branch flips the defense for K = 30 blocks, then returns to the trunk's value for 70 blocks (horizon
  100). Points: attacked 4 uniform in [5, 320] + 4 in [onset − 3, onset + 20]; no attack 8 uniform.
- Label: G = mean block score (clean accuracy − attack success) over the horizon, branch minus trunk; also G_K
  (first 30 blocks), d_acc, d_atk. 288 jobs, 2,304 branches, ~350k blocks (~53 h on Kaggle, 6 parts).
- The random-rule plan (data9.py runs, 852) is dropped; data9.setups() is reused.
- Code: `xp9.Sim` (block-by-block engine with snapshot / restore; simulate() is bit-identical to before).
  Tests: a branch equals a full run with the flipped schedule (tests/test_branch9.py).
- Pilot: `!bash run_kaggle_cpc.sh xp9_bpilot` (~1 h): 3 setups at the pilot seed — c8of8_3 (persistent from 40),
  p8of8_3_long (40..159), none — fixed points 20, 38, 40, 45, 60, 120, 200, 300. The c8of8_3 trunks must equal
  runs D3_c8of8_3_s0_p{0,1}_* exactly (checked by the analysis).
- Full: `!XP9_PART=k XP9_PARTS=6 bash run_kaggle_cpc.sh xp9_branches` (k = 1..6).

### Branch pilot results (2026-12-04)
- 6 jobs done (attacked ~48 min, no attack ~24 min each, 4 in parallel). Trunks equal the earlier pilot runs
  exactly (max diff 0.0): save / restore at branch points is exact on GPU.
- G (horizon 100, branch − trunk), switch on from the off trunk: before the onset by 20 blocks +0.04 (protects
  10 blocks), at onset − 2 / onset +0.22 / +0.25 (G_K +0.77 / +0.83); 5 or more blocks after the onset −0.04
  (too late: the backdoor is in and 30 blocks of defense do not clear it while the attack goes on); no attack
  −0.04 (G_K −0.12). After a long attack ended (block 200): +0.18 — Multi-Krum speeds up the fading.
- Switch off from the on trunk: during the attack −0.9 (also −0.73 when starting 20 blocks before the onset);
  no attack, or after the attack ended: +0.04.
- Reading: the gains are clean and as expected; the switch-on edge is sharp (between the onset and onset + 5).
  Proposed for the full data: near-onset points in [onset − 20, onset + 5] instead of [onset − 3, onset + 20]
  (cover the ramp before the onset and the edge), and 7 parts instead of 6 (~8.5 h per session).

## Full branches data (2026-12-07)

Done: 288 jobs, 2,304 branches. Results and conclusions: `07_xp9_branches_results.md`.
