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
