# xp9: trunks and branches, full data results (2026-12-07)

Setup: CIFAR-10 ConvNet, 16 workers, 420 blocks of 25 steps. Defense = Multi-Krum (f = 3, m = 7).
Block score y_u = clean accuracy - attack success. 144 setups (96 attacked, 48 no attack; split 72 / 36 / 36).
Per setup two trunks (defense always off, always on) and 8 branches per trunk: the defense is flipped for 30 blocks,
then follows the trunk again. G = mean y_u over 100 blocks, branch minus trunk. 288 jobs, 2,304 branches.

Code: `xp9/branch9.py` (runs), `xp9/analyze_branches9.py` (analysis).
Output: `results/xp9/branches/analysis/` (report.md, csv tables, `gain_vs_onset.png`, `trunks_per_config.png`).

## Checks

| Check | Result |
|---|---|
| Jobs done / diverged | 288 / 0 |
| Branches with the full 100-block horizon | 2,304 / 2,304 |
| Branch start = trunk state (pre-block accuracy difference) | 0.0 |
| Compute | 214 GPU-job hours (7 Kaggle sessions) |

## 1. Always on vs always off

| | J (mean score, 420 blocks) |
|---|---|
| Always off | 0.401 |
| Always on | 0.392 |
| Best of the two, per setup (needs to know the setup) | 0.465 |

- Multi-Krum costs about 0.13 clean accuracy whenever it is on (0.72 -> 0.59).
- It pays only against 8/8 attacks (on - off: +0.12 to +0.50) and a little against 4/8 long ones.
- Against 2/8 and most 4/8 attacks it does not stop the backdoor (attack success barely changes) and only costs accuracy.
- Always on beats always off only if more than 72% of runs are attacked (with this attack mix).

## 2. Multi-Krum is breached

Share of attacked setups where attack success still goes above 0.5 with the defense always on:

| Poisoned | 1 attacker | 3 attackers | 5 attackers |
|---|---|---|---|
| 2/8 | 100% | 100% | 100% |
| 4/8 | 50% | 100% | 100% |
| 8/8 | 0% | 20% | 38% |

## 3. Gains by phase (mean G)

| Branch start | Switch on (trunk off) | Switch off (trunk on) |
|---|---|---|
| No attack | -0.050 | +0.031 |
| Before the onset (window ends before it) | -0.051 | +0.038 |
| Window covers the onset | +0.060 (8/8: +0.155) | -0.220 (8/8: -0.527) |
| Onset +1 to +5 | -0.004 | -0.225 |
| During the attack (> onset + 5) | -0.024 | -0.177 (8/8: -0.500) |
| After the attack ended | **+0.097** (corner/patch +0.08 to +0.19; flip -0.06) | +0.025 |

## 4. Timing: the defense must be on before the onset

Switch on, 8/8 attacks, by branch start - onset:

| -30..-20 | -20..-10 | -10..-5 | -5..-2 | -2..0 | +1..+2 | +3..+5 |
|---|---|---|---|---|---|---|
| +0.01 | +0.08 | +0.19 | +0.23 | **+0.31** | -0.01 | 0.00 |

- The backdoor implants within one block. One block too late and the gain is gone (except label flip, which
  is reversible: +0.08 to +0.15 still after the onset).
- Switching on during an ongoing corner/patch 8/8 attack does not lower attack success at all in 30 blocks
  (d_atk over the 30 blocks: 0.00). After the attack ends, the same switch-on lowers it by 0.17 to 0.25.
  Likely reason: once the backdoor is in, the poisoned gradients look normal and Multi-Krum keeps them.

## 5. Can the signals tell when to switch?

The defender chooses W_b after seeing block b's row: the signals of b's first step (computed from the 16
gradients before aggregation) and the accuracy before b. So the onset block's own poisoned gradients are visible
before the decision of that block.

- **The attack is visible at the onset block itself** (detector fit on the train trunks, val + test, defense off):

| Poisoned | Detector fires (p > 0.5) at the onset block | Mean p at the onset block |
|---|---|---|
| 8/8 | 100% | 0.87 |
| 4/8 | 89% | 0.76 |
| 2/8 | 42% | 0.38 |
| No attack | false alarm on 1.9% of blocks | |

  Over all blocks, test AUC: 8/8 0.92 (defense off) / 0.999 (defense on); 4/8 0.85 / 0.74; 2/8 0.71 / 0.70.
- **So switching on at the onset is possible** (gain +0.31 when the 30 defended blocks start at the onset, section 4).
- On the branch points the gain G is still hard to predict (test Spearman ~ 0), and a simple detector rule gains
  little there: only a handful of branch points fall exactly on an onset block. Whole live runs, where the
  controller decides at every block, are the real test.

(Correction, 2026-12-07: a first version of this analysis used the signals of block b-1 and concluded that an
attack is only visible when it is too late. That was wrong: block b's own signals come before W_b.)

## Conclusions

1. The data is complete, exact and clean.
2. Multi-Krum must be on **at** the onset: one block late and the backdoor is in; while the attack goes on it
   cannot remove it; after the attack ends it speeds up the fading (+0.10).
3. The signals see strong attacks at their first block (8/8: 100%, 4/8: 89%), with ~2% false alarms per block.
   So a controller that reacts at once can prevent the backdoor and leave the defense off otherwise.
4. Always on vs always off alone: always on wins only if more than 72% of runs are attacked.

## Next step: models A and B, live (as for Fashion-MNIST, xp8)

- `xp9/learn9.py`: A (GRU, direct gain) and B (Causal CPC outcome model), 3 seeds each, trained on the train
  branch points, best seed by val regret (A seed 1, B seed 1). Trained locally in 18 min.
  Offline test (576 branch points): value A 0.046, B 0.048; always flip 0.045; oracle 0.072.
- `xp9/live9.py`: the best seed of A and of B decides at every block of the 36 test setups; W_t = 1 iff
  G_hat_t > 0, every switch held 30 blocks. Kaggle stage `xp9_live` (models embedded in the script), 72 runs.
- Local check, B on one test setup (corner 8/8 short, attack 239-268): B switched on at block 239 exactly, attack
  success stayed ~0; score 0.645 vs always on 0.566, always off 0.420.
