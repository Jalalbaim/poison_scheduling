#!/usr/bin/env bash
# =============================================================================
# CPC_DP — self-contained Kaggle runner (testbed from GRU_mnist, unchanged; CPC_DP scripts).
#
# Usage, in a Kaggle notebook (Accelerator: GPU T4, Internet: ON):
#     !bash run_kaggle_cpc.sh xp6_eval   # evaluation-only onset twins of xp6: 555 runs (53 attacked test seeds x 7,
#                                        #   16 no-attack test seeds x 4, 40 held-out seeds x 3) -> xp6_eval.zip (~6 h)
#     !bash run_kaggle_cpc.sh xp7_a      # xp7 main runs, gamma 0 and 2: 400 runs -> xp7_a.zip (~4 h)
#     !bash run_kaggle_cpc.sh xp7_b      # xp7 main runs, gamma 8 and hard alarm: 400 runs -> xp7_b.zip (~4 h)
#     !bash run_kaggle_cpc.sh xp7_twins  # xp7 onset twins, val + test setups: 264 runs -> xp7_twins.zip (~3 h)
#   The three xp7 stages are independent: run them in parallel sessions or one after another.
#     !bash run_kaggle_cpc.sh xp7_deploy # deployment of 4 trained models (embedded) as Krum controllers:
#                                        #   9 environments x 3 seeds x 9 policies, 225 runs -> xp7_deploy.zip (~2.5-3 h)
#     !bash run_kaggle_cpc.sh xp8_1      # xp8 session 1: 132 setups x (Krum off, Krum on) trunks + 996 paired
#                                        #   branches (save / resume) -> xp8_part1.zip (~9.5 h; stops new jobs at 11 h)
#     !bash run_kaggle_cpc.sh xp8_2      # xp8 session 2: the other 132 setups -> xp8_part2.zip (~9.5 h)
#   The two xp8 sessions are independent: run them in parallel or one after another.
#     !bash run_kaggle_cpc.sh xp8_learn  # train model A (direct gain GRU) and model B (outcome Causal CPC), 3 seeds
#                                        #   each, offline test on the test branch points, then live test of the best
#                                        #   seed of each on the 44 test setups (+ plots) -> xp8_learn.zip (~3 h)
#                                        #   NEEDS the xp8 data as a notebook input: upload xp8_data.zip (part1/,
#                                        #   part2/) as a Kaggle dataset and add it (or set XP8_DATA=/path)
#     !bash run_kaggle_cpc.sh xp9_A      # xp9 pilot (CIFAR-10, ConvNet), stage A: p = 0, recipe / implant time /
#                                        #   signals, 8 runs -> xp9_pilot_A.zip
#     !bash run_kaggle_cpc.sh xp9_B      # xp9 pilot stage B: p = 1, sigma grid, 20 runs -> xp9_pilot_B.zip
#     XP9_SIGMA=0.03 bash run_kaggle_cpc.sh xp9_C   # xp9 pilot stage C: chosen sigma, p in {0.1..0.5}, 32 runs
#     !bash run_kaggle_cpc.sh xp9_D      # xp9 pilot 2: weaker backdoors (clip + noise) and Krum, 17 runs
#                                        #   -> xp9_pilot_D.zip (unzip into results/xp9/pilot, then merge + analyse)
#     !bash run_kaggle_cpc.sh xp9_D2     # xp9 pilot 2 again: the 12 clip + noise runs + Multi-Krum, 17 runs
#                                        #   -> xp9_pilot_D2.zip (unzip into results/xp9/pilot, then merge + analyse)
#     !bash run_kaggle_cpc.sh xp9_D3     # xp9 pilot 3: heavy poisoning (off / Multi-Krum m = 7 / m = 13), m = 13 on
#                                        #   none and strong, recovery after switch-off, 19 runs -> xp9_pilot_D3.zip
#     !bash run_kaggle_cpc.sh xp9_C2     # xp9 pilot: random rule with Multi-Krum m = 7, p in {0.1..0.5}, 12 runs
#                                        #   -> xp9_pilot_C2.zip (unzip into results/xp9/pilot, then merge + analyse)
#     !bash run_kaggle_cpc.sh xp9_bpilot # xp9 trunks + branches pilot (Multi-Krum m = 7, K = 30, horizon 100): 3 setups,
#                                        #   6 jobs, 48 branches (~1 h) -> xp9_branch_pilot.zip (unzip into CPC_DP/)
#     !XP9_PART=1 XP9_PARTS=7 bash run_kaggle_cpc.sh xp9_branches
#                                        # xp9 full trunks + branches: 144 setups, 288 jobs, 2,304 branches, split in
#                                        #   XP9_PARTS sessions (round robin) -> xp9_branches_part<k>of<N>.zip (~8.5 h each
#                                        #   with 7 parts). Stops launching jobs after XP9_HOURS (default 10.5).
#     !bash run_kaggle_cpc.sh xp9_live   # xp9 live test: the trained models A and B (embedded, from learn9.py) decide
#                                        #   Multi-Krum at every block of the 36 test setups (each switch held 30 blocks):
#                                        #   72 runs (~4.5 h) -> xp9_live.zip (unzip into CPC_DP/, then
#                                        #   python xp9/live9.py --report-only for the comparison with the trunks)
#   Run the three xp9 stages in the same session (same WORK): each re-merges every finished run, so the report
#   of the last stage covers all of them. See notes/05_xp9_setup.md.
#     XP9_PART=1 XP9_PARTS=6 bash run_kaggle_cpc.sh xp9_data
#                                        # xp9 full data (Multi-Krum m = 7): 720 logged runs + 132 ground-truth runs, split in XP9_PARTS
#                                        #   sessions (round robin); this session runs part XP9_PART
#                                        #   -> xp9_data_part<k>.zip. Stops launching runs after XP9_HOURS.
#
# Same WORK and venv as GRU_mnist's run_kaggle.sh: both scripts can run in one notebook (e.g. xp6 then xp6_eval
# in two sessions, or this one alone). Never feed xp6_eval runs to training or model selection: they are placed
# relative to the true attack window.
#
# Optional environment variables:
#     JOBS=4          parallel runs (default: number of CPUs)
#     WORK=/path      output folder (default: /kaggle/working/testbed)
#     CPC_SMOKE=1     tiny version (a few runs of 30 blocks; xp8: 6 setups of 40 steps): checks the pipeline end to end
#     XP8_BUDGET_H=11 xp8: hours after which no new job starts (finished jobs are always zipped)
#     XP8_DATA=/path  xp8_learn: folder holding part1/ and part2/ (default: searched in /kaggle/input)
#     XP9_SIGMA=0.03  xp9_C: the clip + noise sigma (old pilot stage)
#     XP9_PART=1 XP9_PARTS=4   xp9_data: which part this session runs, out of how many (default 1 of 1)
#     XP9_HOURS=11    xp9_data: hours after which no new run starts (finished runs are always zipped)
#
# Re-running a stage skips runs that already finished with the same config (same session).
# Generated by kaggle/build.sh from the project sources — do not edit by hand.
# =============================================================================
set -euo pipefail

STAGE="${1:-xp6_eval}"
case "$STAGE" in xp6_eval|xp7_a|xp7_b|xp7_twins|xp7_deploy|xp8_1|xp8_2|xp8_learn|xp9_A|xp9_B|xp9_C|xp9_D|xp9_D2|xp9_D3|xp9_C2|xp9_data|xp9_bpilot|xp9_branches|xp9_live) ;; *) echo "usage: $0 [xp6_eval|xp7_a|xp7_b|xp7_twins|xp7_deploy|xp8_1|xp8_2|xp8_learn|xp9_A|xp9_B|xp9_C|xp9_D|xp9_D2|xp9_D3|xp9_C2|xp9_data|xp9_bpilot|xp9_branches|xp9_live]"; exit 2;; esac
if [ -d /kaggle/working ]; then DEFAULT_WORK=/kaggle/working/testbed; else DEFAULT_WORK="$PWD/testbed"; fi
WORK="${WORK:-$DEFAULT_WORK}"
JOBS="${JOBS:-$(nproc)}"
VENV="$WORK/.venv"
export MPLBACKEND=Agg
PY="$VENV/bin/python"

echo "== stage=$STAGE  work=$WORK  jobs=$JOBS"
mkdir -p "$WORK"
cd "$WORK"

# ---------------------------------------------------------------------------
# 1. Environment: Python 3.12 venv with the exact versions used locally (as GRU_mnist/kaggle/header.sh).
# ---------------------------------------------------------------------------
if [ ! -x "$PY" ]; then
  echo "== creating Python 3.12 environment"
  pip install -q uv
  uv venv --python 3.12 "$VENV"
  uv pip install --python "$PY" torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
  uv pip install --python "$PY" krum==0.10.0 pandas pyarrow matplotlib scikit-learn pytest
fi
"$PY" - <<'PYCHECK'
import torch, krum
print(f"python ok | torch {torch.__version__} | krum {krum.__version__} | cuda {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU visible: set Accelerator to 'GPU T4' in the notebook settings.")
x = torch.randn(256, 256, device="cuda"); (x @ x).sum().item()   # fails fast on an unsupported GPU
print("gpu:", torch.cuda.get_device_name(0))
PYCHECK

# ---------------------------------------------------------------------------
# 2. Source (embedded): GRU_mnist testbed + CPC_DP scripts, flat in $WORK.
# ---------------------------------------------------------------------------
echo "== writing source"
mkdir -p poison_testbed tests cpc
