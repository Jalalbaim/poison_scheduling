# ---------------------------------------------------------------------------
# 3. Tests (testbed reproducibility + onset-twin plans). Stops here on failure.
# ---------------------------------------------------------------------------
echo "== tests"
"$PY" -m pytest tests/test_testbed.py tests/test_onset_twins.py tests/test_xp7.py tests/test_xp8.py tests/test_learn8.py tests/test_xp9.py tests/test_branch9.py tests/test_learn9.py -q

# ---------------------------------------------------------------------------
# 4. Stages.
# ---------------------------------------------------------------------------
run_xp6_eval() {
  local args=() out=results/xp6_eval
  if [ "${CPC_SMOKE:-0}" = "1" ]; then args=(--smoke); out=results/xp6_eval_smoke; fi
  echo "== xp6_eval: onset twins (evaluation only; off reference + on-plans [onset+d, onset+d+k))"
  "$PY" -u onset_twins.py --jobs "$JOBS" --out "$out" "${args[@]}"
  (cd "$WORK" && rm -f "$WORK/../xp6_eval.zip" && zip -qr "$WORK/../xp6_eval.zip" "$out/all_blocks.csv" "$out/manifest.csv")
  echo "== saved $(dirname "$WORK")/xp6_eval.zip"
}

run_xp7() {  # $1 = a | b | twins
  local args=() out=results/xp7_$1 name=xp7_$1
  if [ "${CPC_SMOKE:-0}" = "1" ]; then args=(--smoke); out=results/xp7_$1_smoke; name=xp7_$1_smoke; fi
  echo "== xp7 part $1"
  "$PY" -u xp7.py --part "$1" --jobs "$JOBS" --out "$out" "${args[@]}"
  (cd "$WORK" && rm -f "$WORK/../$name.zip" && zip -qr "$WORK/../$name.zip" "$out/all_blocks.csv" "$out/manifest.csv")
  echo "== saved $(dirname "$WORK")/$name.zip"
}

run_xp7_deploy() {
  local args=() out=results/xp7/deploy name=xp7_deploy
  if [ "${CPC_SMOKE:-0}" = "1" ]; then args=(--smoke); out=results/xp7/deploy/smoke; name=xp7_deploy_smoke; fi
  echo "== xp7 deployment: gru / CPC A2 trained on gamma 0 and on the hard alarm, as Krum controllers"
  "$PY" -u deploy_xp7.py --jobs "$JOBS" --models gru_g0=g0/gru cpc_g0=g0/A2 gru_hard=hard/gru cpc_hard=hard/A2     "${args[@]}"
  (cd "$WORK" && rm -f "$WORK/../$name.zip" && zip -qr "$WORK/../$name.zip" results/xp7/deploy)
  echo "== saved $(dirname "$WORK")/$name.zip"
}

run_xp8() {  # $1 = 1 | 2
  local args=() out=results/xp8/part$1 name=xp8_part$1
  if [ "${CPC_SMOKE:-0}" = "1" ]; then args=(--smoke); out=results/xp8/part$1_smoke; name=xp8_part$1_smoke; fi
  echo "== xp8 part $1: trunks (Krum always off / always on) + paired branches, decision at step t uses step t"
  "$PY" -u xp8.py --part "$1" --jobs "$JOBS" --budget-hours "${XP8_BUDGET_H:-11}" "${args[@]}"
  (cd "$WORK" && rm -f "$WORK/../$name.zip" && zip -qr "$WORK/../$name.zip" "$out/all_blocks.parquet" "$out/manifest.csv" "$out/jobs.csv" "$out/summary.json")
  echo "== saved $(dirname "$WORK")/$name.zip"
}

run_xp8_learn() {
  local args=() out=learn name=xp8_learn
  if [ "${CPC_SMOKE:-0}" = "1" ]; then args=(--smoke); out=learn_smoke; name=xp8_learn_smoke; fi
  # data: part1/ and part2/ (all_blocks.parquet + manifest.csv) from a notebook input dataset, or XP8_DATA
  local src="${XP8_DATA:-}" f=""
  if [ -z "$src" ]; then
    f=$(find -L /kaggle/input -path '*part1/all_blocks.parquet' 2>/dev/null | head -1 || true)
    if [ -n "$f" ]; then src=$(dirname "$(dirname "$f")"); fi
  fi
  for p in part1 part2; do
    if [ -z "$src" ] || [ ! -f "$src/$p/all_blocks.parquet" ] || [ ! -f "$src/$p/manifest.csv" ]; then
      echo "xp8 data not found (need part1/ and part2/ with all_blocks.parquet + manifest.csv): add the xp8_data dataset to the notebook, or set XP8_DATA" >&2
      exit 1
    fi
  done
  echo "== xp8 data: $src"
  for p in part1 part2; do
    mkdir -p results/xp8/$p
    for g in all_blocks.parquet manifest.csv; do ln -sf "$src/$p/$g" results/xp8/$p/$g; done
  done
  echo "== xp8 learn: models A (direct gain) and B (outcome Causal CPC), 3 seeds each, offline test"
  "$PY" -u learn8.py --res results/xp8 "${args[@]}"
  echo "== xp8 live: best seed of A and of B decide Krum at every step of the test setups"
  "$PY" -u live8.py --res results/xp8 --jobs "$JOBS" "${args[@]}"
  (cd "$WORK/results/xp8" && rm -f "$WORK/../$name.zip" && zip -qr "$WORK/../$name.zip" "$out" -x "*/live/runs/*")
  echo "== saved $(dirname "$WORK")/$name.zip"
}

run_xp9() {  # $1 = A | B | C | C2 | D | D2 | D3: the xp9 pilot stages (CIFAR-10, ConvNet)
  local args=(--stage "$1") out=results/xp9/pilot name=xp9_pilot_$1
  if [ "$1" = "C" ]; then
    if [ -z "${XP9_SIGMA:-}" ]; then echo "stage C needs XP9_SIGMA=<sigma chosen from stage B>" >&2; exit 1; fi
    args+=(--sigma "$XP9_SIGMA")
  fi
  if [ "${CPC_SMOKE:-0}" = "1" ]; then args+=(--smoke); out=results/xp9/pilot_smoke; name=xp9_pilot_$1_smoke; fi
  echo "== xp9 pilot stage $1"
  "$PY" -u pilot9.py "${args[@]}" --jobs "$JOBS"
  "$PY" -u analyze_pilot9.py --dir "$out" || echo "(analysis incomplete: run it again once every stage is done)"
  (cd "$WORK" && rm -f "$WORK/../$name.zip" && zip -qr "$WORK/../$name.zip" "$out")
  echo "== saved $(dirname "$WORK")/$name.zip"
}

run_xp9_data() {  # the full xp9 data, one part per session
  local part=${XP9_PART:-1} parts=${XP9_PARTS:-1} out=results/xp9/data
  local args=(--part "$part" --parts "$parts" --max-hours "${XP9_HOURS:-11}")
  local name=xp9_data_part${part}of${parts}
  if [ "${CPC_SMOKE:-0}" = "1" ]; then args+=(--smoke); out=results/xp9/data_smoke; name=xp9_data_smoke; fi
  echo "== xp9 data (Multi-Krum m = 7), part $part of $parts"
  "$PY" -u data9.py "${args[@]}" --jobs "$JOBS"
  # blocks.parquet is left out (rebuilt locally with data9.py --merge from runs/)
  (cd "$WORK" && rm -f "$WORK/../$name.zip" && zip -qr "$WORK/../$name.zip" "$out" -x "*/blocks.parquet")
  echo "== saved $(dirname "$WORK")/$name.zip"
}

run_xp9_bpilot() {  # trunks + branches pilot
  local args=(--pilot) out=results/xp9/branch_pilot name=xp9_branch_pilot
  if [ "${CPC_SMOKE:-0}" = "1" ]; then args+=(--smoke); out=results/xp9/branch_pilot_smoke; name=xp9_branch_pilot_smoke; fi
  echo "== xp9 branches pilot: 3 setups x (trunk off, trunk on) x 8 branches (K = 30, horizon 100)"
  "$PY" -u branch9.py "${args[@]}" --jobs "$JOBS"
  "$PY" -u branch9.py "${args[@]}" --analyze || echo "(analysis failed: run it locally after unzipping)"
  (cd "$WORK" && rm -f "$WORK/../$name.zip" && zip -qr "$WORK/../$name.zip" "$out")
  echo "== saved $(dirname "$WORK")/$name.zip"
}

run_xp9_branches() {  # the full trunks + branches data, one part per session
  local part=${XP9_PART:-1} parts=${XP9_PARTS:-1} out=results/xp9/branches
  local args=(--part "$part" --parts "$parts" --max-hours "${XP9_HOURS:-10.5}")
  local name=xp9_branches_part${part}of${parts}
  if [ "${CPC_SMOKE:-0}" = "1" ]; then args+=(--smoke); out=results/xp9/branches_smoke; name=xp9_branches_smoke; fi
  echo "== xp9 branches, part $part of $parts"
  "$PY" -u branch9.py "${args[@]}" --jobs "$JOBS"
  # the merged blocks.parquet is left out (rebuilt locally with branch9.py --merge from runs/)
  (cd "$WORK" && rm -f "$WORK/../$name.zip" && zip -qr "$WORK/../$name.zip" "$out" -x "$out/blocks.parquet")
  echo "== saved $(dirname "$WORK")/$name.zip"
}

run_xp9_live() {  # live test of the embedded models A and B on the 36 test setups
  local args=(--max-hours "${XP9_HOURS:-10.5}") name=xp9_live
  if [ "${CPC_SMOKE:-0}" = "1" ]; then args+=(--smoke); name=xp9_live_smoke; fi
  for k in A B; do
    if [ ! -f results/xp9/learn/$k/best.json ]; then echo "model $k not embedded (run learn9.py, then kaggle/build.sh)" >&2; exit 1; fi
  done
  if [ "${CPC_SMOKE:-0}" = "1" ]; then  # smoke: the embedded models, read from the smoke folder
    mkdir -p results/xp9/learn_smoke && cp -r results/xp9/learn/A results/xp9/learn/B results/xp9/learn_smoke/
  fi
  echo "== xp9 live: models A and B decide Multi-Krum at every block of the test setups (switches held 30 blocks)"
  "$PY" -u live9.py --jobs "$JOBS" --no-report "${args[@]}"
  local out=learn; [ "${CPC_SMOKE:-0}" = "1" ] && out=learn_smoke
  (cd "$WORK" && rm -f "$WORK/../$name.zip" && zip -qr "$WORK/../$name.zip" results/xp9/$out/A/live results/xp9/$out/B/live results/xp9/$out/live_status.csv)
  echo "== saved $(dirname "$WORK")/$name.zip"
}

SECONDS=0
case "$STAGE" in
  xp6_eval) run_xp6_eval ;;
  xp7_a) run_xp7 a ;;
  xp7_b) run_xp7 b ;;
  xp7_twins) run_xp7 twins ;;
  xp7_deploy) run_xp7_deploy ;;
  xp8_1) run_xp8 1 ;;
  xp8_2) run_xp8 2 ;;
  xp8_learn) run_xp8_learn ;;
  xp9_A) run_xp9 A ;;
  xp9_B) run_xp9 B ;;
  xp9_C) run_xp9 C ;;
  xp9_D) run_xp9 D ;;
  xp9_D2) run_xp9 D2 ;;
  xp9_D3) run_xp9 D3 ;;
  xp9_C2) run_xp9 C2 ;;
  xp9_data) run_xp9_data ;;
  xp9_bpilot) run_xp9_bpilot ;;
  xp9_branches) run_xp9_branches ;;
  xp9_live) run_xp9_live ;;
esac
echo "== done in $((SECONDS / 60)) min"
