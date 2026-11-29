#!/usr/bin/env bash
# GPU session 01 orchestrator: S0 env -> S1 diagnostic (C) -> S2 SFT smoke (D) -> S3 memory
# ladder -> S4 collect + stop. One step per flag, or `all` to run the fixed order.
#
# Usage:  bash scripts/gpu_session_01.sh [all|s0|s1|s2|s3|s4]
# Design: every long command has its own `timeout`; every step writes a status row; a failed
# step is recorded and the run continues (except a CUDA/driver-level failure, which skips to
# S4). Nothing is installed, no config or weight is modified, and 100 minutes after S0 the
# script refuses to start another step and goes to S4. The instance is NOT powered off here:
# shut it down in the AutoDL console afterwards.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
STEP="${1:-all}"
OVERALL_LIMIT=6000   # 100 minutes
RUN_ID="${RUN_ID:-gpu01-$(date -u +%Y%m%dT%H%M%SZ)}"
OUT="$ROOT/outputs/diagnostics/$RUN_ID"
STATUS="$OUT/steps.tsv"
BUNDLE="$ROOT/outputs/audit/$RUN_ID.tar.gz"
START=$(date +%s)

MODEL_DIR="$(cat outputs/audit/stage-b/model-path.txt 2>/dev/null || true)"
MODEL_REVISION="$(cat outputs/audit/stage-b/model-revision.txt 2>/dev/null || true)"
SAMPLES="$ROOT/outputs/diagnostics/ladder_samples.jsonl"
GUARD_DIR="$ROOT/tools/cv2guard"

export HF_HOME=/root/autodl-tmp/cache/huggingface
export HF_HUB_CACHE="$HF_HOME/hub"
export TMPDIR=/root/autodl-tmp/tmp
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUTF8=1
export PYTHONPATH="$GUARD_DIR:$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CV2_GUARD="${CV2_GUARD:-1}"

mkdir -p "$OUT"
export CV2_GUARD_LOG="$OUT/cv2_guard.log"

record() { printf '%s\t%s\t%s\t%s\n' "$(date -u +%H:%M:%S)" "$1" "$2" "$3" >> "$STATUS"; }
elapsed() { echo $(( $(date +%s) - START )); }
allowed() {
  local now; now=$(elapsed)
  if [ "$now" -ge "$OVERALL_LIMIT" ]; then
    echo "[gpu_session] ${OVERALL_LIMIT}s budget reached before $1; skipping to S4" >&2
    return 1
  fi
  return 0
}
cuda_ok() {
  .venv/bin/python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1
}

step_s0() {
  allowed s0 || return 1
  echo "== S0 environment ==" | tee "$OUT/S0.log"
  {
    echo "run_id=$RUN_ID"
    echo "model_dir=$MODEL_DIR"
    echo "model_revision=$MODEL_REVISION"
    echo "cv2_guard=$CV2_GUARD"
    echo "python=$($ROOT/.venv/bin/python --version 2>&1)"
    echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    df -h /root/autodl-tmp
    free -g
    nvidia-smi
  } >> "$OUT/S0.log" 2>&1
  if [ ! -d "$MODEL_DIR" ]; then record s0 FAILED "model dir missing"; return 1; fi
  if [ ! -f "$GUARD_DIR/sitecustomize.py" ]; then record s0 FAILED "cv2 guard missing"; return 1; fi
  if ! cuda_ok; then record s0 FAILED "torch.cuda unavailable"; echo "CUDA unavailable" >&2; return 1; fi
  .venv/bin/python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))" \
    >> "$OUT/S0.log" 2>&1
  sha256sum "$GUARD_DIR/sitecustomize.py" scripts/memory_ladder.py scripts/export_ladder_samples.py \
    scripts/check_diagnostic_prompt.py "$SAMPLES" > "$OUT/tool-sha256.txt" 2>&1 || true
  stat -c '%s %n' "$MODEL_DIR/model.safetensors-00001-of-00001.safetensors" > "$OUT/weight-size.txt" 2>&1 || true
  nohup nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 5 \
    > "$OUT/gpu_samples.csv" 2>&1 &
  echo $! > "$OUT/sampler.pid"
  record s0 OK "gpu_sampler_pid=$(cat "$OUT/sampler.pid")"
  return 0
}

step_s1() {
  allowed s1 || return 1
  echo "== S1 C: bounded diagnostic ==" | tee "$OUT/C.log"
  timeout 1500 .venv/bin/python scripts/diagnose_model.py \
    --model "$MODEL_DIR" --model-revision "$MODEL_REVISION" \
    --max-model-len 2048 --gpu-memory-utilization 0.3 --max-new-tokens 128 \
    --timeout-seconds 900 --startup-timeout 600 \
    --output-root "$ROOT/outputs/diagnostics/model" >> "$OUT/C.log" 2>&1
  local rc=$?
  .venv/bin/python scripts/service_control.py model stop >/dev/null 2>&1 || true
  if [ "$rc" -ne 0 ] && grep -q "blocked by cv2 guard" "$OUT/C.log" 2>/dev/null; then
    echo "== S1 retry without cv2 guard ==" >> "$OUT/C.log"
    CV2_GUARD=0 timeout 1500 .venv/bin/python scripts/diagnose_model.py \
      --model "$MODEL_DIR" --model-revision "$MODEL_REVISION" \
      --max-model-len 2048 --gpu-memory-utilization 0.3 --max-new-tokens 128 \
      --timeout-seconds 900 --startup-timeout 600 \
      --output-root "$ROOT/outputs/diagnostics/model-noguard" >> "$OUT/C-noguard.log" 2>&1
    rc=$?
    .venv/bin/python scripts/service_control.py model stop >/dev/null 2>&1 || true
  fi
  if [ "$rc" -eq 0 ]; then record s1 OK "diagnose"; else record s1 FAILED "exit=$rc"; fi
  return 0
}

step_s2() {
  allowed s2 || return 1
  echo "== S2 D: SFT smoke max_length=4608 accum=1 ==" | tee "$OUT/D.log"
  local out_root="$ROOT/outputs/smoke/sft-$RUN_ID"
  timeout 1200 .venv/bin/python scripts/run_sft_curriculum.py \
    --base-model "$MODEL_DIR" --base-revision "$MODEL_REVISION" \
    --smoke --max-length 4608 --smoke-train-count 2 --timeout-seconds 900 \
    --output-root "$out_root" >> "$OUT/D.log" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ] && grep -q "blocked by cv2 guard" "$OUT/D.log" 2>/dev/null; then
    echo "== S2 retry without cv2 guard ==" >> "$OUT/D.log"
    CV2_GUARD=0 timeout 1200 .venv/bin/python scripts/run_sft_curriculum.py \
      --base-model "$MODEL_DIR" --base-revision "$MODEL_REVISION" \
      --smoke --max-length 4608 --smoke-train-count 2 --timeout-seconds 900 \
      --output-root "$ROOT/outputs/smoke/sft-$RUN_ID-noguard" >> "$OUT/D-noguard.log" 2>&1
    rc=$?
  fi
  if [ "$rc" -eq 0 ]; then record s2 OK "sft_smoke"; else record s2 FAILED "exit=$rc"; fi
  return 0
}

step_s3() {
  allowed s3 || return 1
  if [ ! -f "$SAMPLES" ]; then record s3 SKIPPED "ladder samples missing"; return 0; fi
  echo "== S3 memory ladder ==" | tee "$OUT/ladder.log"
  timeout 2100 .venv/bin/python scripts/memory_ladder.py \
    --model-dir "$MODEL_DIR" --samples "$SAMPLES" \
    --lora-targets auto --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
    --dtype bf16 --attn-impl sdpa \
    --modes selected,hf_full,logprob_fused,logprob_full \
    --output-dir "$OUT/ladder" >> "$OUT/ladder.log" 2>&1
  local rc=$?
  if [ "$rc" -ne 0 ] && grep -q "blocked by cv2 guard" "$OUT/ladder.log" 2>/dev/null; then
    echo "== S3 retry without cv2 guard ==" >> "$OUT/ladder.log"
    CV2_GUARD=0 timeout 2100 .venv/bin/python scripts/memory_ladder.py \
      --model-dir "$MODEL_DIR" --samples "$SAMPLES" \
      --lora-targets auto --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
      --dtype bf16 --attn-impl sdpa \
      --modes selected,hf_full,logprob_fused,logprob_full \
      --output-dir "$OUT/ladder-noguard" >> "$OUT/ladder-noguard.log" 2>&1
    rc=$?
  fi
  if [ "$rc" -eq 0 ]; then record s3 OK "ladder"; else record s3 FAILED "exit=$rc"; fi
  return 0
}

step_s4() {
  echo "== S4 collect evidence ==" | tee "$OUT/S4.log"
  [ -f "$OUT/sampler.pid" ] && kill "$(cat "$OUT/sampler.pid")" 2>/dev/null || true
  .venv/bin/python scripts/service_control.py model stop >/dev/null 2>&1 || true
  {
    echo "finished_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "elapsed_seconds=$(elapsed)"
    echo "--- steps ---"
    cat "$STATUS" 2>/dev/null || true
    echo "--- model service lease ---"
    .venv/bin/python scripts/service_control.py model status 2>/dev/null || echo "no lease"
  } >> "$OUT/S4.log" 2>&1
  tar czf "$BUNDLE" --ignore-failed-read -C "$ROOT" \
    "outputs/diagnostics/$RUN_ID" \
    "outputs/smoke/sft-$RUN_ID" \
    "outputs/smoke/sft-$RUN_ID-noguard" \
    "outputs/diagnostics/model-noguard" \
    "outputs/runs" 2>> "$OUT/S4.log" || true
  if [ -f "$BUNDLE" ]; then sha256sum "$BUNDLE" > "$BUNDLE.sha256"; cat "$BUNDLE.sha256"; fi
  record s4 INFO "bundle=${BUNDLE} elapsed=$(elapsed)"
  echo
  echo "MANUAL STEP REQUIRED: shut the instance down in the AutoDL console and confirm 已关机."
  echo "SSH exit / closing the browser does not power off the instance."
  return 0
}

case "$STEP" in
  all)
    step_s0
    cuda_ok || { record all ABORTED "cuda_unavailable"; step_s4; exit 1; }
    step_s1
    step_s2
    step_s3
    step_s4
    ;;
  s0) step_s0 ;;
  s1) step_s1 ;;
  s2) step_s2 ;;
  s3) step_s3 ;;
  s4) step_s4 ;;
  *) echo "usage: bash scripts/gpu_session_01.sh [all|s0|s1|s2|s3|s4]" >&2; exit 2 ;;
esac

echo "--- status (steps.tsv) ---"
cat "$STATUS" 2>/dev/null || true
exit 0
