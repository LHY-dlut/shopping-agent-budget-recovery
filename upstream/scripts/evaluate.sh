#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LABEL="${1:-base}"
MODEL_LABEL="$LABEL"
case "$MODEL_LABEL" in
  baseline) MODEL_LABEL=base ;;
  grpo) MODEL_LABEL=sft_grpo ;;
  base|sft|sft_grpo|sft_grpo_reward|sft_grpo_dr|sft_grpo_reward_dr) ;;
  *) printf '%s\n' 'Use base, sft, sft_grpo, sft_grpo_reward, sft_grpo_dr or sft_grpo_reward_dr.' >&2; exit 2 ;;
esac
: "${MODEL_REVISION:?Set MODEL_REVISION to the actual pinned 40-hex base revision}"
TASK_MANIFEST="${EVAL_TASK_MANIFEST:-$ROOT/data/development/tasks.jsonl}"
OUTPUT_DIR="${EVAL_OUTPUT_DIR:-$ROOT/outputs/evaluation/$LABEL}"
SHOPSIM_BASE_URL="${SHOPSIM_BASE_URL:-http://127.0.0.1:5700}"
LLM_BASE_URL="${LLM_BASE_URL:-http://127.0.0.1:8000/v1}"
LLM_API_KEY="${LLM_API_KEY:-EMPTY}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-shopping-agent}"

mkdir -p "$OUTPUT_DIR"
cd "$ROOT"
"$ROOT/.venv/bin/python" scripts/evaluate_shop_benchmark.py \
  --benchmark "$TASK_MANIFEST" \
  --output "$OUTPUT_DIR/trajectories.jsonl" \
  --summary "$OUTPUT_DIR/summary.json" \
  --base-url "$SHOPSIM_BASE_URL" \
  --model "$SERVED_MODEL_NAME" \
  --model-revision "$MODEL_REVISION" \
  --llm-base-url "$LLM_BASE_URL" \
  --api-key "$LLM_API_KEY"

"$ROOT/.venv/bin/python" scripts/aggregate_offline.py \
  --tasks "$TASK_MANIFEST" --run "$MODEL_LABEL=$OUTPUT_DIR/trajectories.jsonl" \
  --output-dir "$OUTPUT_DIR/aggregate"
