#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${1:-Qwen/Qwen3.5-2B}"
if [[ "$MODEL" == "--help" ]]; then
  echo 'Usage: serve_model.sh [LOCAL_MODEL] [--dry-run]'
  echo 'Settings: LLM_MAX_MODEL_LEN, LLM_GPU_MEMORY_UTILIZATION, LLM_MAX_NUM_SEQS, LLM_ENFORCE_EAGER, LLM_PORT'
  exit 0
fi
DRY_RUN=0
if [[ "$MODEL" == "--dry-run" ]]; then
  DRY_RUN=1
  MODEL="Qwen/Qwen3.5-2B"
elif [[ "${2:-}" == "--dry-run" ]]; then
  DRY_RUN=1
elif [[ $# -gt 1 ]]; then
  echo 'Unknown argument; use --help' >&2
  exit 2
fi
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-shopping-agent}"
LLM_PORT="${LLM_PORT:-8000}"
MAX_LEN="${LLM_MAX_MODEL_LEN:-24576}"
MEMORY="${LLM_GPU_MEMORY_UTILIZATION:-0.9}"
[[ "$MAX_LEN" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid LLM_MAX_MODEL_LEN' >&2; exit 2; }
[[ "$LLM_PORT" =~ ^[1-9][0-9]*$ && "$LLM_PORT" -le 65535 ]] || { echo 'Invalid LLM_PORT' >&2; exit 2; }
[[ "$MEMORY" =~ ^(0\.[0-9]*[1-9][0-9]*|1(\.0+)?)$ ]] || { echo 'Memory utilization must be in (0,1]' >&2; exit 2; }
COMMAND=("$ROOT/.venv/bin/vllm" serve "$MODEL"
  --served-model-name "$SERVED_MODEL_NAME" --host 127.0.0.1 --port "$LLM_PORT"
  --max-model-len "$MAX_LEN" --gpu-memory-utilization "$MEMORY"
  --enable-auto-tool-choice --tool-call-parser qwen3_coder)
if [[ -n "${LLM_MAX_NUM_SEQS:-}" ]]; then
  [[ "$LLM_MAX_NUM_SEQS" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid LLM_MAX_NUM_SEQS' >&2; exit 2; }
  COMMAND+=(--max-num-seqs "$LLM_MAX_NUM_SEQS")
fi
case "${LLM_ENFORCE_EAGER:-0}" in
  1) COMMAND+=(--enforce-eager) ;;
  0) ;;
  *) echo 'LLM_ENFORCE_EAGER must be 0 or 1' >&2; exit 2 ;;
esac
if [[ "$DRY_RUN" == 1 ]]; then
  printf '%q ' "${COMMAND[@]}"
  printf '\n'
  exit 0
fi

if [[ ! -x "$ROOT/.venv/bin/vllm" ]]; then
  echo "vLLM is not installed. Run: bash scripts/setup.sh" >&2
  exit 1
fi

exec "${COMMAND[@]}"
