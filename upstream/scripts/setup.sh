#!/usr/bin/env bash
set -euo pipefail

CPU_ONLY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu-only) CPU_ONLY=1 ;;
    --help|-h)
      echo "Usage: bash scripts/setup.sh [--cpu-only]"
      echo "--cpu-only keeps the existing main environment and lock; prepares ShopSimulator, index, patch and data audit."
      echo "Exit 2 after CPU_PREPARATION_COMPLETED means main training dependencies remain blocked."
      exit 0 ;;
    *) echo "Unknown setup argument: $1" >&2; exit 2 ;;
  esac
  shift
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SHOPSIM_ROOT="${ROOT}/environments/ShopSimulator"
SHOP_ENV_ROOT="${SHOPSIM_ROOT}/shop_env"
ENV_DIR="${SHOPSIM_ROOT}/.venv-shopsim"
COMPRESSED_PRODUCTS="${SHOP_ENV_ROOT}/data/fine_items_eval_train_all.json.gz"
PRODUCTS="${SHOP_ENV_ROOT}/data/items_eval_train.json"
EXPECTED_PRODUCT_SHA256="57b10950a0064d16c81535a1d764a75879a508d250dde8a2a1787c5e6045559f"
MAIN_PYTHON="${MAIN_PYTHON:-3.12}"
SHOPSIM_PYTHON="${SHOPSIM_PYTHON:-3.10}"

if [[ ! -f "${COMPRESSED_PRODUCTS}" ]]; then
  echo "Missing embedded product archive: ${COMPRESSED_PRODUCTS}" >&2
  exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required to create the isolated ShopSimulator environment" >&2
  exit 1
fi

cd "${ROOT}"
if [[ "${CPU_ONLY}" == 1 ]]; then
  if [[ ! -x "${ROOT}/.venv/bin/python" ]]; then
    echo "CPU preparation requires the existing project .venv/bin/python; no main environment will be created." >&2
    exit 1
  fi
  data_root="$(dirname "${ROOT}")"
  export UV_CACHE_DIR="${UV_CACHE_DIR:-${data_root}/cache/uv}"
  export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${data_root}/cache/uv-python}"
  export TMPDIR="${TMPDIR:-${data_root}/tmp}"
  export UV_CONCURRENT_DOWNLOADS=1 UV_CONCURRENT_BUILDS=1 UV_CONCURRENT_INSTALLS=1
  mkdir -p "${UV_CACHE_DIR}" "${UV_PYTHON_INSTALL_DIR}" "${TMPDIR}"
  mkdir -p "${ROOT}/outputs/audit"
  cpu_audit="$(mktemp -d "${ROOT}/outputs/audit/cpu-prepare-XXXXXXXX")"
  sha256sum pyproject.toml uv.lock > "${cpu_audit}/main-inputs.sha256"
  echo "CPU preparation audit: ${cpu_audit}"
  echo "Main environment sync is not part of this CPU preparation."
else
  uv sync --locked --python "${MAIN_PYTHON}" --extra sft --extra grpo
fi

if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
  uv venv --python "${SHOPSIM_PYTHON}" "${ENV_DIR}"
fi
uv pip install \
  --python "${ENV_DIR}/bin/python" \
  -r "${SHOP_ENV_ROOT}/requirements.txt"

if [[ ! -f "${PRODUCTS}" ]]; then
  temporary_products="${PRODUCTS}.preparing"
  trap 'rm -f "${temporary_products}"' EXIT
  gzip -cd "${COMPRESSED_PRODUCTS}" > "${temporary_products}"
  actual_sha256="$(sha256sum "${temporary_products}" | awk '{print $1}')"
  if [[ "${actual_sha256}" != "${EXPECTED_PRODUCT_SHA256}" ]]; then
    echo "Product data SHA-256 mismatch: ${actual_sha256}" >&2
    exit 1
  fi
  mv "${temporary_products}" "${PRODUCTS}"
  trap - EXIT
fi

actual_sha256="$(sha256sum "${PRODUCTS}" | awk '{print $1}')"
if [[ "${actual_sha256}" != "${EXPECTED_PRODUCT_SHA256}" ]]; then
  echo "Existing product data SHA-256 mismatch: ${actual_sha256}" >&2
  exit 1
fi

cd "${SHOP_ENV_ROOT}"
PYTHONPATH=. "${ENV_DIR}/bin/python" scripts/build_index.py

cd "${ROOT}"
"${ROOT}/.venv/bin/python" scripts/apply_verl_dynamic_sampling_patch.py

if [[ "${CPU_ONLY}" == 1 ]]; then
  "${ROOT}/.venv/bin/python" scripts/audit_reproduction_data.py \
    --grpo-train "${ROOT}/outputs/derived/grpo-no-sft-dev/train.parquet" \
    --output "${cpu_audit}/data-audit.json"
  sha256sum -c "${cpu_audit}/main-inputs.sha256"
  echo "CPU_PREPARATION_COMPLETED; GPU/model/training NOT_RUN."
fi
echo "Product SHA-256: ${actual_sha256}"
echo "Index: ${SHOP_ENV_ROOT}/search_engine/products.sqlite3"
if ! uv pip check --python "${ROOT}/.venv/bin/python"; then
  echo "TRAINING_DEPENDENCIES_BLOCKED; preserve the existing install and inspect the reported metadata conflicts." >&2
  exit 2
fi
echo "SETUP_STEPS_COMPLETED; GPU/model/training NOT_RUN."
