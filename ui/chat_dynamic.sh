#!/usr/bin/env bash
set -euo pipefail

export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
export GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-0}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-false}"
export OMP_PLACES="${OMP_PLACES:-cores}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=platform_env.sh
source "${SCRIPT_DIR}/platform_env.sh"
THREADS="${THREADS:-$(dee_default_threads)}"
# Linux/N100: 152 hot experts/layer keeps 0 MiB swap on 16 GB. macOS: ask for
# all 256 and let the CLI's [MEM-GUARD] cap it to the available unified memory.
if [[ "${DEE_OS}" == "Darwin" ]]; then
  HOT_EXPERTS="${HOT_EXPERTS:-256}"
else
  HOT_EXPERTS="${HOT_EXPERTS:-152}"
fi

has_think_opt=0
has_temp=0
has_rp=0
has_pres=0
for arg in "$@"; do
  case "${arg}" in
    --think-budget) has_think_opt=1 ;;
    --temp) has_temp=1 ;;
    --repeat-penalty) has_rp=1 ;;
    --presence-penalty) has_pres=1 ;;
  esac
done

SAMPLING_ARGS=()
if [[ ${has_think_opt} -eq 1 ]]; then
  [[ ${has_temp} -eq 0 ]] && SAMPLING_ARGS+=(--temp 0.45)
  [[ ${has_rp} -eq 0 ]]   && SAMPLING_ARGS+=(--repeat-penalty 1.05)
  [[ ${has_pres} -eq 0 ]] && SAMPLING_ARGS+=(--presence-penalty 0.0)
else
  SAMPLING_ARGS+=(--no-think)
  [[ ${has_temp} -eq 0 ]] && SAMPLING_ARGS+=(--temp 0.25)
  [[ ${has_rp} -eq 0 ]]   && SAMPLING_ARGS+=(--repeat-penalty 1.05)
  [[ ${has_pres} -eq 0 ]] && SAMPLING_ARGS+=(--presence-penalty 0.0)
fi

MODEL_DIR="${MODEL_DIR:-${HOME}/modele/Qwen4-35B-A3B}"
MODEL_GGUF="${MODEL_GGUF:-${MODEL_DIR}/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}"
ENGRAM_FILE="${ENGRAM_FILE:-${MODEL_DIR}/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file}"
CACHE_FILE="${CACHE_FILE:-${MODEL_GGUF}.tiered_v2.n100cache}"
CLI_BIN="${ROOT_DIR}/build/dynamic_engram_cli"

if [[ ! -x "${CLI_BIN}" ]]; then
  echo "Error: ${CLI_BIN} not found. Run ./ui/setup_and_build.sh first." >&2
  exit 1
fi
for req in "${MODEL_GGUF}" "${ENGRAM_FILE}"; do
  if [[ ! -f "${req}" ]]; then
    echo "Error: missing required model file: ${req}" >&2
    echo "Set MODEL_DIR=/path/to/Qwen4-35B-A3B, or override MODEL_GGUF / ENGRAM_FILE / CACHE_FILE." >&2
    exit 1
  fi
done
if [[ ! -f "${CACHE_FILE}" ]]; then
  echo "Error: missing tiered v2 cache file: ${CACHE_FILE}" >&2
  echo "Build it once with: ./ui/build_cache.sh" >&2
  exit 1
fi

exec "${CLI_BIN}" \
  "${MODEL_GGUF}" \
  --engram "${ENGRAM_FILE}" \
  --cache "${CACHE_FILE}" \
  --threads "${THREADS}" \
  --sam-only \
  --hot-experts "${HOT_EXPERTS}" \
  --max-seq 16384 \
  --moe-top-p 1.00 \
  --gen 2048 \
  --system "You are a helpful, concise assistant. Reply directly in the same language as the user. Output only the final answer; never write internal reasoning, planning, or meta-commentary." \
  "${SAMPLING_ARGS[@]}" \
  "$@"
