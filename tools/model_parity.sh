#!/usr/bin/env bash
# ============================================================================
# Full-model parity + throughput check (docs/PORTING_APPLE_M4.md, Phase 0/4).
#
# Runs the same greedy (temp 0) prompts twice with one binary:
#   neon  : default build (native NEON kernels on arm64 / AVX2 on x86_64)
#   simde : DEE_FORCE_SIMDE=1 (arm64 only; original AVX2 kernels via SIMDe)
# and reports whether the generated text is identical, plus tok/s and RSS.
# On x86_64 run it with MODES=neon to record a reference transcript that can
# be diffed against the arm64 one (OUT_DIR/<mode>/<n>.txt).
#
#
# NOTE: with THREADS>1 the MoE expert jobs use schedule(dynamic) with per-thread
# float accumulators, so the summation order (and the greedy text) varies from
# run to run on every platform. For a strict NEON-vs-SIMDe text comparison use
# THREADS=1 and a fixed HOT_EXPERTS that fits in RAM (MEM-GUARD may lower it).
#
#   THREADS=1 HOT_EXPERTS=64 ./tools/model_parity.sh      # deterministic parity
#   MODEL_DIR=/path/to/Qwen4-35B-A3B ./tools/model_parity.sh
#   GEN=128 MODES="neon" EXTRA_ARGS="--sam-only" ./tools/model_parity.sh
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=../ui/platform_env.sh
source "${ROOT_DIR}/ui/platform_env.sh"

MODEL_DIR="${MODEL_DIR:-${HOME}/modele/Qwen4-35B-A3B}"
MODEL_GGUF="${MODEL_GGUF:-${MODEL_DIR}/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}"
ENGRAM_FILE="${ENGRAM_FILE:-${MODEL_DIR}/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file}"
CACHE_FILE="${CACHE_FILE:-${MODEL_GGUF}.tiered_v2.n100cache}"
CLI_BIN="${CLI_BIN:-${ROOT_DIR}/build/dynamic_engram_cli}"
THREADS="${THREADS:-$(dee_default_threads)}"
HOT_EXPERTS="${HOT_EXPERTS:-152}"
GEN="${GEN:-64}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/build/model_parity}"
if [[ -z "${MODES:-}" ]]; then
  if [[ "${DEE_ARCH}" == "arm64" || "${DEE_ARCH}" == "aarch64" ]]; then MODES="neon simde"; else MODES="neon"; fi
fi
# Pure autoregressive by default: no speculation, so both paths do identical work.
read -r -a EXTRA <<< "${EXTRA_ARGS:---no-mtp --no-suffix}"

PROMPTS=(
  "What is the capital of Australia? Answer in one sentence."
  "Explain in three sentences why the sky is blue."
  "Write a C function that returns the n-th Fibonacci number iteratively."
  "Compute 17 * 23 and show the steps."
  "Jaka jest stolica Polski? Odpowiedz jednym zdaniem."
  "Care este cel mai lung fluviu din Europa? Răspunde pe scurt."
  "List four prime numbers greater than 100."
  "Translate to German: The weather is nice today and we are going to the park."
)

for req in "${CLI_BIN}" "${MODEL_GGUF}" "${ENGRAM_FILE}" "${CACHE_FILE}"; do
  [[ -e "${req}" ]] || { echo "ERROR: missing ${req} (build first / run ./ui/build_cache.sh)" >&2; exit 1; }
done

export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
mkdir -p "${OUT_DIR}"
echo "model_parity: ${DEE_OS}/${DEE_ARCH} threads=${THREADS} hot=${HOT_EXPERTS} gen=${GEN} modes=[${MODES}] extra=[${EXTRA[*]}]"
echo "output: ${OUT_DIR}"

for mode in ${MODES}; do
  mkdir -p "${OUT_DIR}/${mode}"
  for i in "${!PROMPTS[@]}"; do
    raw="${OUT_DIR}/${mode}/${i}.raw"
    if [[ "${mode}" == "simde" ]]; then force=1; else force=0; fi
    DEE_FORCE_SIMDE="${force}" "${CLI_BIN}" "${MODEL_GGUF}" \
      --engram "${ENGRAM_FILE}" --cache "${CACHE_FILE}" \
      --threads "${THREADS}" --hot-experts "${HOT_EXPERTS}" --moe-top-p 1.00 \
      --no-think --temp 0 --repeat-penalty 1.0 --gen "${GEN}" \
      "${EXTRA[@]}" --prompt "${PROMPTS[$i]}" > "${raw}" 2> "${OUT_DIR}/${mode}/${i}.err" || {
        echo "  [${mode}] prompt #${i}: CLI FAILED (see ${OUT_DIR}/${mode}/${i}.err)"; continue; }
    # Generated text = lines between the OUTPUT START/END markers, minus the stats line.
    awk '/^--- OUTPUT END ---/{f=0} f && !/^\[[0-9.]* tok\/s/{print} /^--- OUTPUT START ---/{f=1}' "${raw}" > "${OUT_DIR}/${mode}/${i}.txt" || true
    stats="$(grep -o '^\[[0-9.]* tok/s.*VmRSS [0-9]* MiB\]' "${raw}" | tail -1 || true)"
    tps="$(sed -E 's/^\[([0-9.]+) tok\/s.*/\1/' <<< "${stats}")"
    rss="$(sed -E 's/.*VmRSS ([0-9]+) MiB\]/\1/' <<< "${stats}")"
    printf '  [%-5s] #%d  %6s tok/s  RSS %6s MiB  | %s\n' "${mode}" "${i}" "${tps:-?}" "${rss:-?}" \
      "$(tr '\n' ' ' < "${OUT_DIR}/${mode}/${i}.txt" | cut -c1-70)"
  done
done

if [[ " ${MODES} " == *" neon "* && " ${MODES} " == *" simde "* ]]; then
  same=0; total=0
  for i in "${!PROMPTS[@]}"; do
    total=$((total + 1))
    if cmp -s "${OUT_DIR}/neon/${i}.txt" "${OUT_DIR}/simde/${i}.txt"; then
      same=$((same + 1))
    else
      echo "  DIFF prompt #${i}:"; { diff "${OUT_DIR}/simde/${i}.txt" "${OUT_DIR}/neon/${i}.txt" || true; } | head -6 | sed 's/^/    /'
    fi
  done
  echo "parity: ${same}/${total} prompts produce identical text (NEON vs SIMDe oracle)"
  [[ ${same} -eq ${total} ]] || exit 2
fi
