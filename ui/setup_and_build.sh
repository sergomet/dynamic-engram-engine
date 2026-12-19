#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=platform_env.sh
source "${SCRIPT_DIR}/platform_env.sh"

echo "=== dynamic-engram-engine: Environment Check & Build (${DEE_OS}/${DEE_ARCH}) ==="

# 1. Check required CPU instruction sets
if [[ "${DEE_OS}" == "Darwin" ]]; then
  if [[ "${DEE_ARCH}" != "arm64" ]]; then
    echo "ERROR: Intel Macs are not supported (no AVX-VNNI); use Apple Silicon or Linux x86_64." >&2
    exit 1
  fi
  MISSING_FLAGS=()
  for feat in FEAT_DotProd FEAT_I8MM FEAT_FP16; do
    if [[ "$(sysctl -n "hw.optional.arm.${feat}" 2>/dev/null || echo 0)" != "1" ]]; then
      MISSING_FLAGS+=("${feat}")
    fi
  done
  CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Apple Silicon')"
  if [[ ${#MISSING_FLAGS[@]} -gt 0 ]]; then
    echo "WARNING: ${CHIP} is missing ${MISSING_FLAGS[*]} (developed for Apple M4; M2+ expected to work)." >&2
  else
    SME="$(sysctl -n hw.optional.arm.FEAT_SME2 2>/dev/null || echo 0)"
    echo "[OK] ${CHIP}: NEON + DotProd + I8MM + FP16$( [[ "${SME}" == "1" ]] && echo ' (+SME2)')."
    echo "[OK] Performance cores: $(dee_default_threads) (default --threads)."
  fi
elif [[ -r /proc/cpuinfo ]]; then
  CPU_FLAGS="$(grep -m1 '^flags' /proc/cpuinfo || true)"
  MISSING_FLAGS=()
  for flag in avx2 fma f16c avx_vnni; do
    if ! grep -qw "${flag}" <<< "${CPU_FLAGS}"; then
      MISSING_FLAGS+=("${flag}")
    fi
  done
  if [[ ${#MISSING_FLAGS[@]} -gt 0 ]]; then
    echo "WARNING: Your CPU is missing required flag(s): ${MISSING_FLAGS[*]}" >&2
    echo "This engine requires AVX2 + FMA3 + F16C + AVX-VNNI (e.g. Intel N95/N97/N100/N150/N200/N305, Intel 12th gen+, or AMD Zen 5+)." >&2
    echo "Continuing the build may fail or crash with SIGILL at runtime." >&2
    echo
  else
    echo "[OK] CPU supports AVX2, FMA3, F16C, and AVX-VNNI."
  fi
fi

# 2. Check RAM
TOTAL_MIB="$(dee_total_mib)"
if [[ ${TOTAL_MIB} -gt 0 ]]; then
  echo "[INFO] Detected RAM: ${TOTAL_MIB} MiB (16 GB recommended)."
  if [[ ${TOTAL_MIB} -lt 12000 ]]; then
    echo "WARNING: Less than 12 GB RAM detected. Lower --hot-experts (e.g. 64) when running." >&2
  fi
fi

# 3. Check compiler, CMake (and OpenMP on macOS)
if ! command -v cmake >/dev/null 2>&1 || (! command -v g++ >/dev/null 2>&1 && ! command -v clang++ >/dev/null 2>&1); then
  echo "ERROR: Missing CMake or C++20 compiler (g++ / clang++)." >&2
  echo "Install them first:" >&2
  echo "  macOS (Apple Silicon):        xcode-select --install && brew install cmake libomp" >&2
  echo "  Ubuntu / Debian / Linux Mint: sudo apt update && sudo apt install -y build-essential cmake" >&2
  echo "  Fedora:                       sudo dnf install -y gcc-c++ cmake" >&2
  echo "  Arch Linux:                   sudo pacman -S --needed base-devel cmake" >&2
  exit 1
fi
if [[ "${DEE_OS}" == "Darwin" ]]; then
  OMP_PREFIX="$(brew --prefix libomp 2>/dev/null || true)"
  if [[ -z "${OMP_PREFIX}" || ! -f "${OMP_PREFIX}/include/omp.h" ]]; then
    echo "ERROR: Apple Clang needs Homebrew's OpenMP runtime: brew install libomp" >&2
    exit 1
  fi
  echo "[OK] Found libomp: ${OMP_PREFIX}"
fi
echo "[OK] Found cmake and C++ compiler."

# 4. Configure, compile, and run smoke tests
JOBS="$(dee_cpu_count)"
echo
echo "Building with ${JOBS} job(s)..."
cmake -S "${ROOT_DIR}" -B "${ROOT_DIR}/build"
cmake --build "${ROOT_DIR}/build" -j"${JOBS}"

echo
echo "Running smoke + kernel parity tests (ctest)..."
ctest --test-dir "${ROOT_DIR}/build" --output-on-failure

echo
echo "=== Build & tests PASSED! ==="
echo "Next steps:"
echo "  1. Download unsloth/Qwen4-35B-A3B model files (see README.md)."
echo "  2. Build the one-time tiered v2 cache:  export MODEL_DIR=/path/to/Qwen4-35B-A3B && ./ui/build_cache.sh"
echo "  3. Start interactive chat:              ./ui/start_engram_cli.sh"
