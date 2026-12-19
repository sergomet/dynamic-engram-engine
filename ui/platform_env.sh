#!/usr/bin/env bash
# Portable host queries shared by the ui/ scripts (Linux + macOS).
# Source it:  source "$(dirname "${BASH_SOURCE[0]}")/platform_env.sh"

DEE_OS="$(uname -s)"     # Linux | Darwin
DEE_ARCH="$(uname -m)"   # x86_64 | arm64 | aarch64

# All online logical CPUs.
dee_cpu_count() {
  if [[ "${DEE_OS}" == "Darwin" ]]; then
    sysctl -n hw.logicalcpu 2>/dev/null || echo 4
  else
    nproc 2>/dev/null || echo 4
  fi
}

# Compute threads to use by default: Apple P-cores on macOS (E-cores stall the
# OpenMP barriers); 4 on Linux (the measured 4T_PASSIVE profile on N100).
dee_default_threads() {
  if [[ "${DEE_OS}" == "Darwin" ]]; then
    sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu 2>/dev/null || echo 4
  else
    echo 4
  fi
}

# Total RAM in MiB.
dee_total_mib() {
  if [[ "${DEE_OS}" == "Darwin" ]]; then
    echo $(( $(sysctl -n hw.memsize) / 1024 / 1024 ))
  elif [[ -r /proc/meminfo ]]; then
    awk '/^MemTotal:/ {printf "%d", $2/1024}' /proc/meminfo
  else
    echo 0
  fi
}

# Free space (GiB) of the filesystem holding $1 (POSIX df, works on GNU + BSD).
dee_free_gb() {
  df -Pk "$1" 2>/dev/null | awk 'NR==2 {printf "%d", $4/1024/1024}'
}
