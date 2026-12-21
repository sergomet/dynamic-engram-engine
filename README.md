<p align="center">
  <img src="assets/banner.png" alt="dynamic-engram-engine — Offline C++20 MoE + Engram Engine for Intel N100" width="100%" />
</p>

# dynamic-engram-engine

**Website:** [dee.titkin.com](https://dee.titkin.com) · **Benchmarks:** [BENCHMARK.md](BENCHMARK.md) · **License:** [Apache 2.0](LICENSE)

Offline, zero-dependency C++20 MoE + Engram inference engine and local knowledge base for low-TDP edge CPUs — developed and benchmarked on a **GMKtec NucBox G3** (**Intel N100**, 4 Gracemont cores, 1× DDR4-3200 16 GB RAM, Intel UHD Xe-LP iGPU, NVMe, **0 MiB process swap**).

It executes **Qwen4-35B-A3B (57B total with 20.5B static Engram)** entirely offline using exact `K=8` MoE routing, custom AVX2/AVX-VNNI/F16C kernels, and a persistent NVMe-backed memory layer without external ML frameworks or separate embedding models.

## Key Features

- **100% offline & zero external dependencies:** Pure C++20 with OpenMP, pthreads, and optional Vulkan iGPU prefill (`dlopen`).
- **Hybrid 57B MoE + Engram runtime:** 30-layer Gated DeltaNet (`FP16` state), 10-layer QSA (`INT8` KV cache), 256 routed experts (`K=8` exact, `144–152/256` pinned in RAM, cold experts streamed via `io_uring` / `pread` + `O_DIRECT`), and 20.5B static Engram table.
- **Dynamic User-Engram (`.engram_delta`):** `O(1)` RAM streaming document ingest (`.txt`, `.md`, `.pdf`, `.docx`, `.odt`, `.epub`, `.csv`) with L2-normalized Layer-1 PLE blending (`gate <= 0.30`).
- **QSA KV Splicing (`.qsa_kv`):** Precompiled 10-layer QSA INT8 KV blocks with RoPE-rebased multi-chunk stitching (`[#2][#1][Q]` ordering).
- **160-byte MoE Router Fingerprints (`.moe_fp`):** Zero-model semantic & cross-lingual fallback routing built from `L12..L31` Top-8 router histograms with optional mean-centering (`bg_mean`).
- **SAM-First Speculation (`--sam-only`):** Cross-session and document-seeded suffix automaton verification (`B=3..6`), skipping the ~528 MiB MTP `blk.40` drafter when desired.
- **Surprise Gate:** Passive auto-learning of high-NLL declarative facts with imperative-task and secret/PII prefiltering.

## Architecture Overview

```mermaid
flowchart LR
    U["User Prompt / CLI"] --> SG["Surprise Gate\n(prefilter + NLL)"]
    U --> RT["MoE Router\n(exact K=8)"]
    U --> UE["User-Engram Router\n(IDF + 160 B .moe_fp fallback)"]

    UE -->|"0-prefill splice\n[#2][#1][Q]"| QSA["10L QSA\n(INT8 KV cache)"]
    UE -->|"L1 PLE blend\n(gate <= 0.30)"| EN["Static 20.5B Engram\n+ .engram_delta (NVMe)"]

    RT -->|"hot (152/256)"| RAM["Pinned Hot Experts\n(RAM, 0 MiB swap)"]
    RT -->|"cold"| NVME["Cold Experts\n(NVMe io_uring / pread)"]

    EN --> DN["30L Gated DeltaNet\n(FP16 state)"]
    DN --> QSA
    RAM --> QSA
    NVME --> QSA

    QSA --> LM["1-bit FWHT lm_head Sieve\n(Top-1024 exact Q8_0)"]
    LM --> SAM["SAM-First Speculation\n(--sam-only, B=3..6)"]
    SAM --> OUT["Streaming Output"]
```

## Key Measured Results (Intel N100)

| Metric / Optimization | Measured Result | Notes |
|---|---|---|
| DDR4-3200 read ceiling (`STREAM` AVX2, `512 MiB × 6`) | **21.67 GB/s** | `2T`: 21.51 GB/s, `3T`: 21.65 GB/s, `4T`: 20.92 GB/s |
| `lm_head` 1-bit sieve (`sieve_k_cand`: `4096 → 1024`) | **-19.7% ms/t** (`4.962 → 3.986 ms/t`) | `160/160` (**100.0%**) Top-1 agreement, `19.97/20` Top-20 overlap |
| `ple_key` / `ple_value` (`Q8_0 → Q4_0 VNNI`) | **-10.00 MiB RAM**, **~-40.3% ms/t** | `21.25 → 11.25 MiB`; `2.621 → 1.564 ms/t` at matched clock (`rp=1.00`), 0 loops (`256 tok`), `3/3` factual recall |
| Process swap (`152/256` hot experts, `16K` ctx) | **0 MiB `VmSwap`** | `~6.96–6.98 GiB VmRSS` in `PURE_AR` (`--no-mtp --no-suffix`) |
| Best sustained thermal profile (`PURE_AR`, ~3 min) | **`4T_PASSIVE`** (`7.28 tok/s` mean, `7.70` steady) | `--threads 4`, `OMP_WAIT_POLICY=PASSIVE`, `GOMP_SPINCOUNT=0`, `OMP_PROC_BIND=false` |

> **Thermal note:** Under continuous 3-minute decode load on this N100 mini-PC, all tested OpenMP profiles exceed `72°C` and trigger EC/DPTF clock cycling. Note that thermal/sustained numbers are indicative only — an external 5 V fan on top of the open case (lid removed) was used during parts of testing (see [BENCHMARK.md](BENCHMARK.md)). `4T_PASSIVE` avoids the barrier spin-wait convoy seen with `GOMP_SPINCOUNT=10000` / `300000` and is the default in `ui/chat_dynamic.sh`.

Full tables, methodology, and honest caveats are documented in [BENCHMARK.md](BENCHMARK.md).

## Interactive CLI

<p align="center">
  <img src="assets/cli-demo.png" alt="Qwen4-57B interactive CLI running on Intel N100 in SAM-Only mode with io_uring O_DIRECT" width="680" />
</p>

## Requirements

- **OS:** Linux (`x86_64`, kernel with `linux/io_uring.h` — included in standard `linux-libc-dev`)
- **CPU:** `AVX2`, `FMA3`, `AVX-VNNI`, `F16C` (e.g. Intel N95/N97/N100/N150/N200/i3-N305, Intel 12th gen+, or AMD Zen 5+; `CMakeLists.txt` compiles with `-march=gracemont`)
- **RAM:** 16 GB recommended (~6.5–7.5 GiB `VmRSS` depending on `--hot-experts` and MTP/SAM mode)
- **Disk:** ~54 GB free on a fast NVMe SSD (~23 GB GGUF + ~21 GB Engram + ~10 GB tiered v2 cache)
- **Toolchain:** C++20 compiler (GCC 12+ or Clang 16+), CMake 3.20+, OpenMP, pthreads (no `liburing-dev` or `libvulkan-dev` needed)
- **Optional:** Intel Vulkan driver (for iGPU DP4A prefill; disable with `--no-igpu`), `poppler-utils` (`pdftotext`) / `tesseract-ocr` (for PDF ingest)

### Apple Silicon (M4) — experimental port

- **OS / CPU:** macOS on Apple Silicon (`arm64`; developed on **Apple M4**, needs DotProd + I8MM + FP16)
- **Toolchain:** Xcode Command Line Tools (Apple Clang), `brew install cmake libomp`
- **What runs natively:** the hot decode kernels (A2-4L/A2-8L LUT GEMV/GEMM, Q8_0 × Q8_0 / Q4_0 × Q8_0 / Q6_K × Q8_K dot products, Q8_0 × f32 dense GEMV, Q8_0 activation quantizer, `lm_head` 1-bit sieve, QSA flash-attention scores, Gated DeltaNet FP16-state recurrence, Hyper-Connection Q4_0 prefill, FP16 ↔ FP32 conversions) have native NEON/SDOT implementations that are **bit-exact** with the AVX2 kernels; every other AVX2 kernel is translated by the vendored [SIMDe](https://github.com/simd-everywhere/simde) headers (`third_party/simde`, MIT).
- **Differences vs Linux:** cold experts are read with a `pread` pool on `F_NOCACHE` descriptors (no `io_uring`), the Vulkan iGPU prefill is disabled (CPU `B=4` prefill), `--threads` defaults to the number of P-cores, and `--hot-experts` defaults to 256 and is capped by `[MEM-GUARD]` to the available unified memory.
- **Numerical oracle:** `DEE_FORCE_SIMDE=1` switches the same binary back to the original AVX2 kernels (via SIMDe); `tools/model_parity.sh` runs fixed greedy prompts in both modes and checks that the generated text is identical.
- **Status:** on a 16 GB Mac mini M4 the full model decodes at **~20 tok/s** on the 4 P-cores (14.7 tok/s single-thread) and the native NEON path produces **byte-identical text** to the AVX2 oracle on all 8 parity prompts (deterministic 1-thread run). Kernel parity, micro-benchmarks and full-model numbers: [BENCHMARK.md §4](BENCHMARK.md#4-apple-m4-kernel-parity--micro-benchmarks). Thermals and long-context runs are not measured yet.

## Quickstart (Step by Step)

### 1. Install build tools

Ubuntu / Debian / Linux Mint:
```bash
sudo apt update && sudo apt install -y build-essential cmake
# Optional, for PDF ingest:
sudo apt install -y poppler-utils tesseract-ocr
```

macOS (Apple Silicon):
```bash
xcode-select --install
brew install cmake libomp
# Optional, for PDF ingest:
brew install poppler tesseract tesseract-lang
```

### 2. Clone, check CPU, and build
```bash
git clone https://github.com/marcin-titkin/dynamic-engram-engine.git
cd dynamic-engram-engine
./ui/setup_and_build.sh
```
The script verifies required CPU features (`AVX2`, `FMA3`, `F16C`, `AVX-VNNI` on x86_64; `DotProd`, `I8MM`, `FP16` on Apple Silicon), compiles `dynamic_engram_cli`, and runs the `ctest` smoke and kernel-parity suites.

### 3. Download model files
Model weights are **not** included in this repository. Download the two files below from the Hugging Face repo `unsloth/Qwen4-35B-A3B-GGUF` (~45 GB in total; the second `UD-Q4_K_M` shard is not needed) and place them like this:

```text
/path/to/Qwen4-35B-A3B/
├── UD-Q4_K_M/
│   └── Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf   (~23 GB)
└── engram/
    └── Qwen4-35B-A3B-engram-Q8_0.gguf_file           (~21 GB)
```

For example, with the Hugging Face CLI:
```bash
hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --local-dir /path/to/Qwen4-35B-A3B
```

### 4. Build the one-time tiered v2 cache (~10 GB)
```bash
export MODEL_DIR=/path/to/Qwen4-35B-A3B
./ui/build_cache.sh
```
This creates `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf.tiered_v2.n100cache` (a few minutes on an N100). The same cache file is used on Linux and macOS.

### 5. Start chatting
```bash
./ui/start_engram_cli.sh
```
*(Add `export MODEL_DIR=/path/to/Qwen4-35B-A3B` to your `~/.bashrc` (`~/.zshrc` on macOS) if you don't want to set it in every terminal. You can also override `MODEL_GGUF`, `ENGRAM_FILE`, and `CACHE_FILE` individually.)*

## Usage & Manual Commands

`ui/chat_dynamic.sh` defaults to `4T_PASSIVE`, `--sam-only`, `--hot-experts 152`, `--moe-top-p 1.00` (exact `K=8`), `--no-think`, and `--repeat-penalty 1.05`. On macOS it uses one thread per P-core and `--hot-experts 256` (capped by `[MEM-GUARD]`); override with the `THREADS` / `HOT_EXPERTS` environment variables.

### Interactive chat (no document library)
```bash
./ui/chat_dynamic.sh --chat
```

### Interactive chat with a user engram library (`~/engrams`)
```bash
./ui/start_engram_cli.sh
```

### Stream-ingest a document (`.txt` / `.pdf`) into `.engram_delta`
```bash
./ui/chat_dynamic.sh \
  --ingest /path/to/manual.pdf \
  --save-engram ~/engrams/manual.engram_delta \
  --ingest-overlap 48
```

### Pure autoregressive baseline (`PURE_AR`)
```bash
./ui/chat_dynamic.sh --no-mtp --no-suffix --chat
```

### Manual build & cache commands
```bash
cmake -S . -B build && cmake --build build -j4
ctest --test-dir build --output-on-failure

./build/dynamic_engram_cli \
  "$MODEL_DIR/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" \
  --engram "$MODEL_DIR/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file" \
  --cache "$MODEL_DIR/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf.tiered_v2.n100cache" \
  --build-cache --threads 4
```

### Full-model parity check (NEON vs AVX2 oracle, Apple Silicon)
```bash
# Deterministic (1 thread): multi-threaded MoE accumulation order varies run to run
THREADS=1 HOT_EXPERTS=64 MODEL_DIR=/path/to/Qwen4-35B-A3B ./tools/model_parity.sh
# Options: GEN=128, MODES="neon", EXTRA_ARGS="--sam-only", THREADS=4, HOT_EXPERTS=152
```

### Direct CLI options
```bash
./build/dynamic_engram_cli --help
```

## Repository Layout

- `src/` — Header-only C++20 runtime, SIMD/VNNI kernels, Vulkan DP4A prefill runner, GGUF tokenizer, and Dynamic User-Engram / QSA / SAM / MoE-FP modules.
- `src/platform/` — Platform layer: `simd.hpp` (native AVX2 on x86_64, SIMDe on arm64, `DEE_FORCE_SIMDE=1` switch) and `os.hpp` (direct I/O, memory telemetry, QoS for Linux / macOS).
- `src/neon/` — Native NEON kernels for Apple Silicon, bit-exact with their AVX2 counterparts.
- `tools/` — `dynamic_engram_cli.cpp` interactive/batch CLI, standalone validation tools, and `model_parity.sh` (full-model NEON vs SIMDe check).
- `tests/` — `dynamic_engram_smoke.test.cpp` unit & regression suite and `kernel_parity.test.cpp` (NEON vs AVX2-oracle bit-exactness + `--bench`), both run by `ctest`.
- `third_party/simde/` — Vendored SIMDe v0.8.2 headers (MIT), used only on arm64.
- `ui/` — Helper and launch scripts (`setup_and_build.sh`, `build_cache.sh`, `chat_dynamic.sh`, `start_engram_cli.sh`, shared `platform_env.sh` for Linux / macOS) and icon.
- `.github/workflows/ci.yml` — CI build + tests on Linux x86_64, Linux arm64, and macOS arm64.
- `assets/` — Repository hero banner (`banner.png`, `1280×640`, also sized for GitHub Social Preview) and live CLI screenshot (`cli-demo.png`).
- `BENCHMARK.md` — Measured hardware numbers, caveats, and experiment summaries.

## Known Limitations

- **Single-stream edge focus:** Designed for single-user interactive inference on constrained RAM, not multi-tenant serving or continuous batching.
- **Architecture target:** Compiled with `-march=gracemont` (Intel N100 / Alder Lake-N) on x86_64; older CPUs without AVX-VNNI are not supported. The Apple Silicon (`arm64`) port is experimental: bit-exact at kernel level and on the full model (1-thread greedy), with first end-to-end numbers in BENCHMARK §4.
- **Sustained thermals:** Continuous multi-minute decode exceeds `72°C` on compact N100 cooling and induces EC/DPTF frequency cycling.
- **No bundled weights:** You must supply your own Qwen4-35B-A3B GGUF, static Engram file, and tiered v2 cache (generated via `--build-cache`).

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for the full text.
