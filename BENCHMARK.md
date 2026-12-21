# Benchmarks & Empirical Findings

All numbers below were measured directly on physical hardware:

- **Host:** GMKtec NucBox G3 — Intel N100 (4C/4T Gracemont, AVX2/FMA3/AVX-VNNI/GFNI/F16C, no AVX-512)
- **Memory & Storage:** 15.6 GiB usable 1× DDR4-3200, 2.0 GiB swap, NVMe SSD
- **iGPU:** Intel UHD Xe-LP (24 EU, Vulkan DP4A prefill)
- **Model:** Qwen4-35B-A3B (`UD-Q4_K_M` + 20.5B static Engram `Q8_0`), tiered v2 cache (`6L A2-8L` edges + `34L HYBRID_25B`), exact `K=8` routing (`--moe-top-p 1.00`)
- **Measured DDR4 read ceiling (`STREAM` AVX2, `512 MiB × 6`, `2.92 GHz`):** `21.67 GB/s` (`2T`: `21.51 GB/s`, `3T`: `21.65 GB/s`, `4T`: `20.92 GB/s`)

---

## 1. Sustained Thermal Profile Sweep (`PURE_AR`)

Continuous multi-turn load using `--no-mtp --no-suffix --hot-experts 152 --max-seq 16384 --moe-top-p 1.00 --gen 190 --temp 0.0 --no-think --repeat-penalty 1.05` (`pos ≤ 2048` across all measured turns, 5 complete turns = `950` generated tokens before the pre-fix Turn-6 Surprise Gate `SIGSEGV`, which was fixed in commit `70587bc`). Sensors sampled every 2 seconds (`thermal_zone2/temp`, `cpu0/cpufreq/scaling_cur_freq`).

| Profile | Per-turn `tok/s` (T1–T5) | Mean | Steady (T3+) | Min | Duration | Temp start / mean / max | Time `>72°C` | Freq `≥30s` mean (min) | `hc` (T5) | Process `VmSwap` |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| **`4T_PASSIVE`** (`SPIN=0`, no bind) | 6.40 / 6.87 / 7.95 / 6.18 / 8.98 | **7.28** | **7.70** | **6.18** | 194 s | 55.0°C / 75.9°C / 91.0°C | 132 s | **2552 MHz** (935) | **16.7 ms/t** | 0 MiB |
| `3T_PASSIVE_BIND` (`SPIN=0`, `BIND=true`, `cores`) | 8.95 / 6.75 / 6.93 / 5.60 / 7.88 | 7.22 | 6.80 | 5.60 | 213 s | 77.0°C\* / 83.7°C / 90.0°C | 198 s | 2508 MHz (700) | 22.1 ms/t | 0 MiB |
| `4T_SPIN10K` (`SPIN=10000`, no bind) | 6.18 / 9.02 / 6.94 / 6.75 / 5.77 | 6.93 | 6.49 | 5.77 | 287 s | 77.0°C\* / 81.7°C / 95.0°C | 230 s | 2176 MHz (699) | 38.1 ms/t | 0 MiB |

### Caveats
- **Non-stock / inconsistent cooling:** Because the unit frequently throttled under repeated benchmarks, an external small 5 V fan placed on top of the open mini-PC (with the top lid removed) was used during parts of testing. Temperature and sustained frequency readings above are therefore **not** strictly controlled stock-enclosure measurements and should be treated as relative / indicative only.
- **\*Warmer starting temperature:** `3T_PASSIVE_BIND` and `4T_SPIN10K` started at `77.0°C` (warm chassis/heatsink from the prior run) compared to `55.0°C` for `4T_PASSIVE`, which partly accounts for their higher mean temperature and longer time above `72°C`.
- **No profile stays `<72°C` under continuous load:** Even `4T_PASSIVE` starting from `55.0°C` reached `91.0°C` with EC/DPTF frequency cycling (`935–2900 MHz`).
- **Why `4T_PASSIVE` was chosen:** `4T_SPIN10K` suffers severe OpenMP barrier spin convoying on 4 cores (`hc` jumped to `36.5–38.1 ms/t`). `4T_PASSIVE` delivered the highest mean (`7.28 tok/s`), highest steady-state (`7.70 tok/s`), highest minimum (`6.18 tok/s`), lowest `hc` (`16.7 ms/t`), and `0 MiB` process swap (`VmRSS` `6.96–6.98 GiB`). Note that `io_uring` fell back to `pread + O_DIRECT` inside the sandboxed test environment.

---

## 2. Exp #12B — `lm_head` Sieve & Layer-1 PLE Quantization

Measured on `4T_PASSIVE` with `144/256` hot experts using exact `K=8` routing.

### Part A: `sieve_k_cand` (`4096 → 2048 → 1024`)
Evaluated on **160 identical `mixed_x` hidden states** during greedy decoding of a technical English prompt, alternating call order `(4096, 2048, 1024)` and `(1024, 2048, 4096)` across steps to cancel thermal/clock drift.

| `sieve_k_cand` | Mean `ms/t` | Median `ms/t` | Mean delta vs 4096 | Top-1 vs 4096 | Top-20 overlap |
|---:|---:|---:|---:|---:|---|
| `4096` (baseline) | `4.962` | `3.754` | — | `160/160 (100.0%)` | `20.00/20` (min 20) |
| `2048` | `4.491` | `3.286` | `-0.471 ms/t` (`-9.5%`) | `160/160 (100.0%)` | `19.99/20` (min 19) |
| **`1024` (adopted)** | **`3.986`** | **`2.984`** | **`-0.976 ms/t` (`-19.7%`)** | **`160/160 (100.0%)`** | **`19.97/20` (min 19, `max_gap=0.000`)** |

### Part B: `ple_key` / `ple_value` (`Q8_0 → Q4_0 VNNI`)
Layer 1 (`is_ple = true`) weight matrices quantized directly from source GGML to `Q4_0` using `gemm_q4_0_vnni_batch`.

| Variant | Size (MiB) | `256 tok`, `rp=1.00` (`ple ms/t`, `tok/s`, n-grams) | `256 tok`, `rp=1.05` (`ple ms/t`, `tok/s`, n-grams) | `stiga_3256p` recall |
|---|---:|---|---|---|
| `Q8_0` (baseline) | `21.25` | `2.621 ms/t`, `6.43 tok/s`, `max_4g=2 max_6g=1`, `loop=NO` | `2.567 ms/t`, `6.49 tok/s`, `max_4g=2 max_6g=1`, `loop=NO` | `3/3`, `glow_plug=NO` |
| **`Q4_0 VNNI` (adopted)** | **`11.25`** | **`1.564 ms/t` (`-40.3%`)**, `6.09 tok/s`, `max_4g=1 max_6g=1`, `loop=NO` | `0.961 ms/t`\*, `10.25 tok/s`\*, `max_4g=1 max_6g=1`, `loop=NO` | **`3/3`, `glow_plug=NO`** |

- **\*Clock caveat:** During `Q4_0 rp=1.05`, the CPU boosted higher (`10.25` vs `6.49 tok/s`). The clock-matched speedup is **~`-40.3%`** (`2.621 → 1.564 ms/t`, `~1.0–1.1 ms/t` saved) from the `rp=1.00` comparison, plus **`-10.00 MiB` RAM**.

---

## 3. Exp #14A — Centered-IDF for 160-Byte MoE Router Fingerprints

Offline evaluation on real Qwen4-57B `L12..L31` router activation histograms (`20 × 256 = 5120` `(layer, expert)` pairs) across **8 intra-domain snowblower manual sections** and **8 queries** (4 English + 4 Polish paraphrases with zero shared keywords). All variants emit the exact same binary `160 B` signature (`20 × Top-8 uint8_t`) scored with `moe_fp_overlap_score`. Mean and IDF are computed strictly from the 8 document chunks.

Document frequency (`df = 0..8`) across the 5120 pairs: `df=0: 1760 (34.4%)`, `df=1: 588`, `df=2: 391`, `df=3: 281`, `df=4: 282`, `df=5: 299`, `df=6: 235`, `df=7: 280`, `df=8: 1004 (19.6%)`.

| Variant | Top-1 | Top-3 | Min margin | Mean margin | Hit margin (Top-1) |
|---|---:|---:|---:|---:|---:|
| `V0: Raw Top-8 (no mean/IDF)` | `7/8` (2 ties at `+0.0000`) | `8/8` | `-0.0125` | `+0.0219` | `+0.0268` |
| **`V1: Centered Top-8 (tf - mean)`** | **`7/8` (0 ties)** | **`8/8`** | `-0.0938` | **`+0.0406` (1.85×)** | **`+0.0598` (2.23×)** |
| `V2: TF-IDF smooth (tf * idf_s)` | `7/8` | `8/8` | `-0.0188` | `+0.0281` | `+0.0348` |
| `V3: Centered-IDF smooth` | `7/8` | `8/8` | `-0.1187` | `+0.0273` | `+0.0482` |
| `V4: Centered-IDF sharp (no +1)` | `6/8` | `8/8` | `-0.1000` | `+0.0109` | `+0.0365` |
| `V5: Centered-IDF (df > 1.25*mean)` | `7/8` | `8/8` | `-0.0938` | `+0.0359` | `+0.0545` |
| `V6: Z-score (tf-mean)/(std+0.05)` | `3/8` | `6/8` | `-0.0562` | `-0.0062` | `+0.0229` |

### Why Centering-Only (`V1`) Won
Subtracting the document mean (`V1`) suppresses the `1004` (`19.6%`) ubiquitous background experts that fire in every chunk, nearly doubling the mean margin (`+0.0219 → +0.0406`), more than doubling the Top-1 hit margin (`+0.0268 → +0.0598`), and eliminating both fragile `+0.0000` ties. Adding IDF (`V3`–`V5`) or Z-score normalization (`V6`) on a small `N=8` intra-domain corpus over-weights rare `df=1` noise experts that do not generalize across English-to-Polish queries or paraphrases. Because `src/user_engram_moe_fp.hpp` already supports optional `bg_mean` subtraction (`V1`), IDF weighting was **not** added.

---

## 4. Apple M4: Kernel Parity & Micro-benchmarks

**Experimental arm64 port** (see [README: Apple Silicon](README.md#apple-silicon-m4--experimental-port)). Host: **Apple M4** (4P + 6E cores, 16 GB unified LPDDR5X), macOS, Apple Clang `-O3 -mcpu=apple-m4 -ffp-contract=off`. Produced by `./build/kernel_parity_test --bench` (**1 thread**, median of repeated runs, weights hot in L2/SLC, i.e. compute-bound, not DRAM-bound).

- **`simde`** = the original AVX2/AVX-VNNI kernel translated to NEON by SIMDe (the numerical oracle).
- **`neon`** = the native NEON/SDOT kernel in `src/neon/`.
- **Every row is bit-exact** (`memcmp` of all outputs) between the two paths; `ctest` re-checks 145 kernel configurations (1 and 4 OpenMP threads) on every build.

| Kernel (shape, batch) | `simde` | `neon` | Speed-up |
|---|---:|---:|---:|
| A2-4L expert gate/up `512×2048`, `B=1` | 0.021 ms | 0.015 ms | 1.35× |
| A2-8L expert down `2048×512`, `B=1` | 0.023 ms | 0.014 ms | 1.62× |
| A2-8L expert gate/up `512×2048`, `B=4` | 0.094 ms | 0.038 ms | 2.45× |
| A2-8L dense `2048×4096`, `B=4` | 0.765 ms | 0.324 ms | 2.36× |
| Q8_0 × Q8_0 `2048×4096`, `B=1` | 0.614 ms | 0.166 ms | 3.69× |
| Q8_0 × Q8_0 `2048×4096`, `B=4` | 2.250 ms | 0.518 ms | 4.35× |
| Q4_0 × Q8_0 `2048×4096`, `B=1` | 0.522 ms | 0.197 ms | 2.65× |
| Q4_0 × Q8_0 `2048×4096`, `x8` | 3.142 ms | 1.145 ms | 2.74× |
| Q6_K × Q8_K `2048×2048`, `B=1` | 0.298 ms | 0.110 ms | 2.72× |
| `lm_head` 1-bit sieve `32768×2048`, `B=1` | 0.622 ms | 0.345 ms | 1.80× |
| `lm_head` 1-bit sieve `32768×2048`, `B=4` | 2.903 ms | 0.955 ms | 3.04× |
| QSA flash attention, 8 GQA heads, dense `n_att=1500` | 0.442 ms | 0.179 ms | 2.47× |
| QSA flash attention, causal batch `B_q=8` | 1.542 ms | 0.734 ms | 2.10× |
| HC mix Q4_0 prefill `B=6` | 1.524 ms | 0.602 ms | 2.53× |
| Gated DeltaNet FP16-state recurrence, 32 heads × 4 steps | 1.513 ms | 0.374 ms | 4.04× |

**Findings and caveats**

- SIMDe's `_mm256_sign_epi8` is a branchy scalar loop on arm64 (~76 ns/op vs ~3 ns for other intrinsics in a micro-benchmark); before the fix the SIMDe Q8_0 × Q8_0 path was **~100–150× slower** than native NEON. `src/platform/simd.hpp` now replaces it with an exact NEON implementation (the table above uses the fixed oracle).
- SIMDe also converts FP16 ↔ FP32 element by element (`_mm256_cvtph_ps` / `_mm256_cvtps_ph`); these exact IEEE conversions are now native `FCVTL`/`FCVTN` in `src/platform/simd.hpp`, which made e.g. the SIMDe DeltaNet path itself ~3.9× faster (1.513 → 0.387 ms) and speeds up every kernel still running through SIMDe. The table rows above were measured before this change (oracle timings are now lower; native timings unchanged). With native conversions the float-only DeltaNet loop is translated almost 1:1, so NEON and SIMDe now run at parity there (decode 0.377 vs 0.340 ms; batched MTP-verify recurrence B=1/5/8: 0.18/0.66/0.98 ms on both paths); the native versions are kept as the bit-exact reference.
- Dense Q8_0 × f32 GEMV (`gemv_ggml_avx2` type 8, 413 of 911 model tensors) is native and bit-exact but only ~1.05× faster: the 8-lane FMA chain that bit-exactness requires is latency-bound on both paths.
- Bit-exactness against the **N100 build** additionally requires `-ffp-contract=off` on Clang (GCC in ISO mode never fuses `a*b+c`); the CMake files set it for every target.
- Reproduce the full-model oracle comparison on real weights with `THREADS=1 HOT_EXPERTS=64 ./tools/model_parity.sh` (same binary, `DEE_FORCE_SIMDE=1` vs default).

### Full model on M4 (Qwen4-35B-A3B UD-Q4_K_M + Engram Q8_0, tiered v2 cache)

Greedy decode (`--temp 0 --no-mtp --no-suffix`, 64 tokens), 8 prompts (EN/PL/RO/DE, code, arithmetic) from `tools/model_parity.sh`, Mac mini M4 16 GB:

| Mode | Threads | Hot experts | NEON tok/s (avg) | SIMDe tok/s (avg) | Text parity |
| --- | --- | --- | --- | --- | --- |
| Deterministic | 1 | 64 | **14.7** (13.4–15.5) | 10.2 (8.6–10.8) | **8/8 identical** |
| Default | 4 (P-cores) | 82–152 (MEM-GUARD) | **19.8** (16.1–24.0) | 19.4 | n/a (non-deterministic, see below) |

- **NEON is bit-exact end to end:** with 1 thread every prompt produces byte-identical text on the native and the SIMDe(AVX2) paths, and repeated runs are identical.
- With more than one thread the runtime is **non-deterministic on every platform** (x86 included): the MoE expert jobs run under `schedule(dynamic, 1)` with per-thread float accumulators, so the summation order changes between runs (two NEON runs of the same prompt already differ). With 4 threads 5/8 prompts happened to match; all outputs stay correct and fluent.
- The multi-threaded NEON/SIMDe tok/s are close because the 4-thread decode is dominated by cold-expert I/O and the hot-expert count MEM-GUARD picks from the free RAM at start-up (82–152 here), not by kernel time.
- Startup 2.1–4.6 s, `phys_footprint` 2.8 GiB with 35 hot experts / 3.9 GiB with 64 / 7.2 GiB with 152. Cache build (`./ui/build_cache.sh`): 81 s for 9.98 GiB.
