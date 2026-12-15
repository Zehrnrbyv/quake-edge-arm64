# quake-edge-arm64

[![AArch64 Cross-Compile & QEMU CI](https://github.com/Zehrnrbyv/quake-edge-arm64/actions/workflows/ci.yml/badge.svg)](https://github.com/Zehrnrbyv/quake-edge-arm64/actions/workflows/ci.yml)

**Zero-dependency embedded earthquake early-warning prototype in C11 + hand-tuned ARM64 NEON / `SDOT` Assembly, cross-compiled and validated on real February 6, 2023 Türkiye recordings under QEMU.**

> [!WARNING]
> **Educational & Research Prototype Disclaimer:** `quake-edge` is an academic systems-engineering prototype developed to explore hybrid C + ARM64 SIMD assembly optimization on real seismic waveforms. It is **not** a certified life-safety early-warning system.

---

## Overview

In an earthquake, faster primary (**P**) waves arrive seconds before slower, destructive shear (**S**) and surface waves. Classical energy triggers (**STA/LTA**) detect P-wave arrivals quickly, but trigger frequent false alarms on door slams, footsteps, passing trucks, or sensor glitches.

`quake-edge` solves this with a **two-stage microcontroller-friendly pipeline** (zero dynamic allocation during inference, `8,584 B` model footprint):

```mermaid
flowchart LR
    A["3-Axis Accelerometer Stream (100 Hz: Z, N, E)"] --> B["Stage 1: High-Pass IIR + STA/LTA Trigger (Portable C)"]
    B -->|Ratio > 4.0| C["256-Sample Ring Buffer (2.56 s: 1.00 s pre + 1.56 s post)"]
    C --> D["Soft-AGC + INT8 Quantization (4 ch: Z, N, E, L1)"]
    D --> E["Stage 2: INT8 1D-CNN (ARM64 SDOT / NEON Assembly)"]
    E -->|P-wave confirmed| F["EARTHQUAKE ALERT"]
    E -->|Transient / noise| G["SUPPRESS FALSE ALARM"]
```

---

## Key Highlights

| Feature | Implementation Detail |
|---|---|
| **Zero-Dependency Runtime** | Pure **C11** + **AArch64 Assembly** (`libm` only; no TensorFlow Lite, CMSIS, or heap `malloc` during inference) |
| **Tiny Memory Footprint** | `8,584 B` (~8.4 KB) INT8 weights & INT32 biases + `< 6 KB` stack scratch + `3 KB` ring buffer |
| **4 Execution Backends** | Scalar C (`-fno-tree-vectorize`), GCC `-O2` C, ARMv8.0 NEON ASM (`smull+sadalp`), ARMv8.2-A `SDOT` ASM |
| **Bit-Exact Verification** | `0` INT32 logit difference across Python, C, NEON ASM, and SDOT ASM (60 stress trials + 4 golden vectors) |
| **Real Turkish Seismic Data** | Trained on 50 unseen M≥4.4 KOERI events (2019–2024); **Feb 5–12, 2023 strictly excluded** from training |

---

## Architecture & Hand-Tuned ARM64 Assembly

The 3-layer NHWC `1D-CNN` (`393,280` INT8 MACs per window) spends **96.4%** of its measured `GCC -O2 C` runtime (`830.39 us` of `861.69 us`) inside quantized `GEMV + ReLU + Q20 Requantization`. That hot kernel is isolated in [`asm/qe_kernels_neon.S`](asm/qe_kernels_neon.S):

- **`qe_qgemv_relu_i8_sdot_asm` (ARMv8.2-A `SDOT`):**
  - **4-Output-Channel Register Tiling:** Loads 32 bytes of input (`ldp q0, q1, [x9], #32`) once and computes `128` INT8 MACs per inner-loop iteration across 4 output channels (`v16..v19`).
  - **Vectorized Epilogue:** Pairwise reduction (`addp`), bias addition, branchless ReLU (`smax`), and bit-exact 64-bit Q20 rounded requantization (`smull`/`smull2` + `rshrn`/`rshrn2` + `smin` + `xtn`) in SIMD registers.
  - **Zero Stack Overhead:** Uses only AAPCS64 caller-saved registers (`x0..x7, x9..x14, v0..v5, v16..v26`).
- **`qe_qgemv_relu_i8_neon_asm` (Baseline ARMv8.0 NEON):**
  - Overflow-free `smull`/`smull2` + `sadalp` widening multiply-accumulate fallback for ARMv8.0 CPUs without `dotprod`.

---

## Experimental Results

### 1. Real-World Validation on Unseen Feb 6, 2023 Recordings (QEMU `aarch64`)

All Feb 5–12, 2023 events were strictly excluded from training. Running `build/quake-edge` (`ARMv8.2 SDOT ASM`) on unseen KOERI recordings:

| Recording | Distance | Stage 1 (STA/LTA) | Stage 2 (`INT8` 1D-CNN) | Early-Warning Context |
|---|---|---|---|---|
| **KO.KHMN** (Pazarcık accelerometer) | 22.3 km | Triggered `+3.68 s` | Confirmed `+5.24 s` (**62.1%**) | `2.83 s` before PGA (`0.674 g` at `+8.07 s`); epicentral blind-zone case, 2 coda false triggers rejected (`0.0%`) |
| **KO.KMRS** (Kahramanmaraş city) | 33.0 km | Triggered `+3.86 s` | Confirmed `+5.42 s` (**100.0%**) | Confirmed `1.56 s` post-trigger |
| **KO.KRTS** (Karataş / Adana accelerometer) | 163.1 km | Triggered `+32.68 s` | Confirmed `+34.24 s` (**99.3%**) | **~18 s** before S-wave (`+52.26 s`), **~43.8 s** before strong shaking (`+78.04 s`), **~63.8 s** before PGA (`0.072 g` at `+98.02 s`) |
| **`false_alarms.qew`** (Door slam & truck vibration on real noise) | — | 2 false triggers (`+18.07 s`, `+67.94 s`) | **0 alerts — 2/2 suppressed (0.0%)** | Eliminates impulsive non-earthquake triggers |

| Pazarcık Near-Fault Blind Zone (`KO.KHMN`, 22.3 km) | Adana Regional Warning Window (`KO.KRTS`, 163.1 km) |
|---|---|
| ![KO.KHMN detection](docs/img/stalta_khmn.png) | ![KO.KRTS detection](docs/img/stalta_krts.png) |

---

### 2. Model Evaluation & Soft-AGC Engineering Finding

On unseen Turkish earthquakes (`80` event-isolated test windows):
- **Why Soft-AGC mattered:** Naive peak normalization (`x / max(|x|)`) crushed the weak initial P-wave to zero when a massive near-fault S-wave (`0.5+ g`) arrived within the same `2.56 s` window (e.g., Pazarcık `KO.KHMN` scored only `15.7%` P-prob, `87.50%` INT8 test accuracy).
- **Soft-saturating RMS normalization** ($x / \sqrt{x^2 + (2.5 \cdot \text{RMS})^2}$) raised unseen-event accuracy to **93.75%** in both FP32 and INT8 (**0.00% quantization accuracy drop**; Precision `92.7%`, Recall `95.0%`, `TP=38, TN=37, FP=3, FN=2`).

![INT8 1D-CNN Evaluation](docs/img/cnn_eval.png)

---

### 3. AArch64 Benchmark (`qemu-aarch64 -cpu max`, Bit-Exact `0` Diff)

| Backend | Full CNN (`393,280` MACs, N=1500) | Throughput | Conv3 Kernel (`32×160`, N=80000) | Speedup vs Scalar | Bit-Exact |
|---|---:|---:|---:|---:|:---:|
| **Scalar C** (`-O2 -fno-tree-vectorize`) | `864.1 us` | `910.3 MOPS` | `10.91 us/call` | `1.00x` | ✅ |
| **GCC `-O2` C** (auto-vectorized) | `861.7 us` | `912.8 MOPS` | `10.80 us/call` | `1.00x` *(1.01x kernel)* | ✅ |
| **ARMv8.0 NEON ASM** (`smull+sadalp`) | `607.8 us` | `1294.0 MOPS` | `7.68 us/call` | **`1.42x`** (`1.42x` kernel) | ✅ |
| **ARMv8.2 `SDOT` ASM** (4-row tiled) | **`305.0 us`** | **`2579.3 MOPS`** | **`3.42 us/call`** | **`2.83x`** (**`3.19x` kernel**) | ✅ |

GCC `-O2` auto-vectorization failed to vectorize the INT8 dot-product + 64-bit Q20 rounding loop (`861.7 us`), whereas hand-tuned `SDOT` assembly achieves **2.83×** full-network speedup and **3.16×** isolated kernel speedup over GCC `-O2`.

> [!NOTE]
> Latency numbers above are measured under **QEMU user-mode (`qemu-aarch64 -cpu max`) TCG JIT emulation**, which reflects instruction-count reduction; real ARMv8.2-A hardware pipelines (e.g., Cortex-A55/A76 or Apple Silicon) also exploit full hardware SIMD execution width.

![AArch64 Benchmark Chart](docs/img/benchmark_speedup.png)

---

## Quick Start

### Option A: Docker Cross-Compile + QEMU (Windows / Linux / macOS)

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/) (`aarch64-linux-gnu-gcc` + `qemu-aarch64` container built automatically on first run):

**Windows (PowerShell):**
```powershell
.\scripts\dev.ps1 run-hello   # Verify C -> ARM64 ASM toolchain smoke test
.\scripts\dev.ps1 test        # Run 60 stress + 16 bit-exact golden tests
.\scripts\dev.ps1 bench       # Benchmark all 4 backends in QEMU
.\scripts\dev.ps1 demo        # Run 4-recording Feb 6, 2023 + false-alarm demo
```

**Linux / macOS:**
```bash
./scripts/dev.sh run-hello test bench demo
```

### Option B: Native ARM64 Linux or Host `aarch64-linux-gnu-gcc`

```bash
make all test bench demo
# Optional backend flags on a single recording:
qemu-aarch64 -cpu max build/quake-edge data/krts.qew --sdot
```

### Optional: Rebuild Dataset & Retrain Model from KOERI

```bash
pip install obspy torch numpy scipy matplotlib
python tools/build_dataset.py   # Queries KOERI/USGS (excludes Feb 5-12, 2023)
python tools/train_cnn.py       # Trains PyTorch 1D-CNN & exports include/qe_weights.h
```

---

## Repository Structure

```text
quake-edge-arm64/
├── asm/
│   ├── hello_add.S             # Minimal AAPCS64 toolchain smoke test
│   └── qe_kernels_neon.S       # Hand-tuned ARMv8.0 NEON & ARMv8.2 SDOT kernels
├── benchmarks/
│   └── bench_kernels.c         # Full CNN + isolated Conv3 benchmark suite
├── data/
│   ├── khmn.qew, kmrs.qew, krts.qew   # Feb 6, 2023 KOERI recordings (unseen)
│   └── false_alarms.qew        # Real Pazarcik ambient noise + door slam/truck
├── docker/Dockerfile           # Ubuntu 24.04 + aarch64 cross-gcc + qemu-user
├── docs/
│   ├── img/                    # Generated waveform, eval & benchmark plots
│   ├── PROJE_RAPORU.md         # Full Turkish academic term project report
│   └── PROJE_RAPORU.pdf        # Printable Turkish term project report (with source appendix)
├── include/                    # C headers + quantized qe_weights.h (8.4 KB)
├── scripts/                    # Cross-platform Docker make wrappers (dev.ps1/sh)
├── src/                        # Portable C11 engine (STA/LTA, CNN, Soft-AGC, CLI)
├── tests/                      # Bit-exact golden & kernel stress tests
├── tools/                      # KOERI dataset builder, PyTorch trainer, plotters
├── Makefile
└── LICENSE                     # MIT
```

## Author, Academic Context & License

- **Author:** **Zehra Nur Bayav**
- **Academic Context:** Developed as the **Microprocessors & Computer Architecture Fall Term Project** (`quake-edge-arm64`), demonstrating a hybrid high-level (`C11`) + isolated performance-critical & hardware-specific (`ARM64 NEON / SDOT Assembly`) design, `AArch64` cross-compilation, and `QEMU` emulation.
- **Turkish Term Project Report (Markdown):** [docs/PROJE_RAPORU.md](docs/PROJE_RAPORU.md)
- **Printable PDF Report (Full Flowcharts & Source Appendix):** [docs/PROJE_RAPORU.pdf](docs/PROJE_RAPORU.pdf)
- **License:** [MIT License](LICENSE)
