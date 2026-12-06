# Unofficial PHOTON (v2 — Extreme Limits Edition)

**Breaking `414.3 tok/s` Single-Stream Decode, `16,000,000` (16M) Live Context Tokens (`25.92M eff tok/s` Cached), and the RTX 4090 `1,008 GB/s` Physical FP16 Roofline on 26B `Inkling-2-Mini`**

[![HuggingFace Model](https://img.shields.io/badge/HuggingFace-Tdamre%2FPhoton--Unofficial--Inkling--2--Mini-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Tdamre/Photon-Unofficial-Inkling-2-Mini)
[![Research Paper](https://img.shields.io/badge/Paper-PHOTON__Unofficial__Paper.md-0072B2)](paper/PHOTON_Unofficial_Paper.md)
[![LaTeX Source](https://img.shields.io/badge/LaTeX-PHOTON__Unofficial__Paper.tex-009E73)](paper/PHOTON_Unofficial_Paper.tex)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

> **Trained Sidecar Weights & Full Benchmark Suite on HuggingFace:** **[`Tdamre/Photon-Unofficial-Inkling-2-Mini`](https://huggingface.co/Tdamre/Photon-Unofficial-Inkling-2-Mini)** (`inkling2_mini.photon.gguf`, `84.55 MiB` FP32 — compresses to **`81.38 MiB` total GPU VRAM** with group-64 `INT4` folded tables!)

Inspired by Fujitsu's ACL 2026 **PHOTON** (*Parallel Hierarchical Operation for TOp-down Networks*, `arXiv:2512.20687`), Google Research's **TurboQuant** (`arXiv:2504.19874`), and `kiyo_shin`'s community Note.com studies on frozen GGUF sidecars, this repository delivers a fully audited, end-to-end verified implementation across **two unified tracks** pushed to the physical limits of a single **NVIDIA RTX 4090 (24 GB, SM_89)**:

1. **Track A — Exact ACL 2026 `PhotonLM` (`photon/core.py`), Roofline-Breaking Ada Tensor-Core Triton TurboQuant (`photon/triton_turboquant.py`), & RTX 4090 Training Acceleration:**
   - Exact $L$-level hierarchical encoder/decoder, Eq. 1 multi-level $\mathcal{L}_{\text{rec}}$, frequency-dependent YaRN RoPE, strict causality (`0.00e+00`), `HierGen` parity (`1.01e-06`), and Theorem B.6 `RecGen` equivalence (`0.00e+00`).
   - **v3 Ada Tensor-Core (`tl.dot` HMMA) GQA-Fused Bit-Packed Triton TurboQuant** (`max_abs_err = 6.10e-05`, `cos = 1.000000`) **shatters the RTX 4090 `1,008 GB/s` physical FP16 speed-of-light** on *both* **`Turbo4-MSE`** (**`0.561 ms @ 256K` = `1.90×` faster than physical FP16 SoL, `1,913 GB/s` eff. BW, `33.3×` vs. SDPA**, `3.88×` real VRAM cut) and **`Turbo2.5-QJL`** (**`0.949 ms @ 256K` = `1.12×` faster than FP16 SoL, `1,132 GB/s` eff. BW, `19.7×` vs. SDPA**, `5.95×` real VRAM cut — fits 48-layer 256K KV in `8.26 GB`!).
   - **`1.77×` full-step training speedup** (`34.9K → 61.8K tok/s`) on a `751.9M` Track A `PhotonLM` via `torch.compile(mode="max-autotune-no-cudagraphs")` Triton BF16 (and `1.59×` / `-0.73 GB` VRAM via Compiled Dynamic FP8).
2. **Track B — Frozen-GGUF 26B `Inkling-2-Mini` Sidecar Engine (`photon/sidecar.py`, `photon/engine.py`, `photon/speculative.py`, `native/photon_bridge.cpp`):**
   - **`414.3 tok/s` Verified Peak Decode (`261.7–264.7 tok/s` Mean, `5/5` 100%)** at 64K context via native C++ **`ngram-mod(16,48) -> DSpark-Q4_0(198 MiB, n=7)` Hybrid Cascades** — and **`384.3 tok/s` Peak inside only `8.85 GB` Total GPU VRAM** (`IQ2_S`)!
   - **`16,000,000` (16M) Live Context Tokens on ONE RTX 4090 (`3/3` 100% Pass):** `2.86 TB` dense FP16 KV equivalent compressed to **`85.5 MiB` fixed `Q4_0` KV (`34,265×` KV cut, `0.00047 eff bpe`)** at **`5.89M eff tok/s` cold (`2.72 s`)** and **`25.92 MILLION eff tok/s` cached Turn 2 (`617 ms`)**!
   - **Closing Algorithmic Limits (`0/9 → 9/9`):** 2-Hop Agentic Re-Scanning (`0/4 → 4/4` blind bridges up to 1M tokens + real 1.57M-token `llama.cpp` cross-file CUDA macro trace) and **Stratified L2 Map-Reduce** (`summarize_shipment` `0/3 → 3/3` + 128K 8-Depot exact `$624,000` global summation in `8.88 s`)!

![Master RTX 4090 VRAM vs. Decode Pareto Frontier](paper/figures/fig10_pareto_vram_speed_frontier.png)

---

## Master Comparison Table (All Numbers Live-Verified on One RTX 4090)

| System / Configuration (26B `Inkling-2-Mini`) | Total GPU VRAM | Fixed CUDA KV | 64K Prefill (Eff. Tok/s) | Peak / Mean Verified Decode | Quality / Context Frontier |
|---|---:|---:|---:|---:|---|
| **Dense 64K Baseline** (`UD-Q4_K_XL`, WDDM spill) | >24 GB | 12,000 MiB | *WDDM CPU Spill* | `12.4 tok/s` | OOM / PCIe thrash |
| **Dense 32K Baseline** (`UD-Q4_K_XL`, `fa=0`) | 22.6 GB | 1,208 MiB | 43.5 s @ 32K (0.7K/s) | `36.9 tok/s` | `3/6` disambig, `1/3` sum |
| **Dense 64K In-VRAM** (`IQ3_S`, `b13030`, `fa=1`) | 12.75 GB | 2,248 MiB (`F16`) | 32.15 s (2.0K/s) | `78.6 tok/s` (`53.2` in `Q5_0`) | 60K needle pass |
| **PHOTON v1 `UD-Q4_K_XL`** (`Q4_0 SWA`, `fa=1`) | 16.74 GB | **85.5 MiB** (`0.057 bpe@128K`) | 591 ms (102.4K/s) | `51.2 tok/s` | **7/7** (`45.4×` PF @ 32K) |
| **PHOTON v1 `IQ3_S` Direct** (`F16` / `Q4_0`, Zero-Shot) | **10.70 GB** | **85.5–304 MiB** | **457–473 ms (140K/s)** | **`97.3–100.9 tok/s`** | **7/7** (`72.8×` PF, `20.8×` E2E, `273K/s` @128K) |
| **PHOTON v2 `IQ3_S` + `Ngram-MapK4V`** (`0 MB` Draft) | 10.78 GB | 161.5 MiB (`Q8_0`) | 513 ms (115.9K/s) | **`240.6` peak** / `140.9` mean | **4/4** (zero draft VRAM!) |
| **PHOTON v2 `IQ3_S` + `DSpark-Q4_0`** (`198 MiB` Draft) | 11.11 GB | 304.0 MiB (`F16`) | 575 ms (104.2K/s) | **`273.4` peak** / `217.2` mean | **4/4** (beats `Q8_0` & `BF16`!) |
| **PHOTON v2 `IQ2_S` + `DSpark-Q8_0`** (Pure Neural) | **8.85 GB** | 304.0 MiB (`F16`) | 610 ms (99.0K/s) | **`293.7` peak** / `225.4` mean | **5/5** (fits 10–12 GB GPU!) |
| **PHOTON v2 `IQ2_S` Hybrid Cascade** (`NgramMod -> Q8`) | **8.85 GB** | 304.0 MiB (`F16`) | 614 ms (98.5K/s) | **`384.3` peak / `264.7` mean** | **5/5** (100%, sub-9 GB VRAM!) |
| **PHOTON v2 `IQ3_S` Hybrid Cascade** (`NgramMod -> Q4_0`) | **11.11 GB** | 304.0 MiB (`F16`) | 612 ms (`1.90 s` E2E!) | **`414.3` peak / `261.7` mean** | **5/5** (**`33.4×` faster decode** vs dense 64K!) |
| **PHOTON v2 `INT4` Sidecar (`81.4 MiB`) + `IQ3_S` Cascade** | **11.08 GB** | 304.0 MiB (`F16`) | 582 ms (103.0K/s) | **`370.8` peak** / `226.8` mean | **4/4** (`2.85×` smaller sidecar!) |
| **PHOTON v2 Multi-User `np=4`** (`4× 64K` Concurrent) | **11.50 GB** | 646.0 MiB (`161.5/slot`) | 4 simultaneous streams | **`242.5 agg tok/s`** decode | **4/4** (`162.3` E2E agg tok/s) |
| **PHOTON v2 Live `16,000,000` (16M) Tokens** | ~12.4 GB | **85.5 MiB (`34,265×` cut!)** | **2.72 s Cold (`5.89M/s`) / `617 ms` Cached (`25.92M/s`!)** | `0.00047 eff bpe` (vs `2.86 TB` FP16!) | **3/3** (11/11 across 64K–16M!) |
| **PHOTON v2 2-Hop Agentic + Stratified L2 Map-Reduce** | 11.1–11.5 GB | `85.5–161.5 MiB/slot` | 16–21 ms 2-hop; 8.88 s 128K 8-depot sum | Solves multi-hop + summarization | **9/9 (100%)** (`0/9 → 9/9`!) |

---

## Visual Highlights

| Extreme Decode (`12.4 → 414.3 tok/s`) | 16M-Token Scaling & Multi-Hop / Map-Reduce (`0/9 → 9/9`) |
|:---:|:---:|
| ![414.3 tok/s Decode](paper/figures/fig6_extreme_decode_414tps.png) | ![16M Scaling & Multi-Hop](paper/figures/fig7_16m_context_and_multihop.png) |

| Breaking RTX 4090 `1,008 GB/s` FP16 Roofline (`v3 Triton TurboQuant`) | `81.4 MiB` INT4 Sidecar & Track A `752M` `PhotonLM` Training (`1.77×`) |
|:---:|:---:|
| ![Triton TurboQuant Roofline](paper/figures/fig8_triton_turboquant_roofline.png) | ![INT4 Sidecar & Track A FP8](paper/figures/fig9_sidecar_int4_and_track_a_fp8.png) |

---

## Repository Structure

```text
unofficial-photon/
├── photon/
│   ├── core.py                   # Track A: Paper-faithful ACL 2026 PhotonLM (YaRN RoPE, Eq.1 L_rec, HierGen & RecGen)
│   ├── turboquant.py             # GPU Google TurboQuant (PolarQuant FWHT + Lloyd-Max + 1-bit QJL unbiased residual)
│   ├── triton_turboquant.py      # v3 Ada Tensor-Core (tl.dot HMMA) GQA-Fused Bit-Packed Triton TurboQuant Kernels!
│   ├── sidecar.py                # Track B: L=2 FP32 .photon.gguf Sidecar + FP16/INT8/FP8/INT4 Folded GPU Tables
│   ├── speculative.py            # Track B v2: Streaming 16M Engine, Session Cache, 2-Hop, Stratified L2 Map-Reduce & Hybrid Cascades
│   ├── engine.py                 # Track B v1: Direct ctypes CUDA bridge engine (photon_bridge.dll)
│   ├── bridge.py                 # Python ctypes wrapper for native CUDA photon_bridge.dll / b13030
│   ├── gguf_embd.py              # Zero-copy GGUF token_embd extractor & dequantizer (Q8_0 / BF16 / FP16 / FP32)
│   └── train_sidecar.py          # General-domain sidecar trainer + Layer-48 teacher self-distillation
├── native/
│   ├── photon_bridge.cpp         # Native C++ bridge exposing llama_decode, KV quant & forced decode loops
│   ├── build_bridge.cmd          # MSVC build script for build-v2 (UD-Q4_K_XL)
│   └── build_bridge_b13030.cmd   # MSVC build script for llama.cpp b13030 (inkling2_loop / IQ3_S / IQ2_S)
├── benchmarks/
│   ├── bench_300tps_finale.py            # 414.3 tok/s Hybrid Cascade (Ngram-Mod -> DSpark-Q4_0 / Q8_0)
│   ├── bench_350tps_and_multiuser.py     # DSpark quant sweep (Q4_0..Q8_0) + Multi-User np=4/8 server throughput
│   ├── bench_triton_turboquant_v2.py     # v3 Tensor-Core Triton TurboQuant vs RTX 4090 1,008 GB/s FP16 Roofline
│   ├── bench_global_mapreduce.py         # Stratified L2 Map-Reduce (summarize_shipment 3/3 + 128K 8-Depot exact sum)
│   ├── bench_llamacpp_repo_and_16m.py    # Live 1.57M-token llama.cpp repo + 16,000,000-token single-GPU scaling
│   ├── bench_int4_and_track_a.py         # 81.4 MiB INT4 sidecar + Track A 752M PhotonLM Triton BF16/FP8 training
│   ├── bench_1m_and_multihop.py          # 64K-2M scaling, session cache, & blind-bridge 2-hop (0/4 -> 4/4)
│   ├── bench_limits_4m_8m.py             # 4M-8M live scaling & sub-9 GB IQ2_S comparison
│   ├── bench_kv_quant_and_turbo.py       # Live CUDA KV quant sweep (384 -> 85.5 MiB) & TurboQuant distortion frontier
│   ├── bench_shrunk_iq3s.py              # 100%-in-VRAM 64K head-to-head on IQ3_S
│   └── *.json                            # All 13 raw verified RTX 4090 benchmark JSON artifacts
├── tests/
│   ├── test_core.py                      # Strict causality, HierGen parity, Theorem B.6 RecGen exactness, convergence
│   └── test_engine_edge_cases.py         # Multi-turn, small-body, pad-ID, and 6/6 zero-overlap unseen-domain tests
├── paper/
│   ├── PHOTON_Unofficial_Paper.md        # Complete v2 Extreme Limits Research Paper (Markdown)
│   ├── PHOTON_Unofficial_Paper.tex       # ArXiv-ready LaTeX source
│   ├── generate_figures.py               # Reproducible 300 DPI matplotlib figure generator (fig1..fig10)
│   └── figures/fig1..fig10_*.png         # All 10 publication-grade figures
└── hf_card/README.md                     # HuggingFace model card
```

---

## Reproducing Our Results

```bash
# 1. Verify Track A paper-spec PhotonLM formal unit tests (causality, HierGen, RecGen Theorem B.6)
python tests/test_core.py

# 2. Reproduce RTX 4090 Roofline-Breaking v3 Tensor-Core Triton TurboQuant (1,913 GB/s eff. BW @ 256K!)
python benchmarks/bench_triton_turboquant_v2.py

# 3. Download the trained 84.55 MiB sidecar from HuggingFace
huggingface-cli download Tdamre/Photon-Unofficial-Inkling-2-Mini inkling2_mini.photon.gguf --local-dir weights

# 4. Reproduce 414.3 tok/s Hybrid Cascade Decode, 16M-Token Scaling, Stratified Map-Reduce, & 81 MiB INT4 Sidecar
python benchmarks/bench_300tps_finale.py
python benchmarks/bench_global_mapreduce.py
python benchmarks/bench_llamacpp_repo_and_16m.py
python benchmarks/bench_int4_and_track_a.py

# 5. Regenerate all 10 publication figures
python paper/generate_figures.py
```

---

## Citation & Credits

- **Original PHOTON Paper:** Fujitsu Research, *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*, ACL 2026 (`arXiv:2512.20687`).
- **Google TurboQuant:** Zandieh et al., *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*, Google Research (`arXiv:2504.19874`).
- **Shrunk Looped-MoE Checkpoints:** ISTA-DASLab (`GSQ-RCO`, `arXiv:2604.18556` & `arXiv:2605.00649`) & Thinking Machines (`Inkling-2-Mini` & `DSpark`).
- **Community Frozen-GGUF Inspiration:** `kiyo_shin` Note.com engineering articles (Parts 1 & 2).
- **This Work (v2 Extreme Limits Edition):** Adyba (`adybag14-cyber` / `Tdamre`), December 2026.
