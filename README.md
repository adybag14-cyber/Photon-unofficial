# Unofficial PHOTON (v5 — Hyper-ZeroMat Edition)

**Shattering `2,128–2,847 tok/s` 100%-Lossless (`2,925.7 tok/s` `MoE K=6`) Single-Stream Coding & Live OpenAI/Hermes SSE Decode (`2,819.0 tok/s` Live SSE!), `100,000,000` (100M) Live Context Tokens (`156.05M eff tok/s` Cached in `13.88 GiB` Total GPU!), and `1.97×` Above the RTX 4090 `1,008 GB/s` Physical FP16 Roofline on 26B `Inkling-2-Mini`**

[![HuggingFace Model](https://img.shields.io/badge/HuggingFace-Tdamre%2FPhoton--Unofficial--Inkling--2--Mini-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Tdamre/Photon-Unofficial-Inkling-2-Mini)
[![Research Paper](https://img.shields.io/badge/Paper-PHOTON__Unofficial__Paper.md-0072B2)](paper/PHOTON_Unofficial_Paper.md)
[![LaTeX Source](https://img.shields.io/badge/LaTeX-PHOTON__Unofficial__Paper.tex-009E73)](paper/PHOTON_Unofficial_Paper.tex)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

> **Trained Sidecar Weights & Full Benchmark Suite on HuggingFace:** **[`Tdamre/Photon-Unofficial-Inkling-2-Mini`](https://huggingface.co/Tdamre/Photon-Unofficial-Inkling-2-Mini)** (`inkling2_mini.photon.gguf`, `84.55 MiB` FP32 — compresses to **`81.38 MiB` total GPU VRAM** with group-64 `INT4` folded tables!)

Inspired by Fujitsu's ACL 2026 **PHOTON** (*Parallel Hierarchical Operation for TOp-down Networks*, `arXiv:2512.20687`), Google Research's **TurboQuant** (`arXiv:2504.19874`), and `kiyo_shin`'s community Note.com studies on frozen GGUF sidecars, this repository delivers a fully audited, end-to-end verified implementation across **two unified tracks** pushed to the physical limits of a single **NVIDIA RTX 4090 (24 GB, SM_89)**:

1. **Track A — Exact ACL 2026 `PhotonLM` (`photon/core.py`), Roofline-Breaking v3/v4 Ada Tensor-Core Triton TurboQuant (`photon/triton_turboquant.py`), & RTX 4090 Training Acceleration:**
   - Exact $L$-level hierarchical encoder/decoder, Eq. 1 multi-level $\mathcal{L}_{\text{rec}}$, frequency-dependent YaRN RoPE, strict causality (`0.00e+00`), `HierGen` parity (`1.01e-06`), Theorem B.6 `RecGen` equivalence (`0.00e+00`), and **live `TritonPackedKVCache` native-GQA integration inside `PhotonLM.generate()` (`10/10` GPU tests pass; `3.88×`/`5.95×`/`7.53×` real VRAM cut @ `0.9954–0.9998` logit cosine)**.
   - **v3/v4 Ada Tensor-Core (`tl.dot` HMMA) GQA-Fused Bit-Packed Triton TurboQuant** (`max_abs_err = 6.10e-05`, `cos = 1.000000`) **shatters the RTX 4090 `1,008 GB/s` physical FP16 speed-of-light** across *three* packed kernels — with **`v4 Turbo2-MSE` (`7.53×` real VRAM cut, `6.50 GiB` for 48L @ 256K)** beating the hardware FP16 roofline starting at just **64K tokens (`0.200 ms = 1.33×` SoL, `1,345 GB/s`)** and hitting **`0.540 ms @ 256K` (`1.97×` faster than physical FP16 SoL, `1,989 GB/s` eff. BW, `34.2×` vs. SDPA!!)** alongside **`Turbo4-MSE`** (`0.561 ms = 1.90×` SoL, `1,913 GB/s`, `3.88×` VRAM) and **`Turbo2.5-QJL`** (`0.949 ms = 1.12×` SoL, `1,132 GB/s`, `5.95×` VRAM).
   - **`1.77×` full-step training speedup** (`34.9K → 61.8K tok/s`) on a `751.9M` Track A `PhotonLM` via `torch.compile(mode="max-autotune-no-cudagraphs")` Triton BF16 (and `1.59×` / `-0.73 GB` VRAM via Compiled Dynamic FP8).
2. **Track B — Frozen-GGUF 26B `Inkling-2-Mini` Sidecar & PHOTON v5 Hyper-ZeroMat Engine (`photon/v5_engine.py`, `photon/triton_fp8_verifier.py`, `native/photon_v5_bridge.cpp`, `photon/sidecar.py`, `photon/speculative.py`, `photon/server.py`):**
   - **PHOTON v5 Hyper-ZeroMat — Shattering `2,128–2,847 tok/s` 100%-Lossless Single-Stream Decode on 26B `Inkling-2-Mini` (One RTX 4090!):** Standard `llama.cpp` caps multi-token verification around `~927 tok/s` because materializing `[M, 200058]` FP32 logits writes `823 MiB` and costs `~157 ms/step` at `M=1024`. PHOTON v5 replaces `llama-server.exe` with an **in-process native C++/CUDA bridge (`native/photon_v5_bridge.cpp`)** that captures `[M, 2304]` post-`output_norm` hidden states via zero-copy `cb_eval` `cudaMemcpy(D2D)` directly into a **Zero-Materialization Fused Triton-FP8 (`406.5 TFLOPS`, `440 MiB`) / Triton-BF16 (`879 MiB`) `lm_head + Online Argmax` verifier** (`4.4–15.9 ms` TOTAL across an entire 3,078-token file!), paired with RTX 4090 SM_89 INT4 MMQ (`GGML_CUDA_MMQ_PREC=q4`, `3,880–3,961 tok/s` backbone @ `M=1024`), **Dual-Tier Speculation** (Tier-1 `PhotonCursorTrie` + Boundary-AIMD + 100%-Lossless `SpecPatch-v2` up to `M=2047` → Tier-2 Native Zero-Copy GPU `DSpark-Q4_0` `n=7`), and **0-VRAM host partial-state KV checkpoints** (`52.8 ms` Dual-Phase resume & `802.7 ms` `105K` Epoch KV hit = `130.8K eff tok/s`).
   - **Verified Live Single-Stream Results (`5/5 PASS`, 0 batching):** **`2,128.4 tok/s`** 100% lossless (`L=3, K=8`) **NO-PATCH** (`1,420.7 tok/s` 4-task mean, `17.43 GiB` VRAM); **`2,785.0 tok/s`** peak / **`2,313.6 tok/s`** 4-task mean (`ZeroMat-FP8 + SpecPatch-v2`, 100% lossless, `17.55 GiB`); **`2,847.1 tok/s`** peak / **`2,377.3 tok/s`** 4-task mean (`ZeroMat-BF16 + SpecPatch-v2`, 100.0% exact BF16 `lm_head`, `17.97 GiB`); **`2,925.7 tok/s`** peak / **`2,410.9 tok/s`** mean (`PROTO-A MoE K=6`, `5/5 PASS`); **Live OpenAI/Hermes SSE server (`n_ctx=65,536` F16 KV, `21.2 GiB`)**: **`2,819.0 tok/s`** (`2,988 tok/s` mid-stream!) on 3,079-tok multi-location edits, **`1,763.9 tok/s`** Phase-2 `write_file` JSON (`2,703 tok/s` mid-stream!) right after `142.6 tok/s` `temp=1.0` Dual-Phase thinking (`52.8 ms` KV resume!), **`746.3 tok/s`** on `105K` Epoch KV-hit (`802.7 ms` prefill!), and an honest **`175.8–189.6 tok/s`** (`2.5×` baseline) on pure novel from-scratch coding!
   - **`100,000,000` (100M!!) Live Context Tokens on ONE RTX 4090 (`9/9` = 100% Pass Across 32M, 64M, & 100M!):** `17.88 TiB` dense FP16 KV equivalent (**`228.9×` an 80 GB H100!**) served inside **`13.88 GiB` total GPU VRAM (`nvidia-smi` — >10 GB still free!)** with `85.5 MiB` fixed `Q4_0` KV (**`219,298×` KV cut, `0.000073 eff bpe`**; **`8,232×` full-state cut** incl. entire `2.06 GiB` 100M GPU index!) at **`9.87M eff tok/s` cold (`10.13 s`)** and **`156.05 MILLION eff tok/s` cached Turn 2 (`640.8 ms`)**!
   - **Closing Algorithmic & Codebase Frontiers:** 2-Hop Agentic Re-Scanning (`0/4 → 4/4` blind bridges up to 1M tokens), **Stratified L2 Map-Reduce** (`summarize_shipment` `0/3 → 3/3` + 128K 8-Depot exact `$624,000` summation in `8.88 s`), and **Language-Agnostic AST / Code-Block Boundary Span Snapping** lifting 64K full-service refactoring to **`6/6` (100%)** and quadrupling live `1,572,529`-token real `llama.cpp` C++/CUDA codebase accuracy (**`1/5 → 4/5` = 80%**, incl. blind 2-hop CUDA macro trace & live C++ refactoring at `197–235 tok/s`)!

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
| **PHOTON v3 `IQ2_S` Cascade + AST Snap (`m=128`)** | **8.90 GB** | 336.0 MiB (`F16`) | 761 ms (86K/s) | **`475.3` peak / `285.2` mean** | **6/6** (100%, sub-9 GB VRAM incl. 1,068t svc!) |
| **PHOTON v3 `IQ3_S` Cascade + AST Snap (`m=128`)** | **11.15 GB** | 336.0 MiB (`F16`) | 709 ms (`1.80 s` E2E) | **`496.3` (`527.0`* ) / `300.8` mean** | **6/6** (100%, incl. 1,073t svc @ `470.8 tok/s`!) |
| **PHOTON v3 `IQ3_S` Cascade (`m=128`, `INT4` 81 MiB)** | **11.11 GB** | 320.0 MiB (`F16`) | 590 ms (`1.57 s` E2E!) | **`504.1` peak / `290.0` mean** | **5/5** (**`40.7×` faster decode** vs dense 64K!) |
| **PHOTON v4 Hyper `IQ3_S` Live Coding & Hermes SSE** | **17.4 GiB** (`64K` `F16` KV) | 2,368 MiB (`64K`) | `981 ms` @ `105K` Epoch (`107K/s`) | **`927.0` peak (`907.5` `write_file`, `151–233` novel!)** | **6/6 Live SSE** (Dual-Phase + JSON Mirror + 105K Zero-Amnesia!) |
| **PHOTON v5 Zero-Mat `IQ3_S` Lossless (`L=3, K=8` NO-PATCH)** | **17.43 GiB** (`10K` `F16` KV) | 560 MiB (`+RS512`) | `918 ms` @ 3.1K | **`2,128.4` peak / `1,420.7` mean** (`174.0` novel) | **5/5** (Zero-Mat Triton-FP8 `M≤2047` + Native DSpark-7!) |
| **PHOTON v5 Zero-Mat `IQ3_S` Lossless (`+SpecPatch-v2`)** | **17.55–17.97 GiB** | 560 MiB (`+RS512`) | `888 ms` @ 3.1K | **`2,785.0` FP8 / `2,847.1` BF16 peak (`2,377.3` mean!!)** | **5/5** (100% Bit-Exact Target Verified; **`2,925.7` in `MoE K=6`!**) |
| **PHOTON v5 Hyper-ZeroMat Live OpenAI / Hermes SSE** | **21.24 GiB** (`64K` `F16` KV) | 2,528 MiB (`64K`) | **`802.7 ms` @ `105K` Epoch (`130.8K/s`!)** | **`2,819.0` Live SSE (`1,763.9` Dual-Phase, `189.6` novel!)** | **7/7 Live SSE** (`52.8 ms` Dual-Phase KV resume + 105K Zero-Amnesia!) |
| **PHOTON v5.5 Headless Hermes OSWorld Wall-Time** | **22.07 GiB** (`48K` `F16` KV + `swa_full` DSpark) | 2,016 MiB (`48K`) | **`61–76 ms` L4 Host-RAM Restore** (`12.85K` prefix!) | **`193–256 tok/s`** 14K tools (`2,632` live SSE; **`864` @ `105K`!**) | **10/10 OSWorld** (`195.56 s → 119.98 s` cold / **`59.95 s`** warm = **`3.26×`**!) |
| **PHOTON v2 Multi-User `np=4`** (`4× 64K` Concurrent) | **11.50 GB** | 646.0 MiB (`161.5/slot`) | 4 simultaneous streams | **`242.5 agg tok/s`** decode | **4/4** (`162.3` E2E agg tok/s) |
| **PHOTON v3 Live `32M / 64M / 100M` Tokens!** | **12.4–13.9 GiB** (`nvidia-smi`!) | **85.5 MiB (`219,298×` cut!)** | **10.13 s Cold (`9.87M/s`) / `641 ms` Cached (`156.05M/s`!!)** | `0.000073 eff bpe` (vs `17.88 TiB` FP16 = `229× H100`!) | **9/9 (100%)** (`8,232×` full-state cut!) |
| **PHOTON v3 2-Hop + Stratified MR + 1.57M Repo AST** | 11.1–11.5 GB | `85.5–512 MiB` | `16–21 ms` 2-hop; `8.88 s` 128K sum; `392 ms` 1.57M index | `197–235 tok/s` live C++ refactor | **4/4 2-Hop, 4/4 MR, 4/5 (80%) Real 1.57M Repo!** |

*\*`527.0 tok/s` verified on `ide_module_edit_64k` (`n_ctx=2560` AST snap); `504.1 tok/s` verified on `5/5` unsnapped `m=128` suite.*

---

## Visual Highlights

| Extreme Decode (`12.4 → 504.1 tok/s`, `527` AST) | `100M`-Token Scaling (`156M tok/s`) & Algorithmic Frontiers |
|:---:|:---:|
| ![504.1 tok/s Decode](paper/figures/fig6_extreme_decode_414tps.png) | ![100M Scaling & Algorithmic Frontiers](paper/figures/fig7_16m_context_and_multihop.png) |

| Breaking RTX 4090 `1,008 GB/s` FP16 Wall (`1.97×` SoL / `1,989 GB/s`!) | `81.4 MiB` INT4 Sidecar & Track A `752M` `PhotonLM` Training (`1.77×`) |
|:---:|:---:|
| ![Triton TurboQuant Roofline](paper/figures/fig8_triton_turboquant_roofline.png) | ![INT4 Sidecar & Track A FP8](paper/figures/fig9_sidecar_int4_and_track_a_fp8.png) |

---

## Repository Structure

```text
unofficial-photon/
├── photon/
│   ├── core.py                   # Track A: Paper-faithful ACL 2026 PhotonLM (YaRN, Eq.1 L_rec, HierGen/RecGen, TritonPackedKVCache)
│   ├── turboquant.py             # GPU Google TurboQuant (PolarQuant FWHT + Lloyd-Max + 1-bit QJL unbiased residual)
│   ├── triton_turboquant.py      # v3/v4 Ada TC (HMMA/QMMA) GQA-Fused Bit-Packed Triton TurboQuant (Turbo4/2.5/2) & TritonPackedKVCache
│   ├── v5_engine.py              # Track B v5: Zero-Mat Triton-FP8/BF16 + Native DSpark-7 + Cursor-Trie + SpecPatch-v2 (2K-2.85K+ tok/s!)
│   ├── triton_fp8_verifier.py    # 406.5-TFLOPS Zero-Materialization Fused Triton-FP8/BF16 lm_head + Online Argmax Verifier
│   ├── sidecar.py                # Track B: L=2 FP32 .photon.gguf Sidecar + FP16/INT8/FP8/INT4 Folded GPU Tables
│   ├── speculative.py            # Track B v4: Streaming 100M Engine, Multi-Anchor L2, AST Snapping, 2-Hop, Stratified L2 MR & Cascades
│   ├── server.py                 # Live PHOTON v5 Hyper-ZeroMat OpenAI/Hermes SSE Server (2,819 tok/s Live SSE + Dual-Phase + 105K Epoch + 1M Roll!)
│   ├── engine.py                 # Track B v1: Direct ctypes CUDA bridge engine (photon_bridge.dll)
│   ├── bridge.py                 # Python ctypes wrapper for native CUDA photon_bridge.dll / b13030
│   ├── gguf_embd.py              # Zero-copy GGUF token_embd extractor & dequantizer (Q8_0 / BF16 / FP16 / FP32)
│   └── train_sidecar.py          # General-domain sidecar trainer + Layer-48 teacher self-distillation
├── native/
│   ├── photon_v5_bridge.cpp      # Native C++/CUDA v5 bridge: cb_eval D2D hidden hook, Zero-Copy DSpark-7, & 0-VRAM KV checkpoints
│   ├── build_v5_bridge.cmd       # MSVC build script for photon_v5_bridge.dll (llama.cpp b13030)
│   ├── photon_bridge.cpp         # Native C++ bridge exposing llama_decode, KV quant & forced decode loops
│   ├── build_bridge.cmd          # MSVC build script for build-v2 (UD-Q4_K_XL)
│   └── build_bridge_b13030.cmd   # MSVC build script for llama.cpp b13030 (inkling2_loop / IQ3_S / IQ2_S)
├── benchmarks/
│   ├── bench_v5_2000tps.py               # PHOTON v5 Frontier Suite: 2,128 NO-PATCH, 2,785-2,847 Lossless (2,377 mean!), 2,926 MoE K=6!
│   ├── bench_v5_live_hermes.py           # PHOTON v5 Live OpenAI/Hermes SSE E2E (2,819 tok/s SSE, 52.8ms Dual-Phase, 130.8K/s 105K Epoch!)
│   ├── bench_v5_osworld_hermes.py        # PHOTON v5.5 Offline 10-Task OSWorld Suite via Real Headless Hermes (195.56s -> 59.95s, 3.26x!)
│   ├── hermes_warm_worker.py             # Persistent Warm Headless Hermes AIAgent JSONL Worker (eliminates 5-9s cold CLI boot!)
│   ├── bench_v4_live_hermes.py           # PHOTON v4 Live OpenAI/Hermes SSE E2E (907.5 tok/s write_file, Dual-Phase, 105K Epoch!)
│   ├── bench_v4_exact_ngram.py           # Zero-collision ngram-simple(16/512) vs ngram-mod/map-k/k4v sweep (5/5 @ 64K!)
│   ├── bench_v4_overhead_lab.py          # 927.0 tok/s peak + DSpark-5/7 & 262K-vocab logit PCIe ceiling profiling
│   ├── bench_v4_backend_sampling.py      # GPU --backend-sampling (-bs) sweep (846.9 tok/s write_file, 233.0 tok/s pure novel!)
│   ├── bench_phase5_500tps.py            # 504.1 tok/s Hybrid Cascade (m=128) + pp128 verify ceiling (1,865 tok/s)
│   ├── bench_phase5_64m_limit.py         # Live 32M / 64M / 100,000,000-token single-GPU scaling (9/9 PASS, 156M eff tok/s!)
│   ├── bench_phase5_triton_v4.py         # v4 TC Turbo2-MSE (1.97x FP16 SoL, 1,989 GB/s, 7.53x VRAM) & FP8-QMMA kernels
│   ├── bench_phase5_ast_codebase.py      # Language-agnostic AST code-block snapping (64K 6/6 @ 301 tok/s + 1.57M llama.cpp 4/5!)
│   ├── bench_flappy3d_v2.py              # Wall-clock temp=1.0 3D HTML coding & Option #2 Rolling-Thought vs Baseline GGUF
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
│   └── *.json                            # All 18 raw verified RTX 4090 benchmark JSON artifacts
├── tests/
│   ├── test_core.py                      # 10/10 GPU suite: causality, HierGen, RecGen Thm B.6, & PhotonLM+TritonPackedKVCache
│   └── test_engine_edge_cases.py         # Multi-turn, small-body, pad-ID, and 6/6 zero-overlap unseen-domain tests
├── paper/
│   ├── PHOTON_Unofficial_Paper.md        # Complete v3 Apogee Research Paper (Markdown)
│   ├── PHOTON_Unofficial_Paper.tex       # ArXiv-ready LaTeX source
│   ├── generate_figures.py               # Reproducible 300 DPI matplotlib figure generator (fig1..fig10)
│   └── figures/fig1..fig10_*.png         # All 10 publication-grade figures
└── hf_card/README.md                     # HuggingFace model card
```

---

## Live OpenAI / Hermes Streaming Server (`photon/server.py` — PHOTON v5 Hyper-ZeroMat)

`photon/server.py` serves the **PHOTON v5 Hyper-ZeroMat** engine directly in-process (zero `llama-server.exe` HTTP loopback!) as a drop-in **OpenAI-compatible live-streaming HTTP server** + built-in dark-mode Web Chat UI engineered for **`2,000–2,850+ tok/s` single-stream coding & agentic IDEs** (**Hermes**, **Cline**, **Cursor**, **OpenAI SDK**).

### Quick Start

```bash
# 1. Download the 84.55 MiB PHOTON sidecar from HuggingFace
huggingface-cli download Tdamre/Photon-Unofficial-Inkling-2-Mini inkling2_mini.photon.gguf --local-dir weights

# 2. (Windows, once) Build native/bin/photon_v5_bridge.dll against llama.cpp b13030
native\build_v5_bridge.cmd

# 3. Launch the PHOTON v5 Hyper-ZeroMat live-streaming server on http://127.0.0.1:8088
python photon/server.py \
  --model /path/to/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  --sidecar weights/inkling2_mini.photon.gguf \
  --host 127.0.0.1 --port 8088
```

*(All PHOTON v5 Hyper-ZeroMat flags are enabled by default: `--engine v5 --verifier fp8 --n-ctx 65536 --n-ubatch 2048 --n-rs-seq 512 --spec-n-max 7 --spec-patch --direct-threshold 24576 --budget 14336 --max-output-ceiling 1048576 --dual-phase-coding --coding-temp 0.0 --json-tool-mirror`. Pass `--verifier bf16` for 100.0% exact BF16 `lm_head`, `--no-spec-patch` for pure cursor-trie `2,128 tok/s` mode, `--override-experts 6` for experimental `2,926 tok/s` `MoE K=6`, or `--engine v4` to use the legacy `llama-server` backend.)*

**Endpoints:**
- **Web Chat UI (Live Streaming):** `http://127.0.0.1:8088/`
- **OpenAI / Hermes Base URL:** `http://127.0.0.1:8088/v1` (Model ID: `photon-v5-zeromat-inkling-2-mini-iq3s`)
- **Agent / llama.cpp Metadata:** `/v1/models`, `/api/v1/models`, `/props`, `/v1/props`, `/health` (all advertise `context_length: 1048576`)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="photon")
stream = client.chat.completions.create(
    model="photon-v5-zeromat-inkling-2-mini-iq3s",
    messages=[{"role": "user", "content": "Design a 3D physics loop in vanilla JS."}],
    temperature=1.0,
    extra_body={"reasoning_effort": "xhigh"},  # none|minimal|low|medium|high|xhigh (0.0..0.99)
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta
    if getattr(delta, "reasoning_content", None):
        print(delta.reasoning_content, end="", flush=True)
    if delta.content:
        print(delta.content, end="", flush=True)
```

### PHOTON v5 Hyper-ZeroMat Frontier & Live SSE Benchmarks (1× RTX 4090, 100% Single-Stream)

#### A. 5-Task Full-Length Frontier (`benchmarks/bench_v5_2000tps.py` -> `phase7_v5_2000tps_frontier.json`)

| PHOTON v5 Engine Mode (`Inkling-2-Mini IQ3_S`, `M≤2047`) | VRAM | `py_service_edit` (1.7K) | `ts_storefront_edit` (3.0K) | `ts_multiloc_6edits` (3.1K) | `hermes_write_file` (3.4K) | 4-Task Coding Mean | Pure Novel Floor (0 overlap) | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **Lossless `L=3, K=8` ZeroMat-FP8 + DSpark-7 `[NO-PATCH]`** | `17.43 GiB` | `1,399.0 tok/s` | **`2,128.4 tok/s`** | `1,011.9 tok/s` | `1,143.6 tok/s` | **`1,420.7 tok/s`** | `174.0 tok/s` | **5/5** |
| **Lossless `L=3, K=8` ZeroMat-FP8 + DSpark-7 + `SpecPatch-v2`** | `17.55 GiB` | `2,650.8 tok/s` | `2,776.0 tok/s` | **`2,785.0 tok/s`** | `1,042.7 tok/s` | **`2,313.6 tok/s`** | `175.8 tok/s` | **5/5** |
| **Lossless `L=3, K=8` ZeroMat-BF16 + DSpark-7 + `SpecPatch-v2`** | `17.97 GiB` | `2,836.9 tok/s` | `2,768.5 tok/s` | **`2,847.1 tok/s`** | `1,056.9 tok/s` | **`2,377.3 tok/s`** | `176.5 tok/s` | **5/5** |
| **Experimental `PROTO-A MoE K=6` ZeroMat-FP8 + `SpecPatch-v2`** | `17.55 GiB` | `2,863.9 tok/s` | `2,912.3 tok/s` | **`2,925.7 tok/s`** | `941.8 tok/s` | **`2,410.9 tok/s`** | `189.9 tok/s` | **5/5** |

#### B. Live OpenAI / Hermes Chunked SSE Server (`http://127.0.0.1:8088`, `n_ctx=65,536` F16 KV, `21.24 GiB` VRAM)

| Live OpenAI / Hermes Workload (`photon-v5-zeromat-inkling-2-mini-iq3s`) | Prompt Context | Output Tokens | Live Single-Stream Decode | Spec Acc | Verified Pass |
|---|---:|---:|---:|---:|:---:|
| **Surgical TypeScript Storefront Edit** (`effort=0`, `temp=0.0`, SSE) | `3,142` tok | `3,038` tok | **`2,695.8–2,784.9 tok/s`** (`2.13 s` total E2E!) | `99.7%` | **PASS** |
| **Multi-Location 6-Edit Refactor** (`effort=0`, `temp=0.0`, SSE) | `3,137` tok | `3,079` tok | **`2,819.0 tok/s`** (**`2,988.0`** live mid-stream, `2.04 s` E2E!) | `99.8%` | **PASS** |
| **Hermes Dual-Phase `read_file` → `temp=1.0` Think → `write_file`** | `3,617` tok | `161` think + `3,316` tool | **`1,763.9 tok/s`** Phase-2 (**`2,703`** mid-stream; **`52.8 ms`** KV resume; `142.6` think; **`1,155.6` combined!**) | `75.1%` | **PASS** |
| **Hermes Turn-2 Follow-Up `write_file` Tool Call** (`effort=0`, SSE) | `7,032` tok | `3,372` tok | **`1,316.3 tok/s`** (`1,657.5 tok/s` live mid-stream!) | `69.6%` | **PASS** |
| **105K-Token Multi-Turn Agent Session** *(Epoch KV-Hit `802.7 ms` = `130.8K eff tok/s`!)* | **`104,985` → `16,293`** | `2,084` tok | **`746.3 tok/s`** *(99.99% KV hit `14,322/14,324` + Zero Amnesia!)* | `55.2%` | **PASS** |
| **Pure Novel From-Scratch Coding** *(A* Hex Pathfinder — 0 Overlap, Honest Floor)* | `56` tok | `600` tok | **`189.6 tok/s`** *(2.5× baseline `76.4`)* | `59.2%` | **PASS** |

#### C. PHOTON v5.5 Headless Hermes OSWorld Offline Wall-Time Suite (`benchmarks/bench_v5_osworld_hermes.py` -> `phase8_v55_hermes_walltime_opt.json`)

Real end-to-end wall-clock timing across **8 official `xlang-ai/OSWorld` OS tasks + multi-turn `--resume` code debug/edit/test + 15K-chat/background-title/xhigh KV-integrity regression**, executed via the real installed **Hermes Agent** (all 18 `hermes-cli` tools, real bash `terminal` tool, `--reasoning medium`, 100% lossless `K=8` `Inkling-2-Mini IQ3_S`, `0` loops):

| Headless Hermes Track (`10/10 PASS`, `loops=False`, 100% Lossless `K=8`) | Tasks 1–9 Wall-Clock | Mean / Task | Steady-State (T2–9) | Speedup vs Baseline | Notes |
|---|---:|---:|---:|---:|---|
| **Baseline PHOTON v5** (`cold-stock` `hermes.exe`) | `195.56 s` | `21.73 s` | `21.83 s` | `1.00×` | Cold `13.5K` prefill (`5.4 s/task`) + `swa_full=false` DSpark degradation + `hermes_bootstrap` |
| **PHOTON v5.5 Track 1A** (`cold-stock`, unchanged `hermes.exe` CLI!) | **`119.98 s`** | **`13.33 s`** | `13.42 s` | **`1.63×`** | Pure server speedup: L4 Host-RAM prefix cache (`61–76 ms` restore!), `dft_ctx swa_full=true`, `DSpark-7` `temp>0`, `n_toks-2` `n_rs_seq` boundary, zero-overhead Phase-2 |
| **PHOTON v5.5 Track 1B** (`cold-fast`: `HERMES_DISABLE_LAZY_INSTALLS=1` + `-Q`) | **`113.28 s`** | **`12.59 s`** | **`10.91 s`** | **`1.73×`** (`2.00×` steady) | Official Hermes env + quiet flag cuts `hermes_bootstrap` (`5.27 s → 0.15 s`) & Rich UI |
| **PHOTON v5.5 Track 2A** (`warm-hermes` persistent `AIAgent`, exact `temp=1.0`) | **`73.50 s`** | **`8.17 s`** | **`7.57 s`** | **`2.66×`** | Eliminates repeated Python/OpenAI/Pydantic/toolset cold-boot via `benchmarks/hermes_warm_worker.py` |
| **PHOTON v5.5 Track 2B** (`warm-hermes`, `--default-temp 0.0` Single-Phase) | **`65.26 s`** cold / **`59.95 s`** warm | **`6.66 s`** | **`6.57 s`** | **`3.26×`** | Single-phase deterministic agentic gear (`193–256 tok/s` at 14K context; explicit `temp=1.0` requests like Task 10 `xhigh` & Web UI still run at `temp=1.0`!) |

*(Live SSE coding regression re-verified on the exact same v5.5 server: **`2,631.8 tok/s`** 6-edit refactor, **`1,671.6 tok/s`** Dual-Phase `write_file`, **`864.4 tok/s`** `105K` Epoch `write_file` up from `746.3 tok/s`, and **`186.8 tok/s`** pure novel floor — `7/7 PASS`!)*

### How PHOTON v5 Hyper-ZeroMat Works Under the Hood

1. **Zero-Materialization Fused Triton-FP8 / BF16 `lm_head + Online Argmax` (`photon/triton_fp8_verifier.py` + `native/photon_v5_bridge.cpp`):**
   - Eliminates the `~157 ms/step` `[M, 200058]` FP32 logit bottleneck by hooking post-`output_norm` `[M, 2304]` hidden states via zero-copy `cb_eval` `cudaMemcpy(D2D)` directly into a fused `406.5 TFLOPS` Triton-FP8 (or 100.0% exact BF16) online-argmax kernel — reducing total `lm_head` verification over an entire 3,078-token file to **`4.4–15.9 ms`** while enabling `GGML_CUDA_MMQ_PREC=q4` (`3,880–3,961 tok/s` backbone @ `M=1024`).
2. **Dual-Tier Speculation: `PhotonCursorTrie` + Boundary-AIMD + Lossless `SpecPatch-v2` → Native Zero-Copy `DSpark-7`:**
   - **Tier-1 (`temp <= 0.0`, `M <= 2047`):** Cursor-local 4-token re-lock + source-scoped unique-5 lock + EOF/hotspot Boundary-AIMD (`n_rs_seq=512` zero-replay ring) + optional 100%-bit-exact lossless `SpecPatch-v2` (applies literal, return-field, interface-field, and array-property edits strictly to an in-memory draft shadow buffer — never touching the prompt, KV cache, or target weights; every emitted token is verified bit-exact by the full 48-layer model!).
   - **Tier-2 (`novel/edit/preamble` + `temp > 0.0` thinking):** Native zero-copy GPU `DSpark-Q4_0` (`llama_set_embeddings_layer_inp_dev` + `llama_batch_ext_add_embd_row` + `ctx_other`) running full `block_size=8` (`n_draft=7`, `175–190 tok/s` greedy novel; `n_draft=4`, `142.6 tok/s` exact-distribution `temp=1.0` thinking).
3. **0-VRAM Host Partial-State KV Checkpoints + Stop-Aware Dual-Phase Resume (`52.8 ms`!) + JSON Tool Mirror:**
   - `pv5_dspark_step` halts strictly before `<|end_message|>` during Phase-1 `temp=1.0` thinking so Phase-2 coding gear appends just 2 bridge tokens (`52.8 ms` KV resume → `1,763.9–2,703 tok/s` `write_file`!).
   - Sizable prefills save a 0-VRAM host partial-state checkpoint (`SWA + Recurrent`) right before the 2 trailing opener tokens, delivering **`99.99%` KV cache hits (`14,322 / 14,324` cached, `802.7 ms` prefill = `130.8K eff tok/s`!)** on `105K`-token `PHOTON-AGENT` Epoch sessions!
4. **Epoch Append-Only 3-Zone `PHOTON-AGENT` Memory + Multi-Anchor L2 Union + 1M Rolling-Thought Continuation:**
   - Sessions $\le 24,576$ tokens run 100% lossless direct; above `24,576` tokens (up to `100M`), the `81.38 MiB` INT4-folded GPU sidecar freezes a `~14.3K` Epoch base with pinned system/user goals and unclipped `4K` active `read_file` dumps, while Rolling-Thought Continuation extends uninterrupted outputs up to **`1,048,576` (1M) tokens** at flat VRAM!

| Run (`Inkling-2-Mini IQ3_S`, `temp=1.0`, `seed=42`, `n_ctx=32,768`) | Effort | Wall-Clock | Output Tok | Decode Speed | Roll Hops | Peak VRAM | Offline 3D HTML (`node --check`) |
|---|---|---:|---:|---:|---:|---:|---|
| **PHOTON v3 Apogee** (`n=4, p_min=0.75`) | `medium (0.7)` | **`138.77 s`** | `12,480` | `90.1 tok/s` | `1` | `15.00 GiB` | **PASS** (`746` L / `25.7 KB`, 0 JS errors) |
| **PHOTON Option #2 Forced 4K Roll** | `medium (0.7)` | **`124.80 s`** | `11,001` | **`91.4 tok/s`** | **`3`** (`10.9 ms` comp @ Hop 3) | `15.02 GiB` | Complete (`663` L / `22.8 KB`, 1 typo) |
| **Baseline Plain GGUF** *(No PHOTON, No Spec)* | `medium (0.7)` | `160.13 s` | `14,681` | `91.8 tok/s` | `1` | `14.39 GiB` | Complete (`752` L / `26.4 KB`, 1 typo) |
| **PHOTON Option #2 Rolling (`1M` ceiling)** | `xhigh (0.99)` | `1,131.43 s` *(96K cap)* | **`96,000`** | `85.5 tok/s` (`94.6` post-Hop 4) | **`4`** (`45.8 ms` total comp) | **`15.16 GiB`** *(flat!)* | Rolled `2.95×` past 32K (stayed in thinking) |
| **Baseline Plain GGUF** *(No PHOTON, No Spec)* | `xhigh (0.99)` | `382.99 s` *(hit 32K wall)* | `32,525` | `85.0 tok/s` | `1` | `14.35 GiB` | **Truncated at 32K** (`0 B` HTML) |

---

## Reproducing Our Results

```bash
# 1. Verify Track A paper-spec PhotonLM + TritonPackedKVCache unit tests (10/10 GPU pass!)
python tests/test_core.py

# 2. Reproduce RTX 4090 Roofline-Breaking v3/v4 Tensor-Core Triton TurboQuant (1,989 GB/s eff. BW @ 256K!)
python benchmarks/bench_triton_turboquant_v2.py
python benchmarks/bench_phase5_triton_v4.py

# 3. Download the trained 84.55 MiB sidecar from HuggingFace
huggingface-cli download Tdamre/Photon-Unofficial-Inkling-2-Mini inkling2_mini.photon.gguf --local-dir weights

# 4. Reproduce 504.1 tok/s Decode, 100M-Token Single-GPU Scaling, AST Code-Block Snapping, & Stratified Map-Reduce
python benchmarks/bench_phase5_500tps.py
python benchmarks/bench_phase5_64m_limit.py
python benchmarks/bench_phase5_ast_codebase.py
python benchmarks/bench_global_mapreduce.py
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
- **This Work (v3 Apogee Edition):** Adyba (`adybag14-cyber` / `Tdamre`), December 2026.
