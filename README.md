# Unofficial PHOTON (v4 — Hyper Agent Edition)

**Breaking `907.5–927.0 tok/s` Single-Stream Coding & Hermes `write_file` Decode (`1,005.8 tok/s` Live Mid-Stream!), `100,000,000` (100M) Live Context Tokens (`156.05M eff tok/s` Cached in `13.88 GiB` Total GPU!), and `1.97×` Above the RTX 4090 `1,008 GB/s` Physical FP16 Roofline on 26B `Inkling-2-Mini`**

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
2. **Track B — Frozen-GGUF 26B `Inkling-2-Mini` Sidecar & Hyper Coding-Agent Engine (`photon/sidecar.py`, `photon/speculative.py`, `photon/server.py`, `native/photon_bridge.cpp`):**
   - **PHOTON v4 Hyper — Breaking `907.5–927.0 tok/s` Single-Stream Coding & Hermes Agent Decode on 26B `Inkling-2-Mini`:** Replacing modulo-colliding `ngram-mod` with **zero-collision `ngram-simple(n=16, m=512) -> DSpark-Q4_0(n=5, greedy)`**, raising physical & draft verification batches to **`-ub 1024 / --spec-draft-n-ubatch 1024`** (`pp512 = 2,346 tok/s`, `pp1024 = 2,923 tok/s`), and adding **Dual-Phase Coding Gear** (`temp=1.0` creative thinking → token-ID `</thinking>` switch → `temp=0.0` code/tool emission) + **JSON-Normalized Tool Mirror** (losslessly JSON-escaping raw `read_file` dumps for exact `\\n`/`\\"` token alignment inside `write_file`!) pushes **live OpenAI SSE single-stream decode** to **`927.0 tok/s`** peak (`835.4 tok/s` live SSE TypeScript edit, `82.9%` acc), **`907.5 tok/s` (`1,005.8 tok/s` mid-stream!)** on real `3,367`-token Hermes `write_file` JSON tool calls (`794.2 tok/s` right after `temp=1.0` Dual-Phase thinking!), **`550.9 tok/s`** inside a **`104,985`-token** zero-amnesia Epoch KV-hit session (`981 ms` prefill = `107K eff tok/s`), and an honest **`150.8–233.0 tok/s`** (`2.0–3.0×` baseline) on 100% pure novel from-scratch coding!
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
│   ├── sidecar.py                # Track B: L=2 FP32 .photon.gguf Sidecar + FP16/INT8/FP8/INT4 Folded GPU Tables
│   ├── speculative.py            # Track B v4: Streaming 100M Engine, Multi-Anchor L2, AST Snapping, 2-Hop, Stratified L2 MR & Cascades
│   ├── server.py                 # Live PHOTON v4 Hyper OpenAI/Hermes SSE Server (907 tok/s write_file + Dual-Phase + Epoch + 1M Roll!)
│   ├── engine.py                 # Track B v1: Direct ctypes CUDA bridge engine (photon_bridge.dll)
│   ├── bridge.py                 # Python ctypes wrapper for native CUDA photon_bridge.dll / b13030
│   ├── gguf_embd.py              # Zero-copy GGUF token_embd extractor & dequantizer (Q8_0 / BF16 / FP16 / FP32)
│   └── train_sidecar.py          # General-domain sidecar trainer + Layer-48 teacher self-distillation
├── native/
│   ├── photon_bridge.cpp         # Native C++ bridge exposing llama_decode, KV quant & forced decode loops
│   ├── build_bridge.cmd          # MSVC build script for build-v2 (UD-Q4_K_XL)
│   └── build_bridge_b13030.cmd   # MSVC build script for llama.cpp b13030 (inkling2_loop / IQ3_S / IQ2_S)
├── benchmarks/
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

## Live OpenAI / Hermes Streaming Server (`photon/server.py` — PHOTON v4 Hyper)

`photon/server.py` turns the **PHOTON v4 Hyper** engine into a drop-in **OpenAI-compatible live-streaming HTTP server** (plus a built-in dark-mode Web Chat UI with live collapsible thinking blocks & telemetry) engineered specifically for **800–927+ tok/s single-stream coding & agentic IDEs** (**Hermes**, **Cline**, **Cursor**, **OpenAI SDK**).

### Quick Start

```bash
# 1. Download the 84.55 MiB PHOTON sidecar from HuggingFace
huggingface-cli download Tdamre/Photon-Unofficial-Inkling-2-Mini inkling2_mini.photon.gguf --local-dir weights

# 2. Launch the PHOTON v4 Hyper live-streaming server on http://127.0.0.1:8088
python photon/server.py \
  --model /path/to/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  --sidecar weights/inkling2_mini.photon.gguf \
  --host 127.0.0.1 --port 8088
```

*(All PHOTON v4 Hyper flags are enabled by default: `--n-ctx 65536 --n-ubatch 1024 --spec-draft-n-ubatch 1024 --direct-threshold 24576 --budget 14336 --max-output-ceiling 1048576 --spec-type auto --spec-ngram-match 16 --spec-ngram-max 512 --spec-n-max 5 --spec-p-min 0.0 --spec-draft-sampling greedy --dual-phase-coding --coding-temp 0.0 --json-tool-mirror`. You can also set `PHOTON_BASE_MODEL`, `PHOTON_SIDECAR`, `PHOTON_DRAFT_MODEL`, and `PHOTON_LLAMA_BIN_DIR` environment variables.)*

**Endpoints:**
- **Web Chat UI (Live Streaming):** `http://127.0.0.1:8088/`
- **OpenAI / Hermes Base URL:** `http://127.0.0.1:8088/v1` (Model ID: `photon-v4-hyper-inkling-2-mini-iq3s`)
- **Agent / llama.cpp Metadata:** `/v1/models`, `/api/v1/models`, `/props`, `/v1/props`, `/health` (all advertise `context_length: 1048576`)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="photon")
stream = client.chat.completions.create(
    model="photon-v4-hyper-inkling-2-mini-iq3s",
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

### PHOTON v4 Hyper Live Benchmarks (`http://127.0.0.1:8088/v1/chat/completions`, Real Chunked SSE, 1× RTX 4090)

| Live OpenAI / Hermes Workload (`Inkling-2-Mini IQ3_S`, `n_ctx=65,536`) | Prompt Context | Output Tokens | Live Single-Stream Decode | Spec Acc | Verified Pass |
|---|---:|---:|---:|---:|:---:|
| **Surgical TypeScript Storefront Edit** (`effort=0`, `temp=0.0`, SSE) | `3,133` tok | `3,039` tok | **`835.4 tok/s`** (`927.0` peak in `q8_0` KV!) | `82.9%` | **PASS** |
| **Hermes Dual-Phase `read_file` → `temp=1.0` Think → `write_file`** *(raw file + JSON Mirror!)* | `3,617` tok | `784` think + `3,321` tool | **`794.2 tok/s`** Phase-2 (`988.6` live mid-stream!) | `70.2%` | **PASS** |
| **Hermes Turn-2 Follow-Up `write_file` Tool Call** (`effort=0`, SSE) | `7,000` tok | `3,367` tok | **`907.5 tok/s`** (**`1,005.8 tok/s`** live mid-stream!) | `79.9%` | **PASS** |
| **105K-Token Multi-Turn Agent Session** *(Epoch KV-Hit `981 ms` = `107K eff tok/s` + `write_file`!)* | **`104,985` → `16,293`** | `2,083` tok | **`550.9 tok/s`** *(Zero Amnesia `HYPERION-V4-9981`!)* | `73.2%` | **PASS** |
| **Pure Novel From-Scratch Coding** *(A* Hex Pathfinder — Zero Prompt Overlap, Honest Floor)* | `56` tok | `600` tok | **`150.8–233.0 tok/s`** *(2.0–3.0× baseline `76.4`)* | `64–67%` | **PASS** |

### How PHOTON v4 Hyper Works Under the Hood

1. **Zero-Collision `ngram-simple(16, 512) -> DSpark-Q4_0(n=5, greedy)` + `-ub 1024 / d_ub 1024`:**
   - Replaced `ngram-mod` (whose modulo hash table suffered collisions on 3K+ source files, capping edits at `495 tok/s`) with exact zero-collision **`ngram-simple(n=16, m=512)`** paired with **`DSpark-Q4_0(n=5, p_min=0.0, greedy)`** and single-pass `1024`-token target/draft verification (`-ub 1024 --spec-draft-n-ubatch 1024`).
2. **PHOTON v4 JSON-Normalized Tool Mirror (`--json-tool-mirror`, default ON):**
   - Raw `read_file` outputs contain unescaped `\n`/`"` tokens, whereas OpenAI `write_file` / `edit_file` tool calls emit JSON-escaped `\\n`/`\\"` tokens — breaking raw n-gram matching (`137.8 tok/s`). When file-writing tools are declared, PHOTON v4 deterministically JSON-normalizes raw multi-line tool dumps (`{"tool_output_format":"json_escaped","content":...}`), preserving 100% lossless text + KV-cache prefix invariance while boosting Turn-1 `write_file` by **5.8× (`137.8 → 794.2–907.5 tok/s`)**!
3. **PHOTON v4 Dual-Phase Adaptive Coding Gear (`--dual-phase-coding`, default ON):**
   - When reasoning at creative temperatures (`temp=0.7–1.0`, `effort > 0`), Phase 1 streams live `reasoning_content` at the caller's temperature and detects the exact `<|end_message|>` control token ID the instant `</thinking>` closes — immediately resuming Phase 2 (`<|content_text|>` / `<|content_invoke_tool_json|>`) in the **same live SSE stream** with KV-cache reuse at deterministic `--coding-temp 0.0`!
4. **Epoch Append-Only 3-Zone `PHOTON-AGENT` Memory + Multi-Anchor L2 Union + 4K Active-File Cap:**
   - Sessions $\le 24,576$ tokens run **100% lossless direct** (`cache_prompt=True`, lean `n_past` for higher decode speed, dropping old `reasoning_content`).
   - Above `24,576` tokens (up to `100M`), `PHOTON-AGENT` freezes a `~14.3K`-token Epoch base (Pinned Prefix `tool_declare`/system/all earlier user goals + `81.38 MiB` GPU Archive with MFlashKV-inspired Multi-Anchor L2 Union scoring + Pinned Working Tail with zero-orphan tool pairing, `1,536`-tok older-dump cap, and **`4,096`-tok active newest `read_file` cap** so files being edited are never mid-clipped!). Consecutive autonomous tool turns append strictly for **`99%+` KV cache reuse (`981 ms` prefill on `105K` sessions = `107K eff tok/s`!)**.
5. **Real-Time Chunked SSE + Exact Token-ID Parser + 1M Rolling-Thought Continuation:**
   - Streams `Transfer-Encoding: chunked` OpenAI SSE immediately (preventing 60 s IDE timeouts), parses `reasoning_content` / `content` / `tool_calls` bit-exactly across all effort levels (including `effort=0.0` native tool calls), aborts upstream GPU slots in `< 10 ms` on client disconnect, and rolls uninterrupted outputs seamlessly up to **`1,048,576` (1M) tokens** (verified across **4 continuous hops up to `96,000` tokens** in `45.8 ms` total GPU compression at flat `15.16 GiB` VRAM!).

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
