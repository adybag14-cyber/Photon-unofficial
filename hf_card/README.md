---
base_model:
  - thinkingmachines/Inkling-2-Mini
  - ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF
base_model_relation: adapter
license: apache-2.0
library_name: gguf
pipeline_tag: text-generation
language:
  - en
  - ja
tags:
  - photon
  - gguf
  - long-context
  - kv-cache-quantization
  - turboquant
  - triton
  - speculative-decoding
  - dspark
  - hiergen
  - recgen
  - inkling
  - moe
  - sub-bit-kv
---

# Unofficial PHOTON (v5 — Hyper-ZeroMat Edition) for 26B Inkling-2-Mini (`inkling2_mini.photon.gguf`)

An **`84.55 MiB` FP32 $L=2$ hierarchical compression sidecar** (`22,161,285` parameters; `C1=16, C2=8, B=128`) — compressible at runtime down to **`81.38 MiB` total GPU VRAM (`BF16w + INT4t` group-64)** — for **[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** and zero-shot compatible across **[ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)** (`IQ3_S`, `Q2_K_XL`, `IQ2_S`) with zero retraining!

- **Full Codebase, 2,128–2,847 tok/s Zero-Mat Triton-FP8 Engine, 100M-Token Streaming, AST Snapping & v4 Triton TurboQuant:** [github.com/adybag14-cyber/Photon-unofficial](https://github.com/adybag14-cyber/Photon-unofficial)
- **Research Paper (v3 Apogee Edition):** [`paper/PHOTON_Unofficial_Paper.md`](paper/PHOTON_Unofficial_Paper.md) | [`paper/PHOTON_Unofficial_Paper.tex`](paper/PHOTON_Unofficial_Paper.tex)

![Master RTX 4090 Pareto Frontier](figures/fig10_pareto_vram_speed_frontier.png)

---

## v5 Hyper-ZeroMat & v3 Apogee Highlights (Verified Live on One Consumer RTX 4090)

| Milestone / Operating Point | Total GPU VRAM | Fixed CUDA KV | Prefill / Context | Verified Decode Throughput | Verified Score |
|---|---:|---:|---|---:|---:|
| Dense 64K Baseline (`UD-Q4_K_XL`, WDDM spill) | >24 GB | 12,000 MiB | WDDM CPU spill | `12.4 tok/s` | — |
| **`IQ3_S` Direct PHOTON (`Q4_0` SWA-native)** | **10.70 GB** | **85.5 MiB** (`0.057 bpe@128K`) | **469 ms @ 128K (`273K tok/s`)** | `97.3–100.9 tok/s` | **7/7** |
| **`IQ3_S` + `DSpark-Q4_0` (`198 MiB` draft, Pure Neural)** | **11.11 GB** | 304.0 MiB (`F16`) | `575 ms @ 64K` | `217.2` mean / **`273.4 tok/s`** peak | **4/4** |
| **`IQ2_S` Cascade + AST Snap (`m=128`, `< 9 GB`!)** | **8.90 GB** | 336.0 MiB (`F16`) | `761 ms @ 64K` | **`285.2` mean / `475.3 tok/s` peak** | **6/6** |
| **`IQ3_S` Cascade + AST Snap (`m=128`, `INT4` Sidecar)** | **11.15 GB** | 336.0 MiB (`F16`) | `709 ms @ 64K` (`1.80 s` E2E!) | **`300.8` mean / `496.3` (`527.0`*) peak** | **6/6** |
| **PHOTON v4 Hyper Live Coding & Hermes SSE (`64K` `F16`)** | **17.4 GiB** | 2,368 MiB (`64K`) | `981 ms` @ `105K` Epoch (`107K/s`) | **`927.0` peak (`907.5` `write_file`, `151–233` novel!)** | **6/6** |
| **PHOTON v5 Zero-Mat `IQ3_S` Lossless (`NO-PATCH`, `L=3,K=8`)** | **17.43 GiB** | 560 MiB (`+RS512`) | `918 ms` @ 3.1K | **`2,128.4` peak / `1,420.7` mean (`174.0` novel!)** | **5/5** |
| **PHOTON v5 Zero-Mat `IQ3_S` Lossless (`+SpecPatch-v2`)** | **17.55–17.97 GiB** | 560 MiB (`+RS512`) | `888 ms` @ 3.1K | **`2,785.0` FP8 / `2,847.1` BF16 peak (`2,377.3` mean!!)** | **5/5** |
| **PHOTON v5 `PROTO-A MoE K=6` Zero-Mat FP8 (`+SpecPatch-v2`)** | **17.55 GiB** | 560 MiB (`+RS512`) | `845 ms` @ 3.1K | **`2,925.7` peak / `2,410.9` mean (`189.9` novel!)** | **5/5** |
| **PHOTON v5 Hyper-ZeroMat Live OpenAI/Hermes SSE (`64K` `F16`)** | **21.24 GiB** | 2,528 MiB (`64K`) | **`802.7 ms` @ `105K` (`130.8K/s`!)** | **`2,819.0` Live SSE (`1,763.9` Dual-Phase, `189.6` novel!)** | **7/7** |
| **PHOTON v5.5 Headless Hermes OSWorld Wall-Time (`48K` `F16`)** | **22.07 GiB** | 2,016 MiB (`48K`) | **`61–76 ms` L4 Host-RAM Prefix Restore** (`12.85K`!) | **`193–256 tok/s`** 14K tools (`195.56 s → 59.95 s` = **`3.26×`**!) | **10/10** |
| **`IQ3_S` Cascade (`Ngram-Mod m=128 -> DSpark-Q4_0`)** | **11.11 GB** | 320.0 MiB (`F16`) | `590 ms @ 64K` (`1.57 s` E2E!) | **`290.0` mean / `504.1 tok/s` peak!!** | **5/5** |
| **Multi-User `np=4` (`4× 64K` Concurrent)** | **11.50 GB** | 646.0 MiB (`161.5/slot`) | 4 simultaneous 64K users | **`242.5 agg tok/s`** decode | **4/4** |
| **Live `32M / 64M / 100,000,000` (100M!!) Tokens** | **12.4–13.9 GiB** (`nvidia-smi`!) | **85.5 MiB** (**`219,298×` cut!**) | **10.13 s Cold (`9.87M/s`) / `641 ms` Cached (`156.05M tok/s`!!)** | `0.000073 eff bpe` (`8,232×` full-state vs `17.88 TiB` FP16!) | **9/9** |
| **2-Hop (`64K–1M`), Map-Reduce (`4K–128K`), & 1.57M Repo AST** | 11.1–11.5 GB | `85.5–512 MiB` | `16–21 ms` 2-hop; `8.88 s` 128K `$624K` sum; `392 ms` 1.57M index | `197–235 tok/s` live C++ refactor | **4/4, 4/4, 4/5** |
| **v4 TC Triton `Turbo2-MSE` (`7.53×` VRAM, `6.5 GiB` @256K)** | `7.53×` less KV | `6.50 GiB` @ 256K (48L) | **`0.200 ms` @ 64K (`1.33×` SoL!) / `0.540 ms` @ 256K (`1.97×` SoL!!)** | **`1,989 GB/s` eff. BW (`34.2×` vs. SDPA)** | `err=6.1e-5` |
| **v3 TC Triton `Turbo4-MSE` / `Turbo2.5-QJL` + `PhotonLM`** | `3.88×–5.95×` cut | `8.26–12.4 GiB` @256K | **`0.561 ms` (`1.90×` SoL) / `0.949 ms` (`1.12×` SoL)** | Wired live into `PhotonLM` (`0.995–0.9998` cos) | **10/10** |
| **Ultra-Compact `INT4` Sidecar & Track A `752M` Training** | **81.38 MiB** / `4.96 GB` | Exact ACL 2026 `L=2` | **`61.8K tok/s` (`1.77×` Triton BF16)** / `55.5K` (`1.59×` FP8) | `cos_k0 = 0.9943`, `-0.73 GB` VRAM in FP8 | **PASS** |

![Breaking 504.1 tok/s Decode](figures/fig6_extreme_decode_414tps.png)
![100M Context Scaling and Algorithmic Frontiers](figures/fig7_16m_context_and_multihop.png)
![Beating the RTX 4090 Physical FP16 Roofline](figures/fig8_triton_turboquant_roofline.png)
![INT4 Sidecar & Track A 752M PhotonLM Training](figures/fig9_sidecar_int4_and_track_a_fp8.png)

---

## Model Specifications (`inkling2_mini.photon.gguf`)

| Property | Value |
|---|---|
| **Format** | Standard GGUF v3, pure **FP32** tensors (`84.55 MiB`, bit-exact `0.0e+00` round-trip) |
| **Parameters** | `22,161,285` |
| **Target Base Architecture** | `thinkingmachines/Inkling-2-Mini` (`n_embd = 2304`, `n_vocab = 201024`, zero-shot across `UD-Q4_K_XL`, `IQ3_S`, `Q2_K_XL`, `IQ2_S`) |
| **Hierarchy** | $L=2$: $C_1 = 16$, $C_2 = 8$ ($B = 128$ tokens per L2 meta-context), `d_0 = 256`, `d_1 = d_2 = 512`, `d_key = 128` |
| **Runtime Sidecar GPU VRAM** | `231.77 MiB` (`FP32w+FP16t`) $\to$ `116.65 MiB` (`BF16w+INT8/FP8t`, `cos=0.99998`) $\to$ **`81.38 MiB` (`BF16w+INT4t`, `cos=0.9943`)** |
| **Training Data Hygiene** | Strictly general-domain corpora (FineWeb-Edu, WikiText-103, FineMath) + Layer-48 teacher self-distillation + BPE bilingual surface alignment (zero benchmark leakage!) |
| **Held-Out Sidecar Metrics** | Unseen 1,024-chunk L1 Top-1 = **`100.0%`**, JA$\to$EN L0 Top-1 = **`88.9%`**, $\mathcal{L}_{\text{rec}} = 0.1616$ |

---

## Quick Start

```bash
git clone https://github.com/adybag14-cyber/Photon-unofficial.git
cd Photon-unofficial

# Download the 84.55 MiB FP32 PHOTON sidecar from this HuggingFace repo
huggingface-cli download Tdamre/Photon-Unofficial-Inkling-2-Mini inkling2_mini.photon.gguf --local-dir weights
```

Run **504 tok/s Hybrid Cascade (`Ngram-Mod m=128 -> DSpark-Q4_0`)**, **AST Code-Block Snapping**, **100M-token streaming**, **2-Hop Agentic Re-Scanning**, or **Stratified L2 Map-Reduce**:

```python
from photon.speculative import PhotonSpeculativeEngine

eng = PhotonSpeculativeEngine(
    base_model_path="Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",   # or IQ2_S.gguf (8.05 GB!)
    sidecar_gguf_path="weights/inkling2_mini.photon.gguf",
    draft_model_path="weights/drafts/dspark-Inkling-2-Mini-Q4_0.gguf",  # 198 MiB!
    spec_type="ngram-mod,draft-dspark",
    spec_draft_n_max=7,
    spec_ngram_n=16,
    spec_ngram_m=128,
    n_ctx=3072,
    kv_type_k="f16",          # 336 MiB fixed KV (or "q4_0" -> 85.5 MiB fixed KV @ n_ctx=2048!)
    kv_type_v="f16",
    table_dtype="int4",       # 81.38 MiB total sidecar VRAM (or "fp8" -> 116.65 MiB)
    sidecar_half=True,
)

# 1. Fast 1-hop speculative decode with AST code-block snapping (up to 504-527 tok/s at 64K!)
text, metrics, cache = eng.generate(long_prompt, max_new_tokens=512, return_cache=True, snap_code_blocks=True)

# 2. Ultra-compact 32M-100M live token hierarchy (13.88 GiB total GPU @ 100M, 156M eff tok/s cached!)
ultra_cache = eng.build_ultra_hierarchy_cache(prefix_toks, body_tokens_int32_np)
rec, _, scan_ms = eng.scan_ultra_hierarchy(ultra_cache, suffix_toks, query_toks)

# 3. 2-Hop Agentic Multi-Hop Re-Scan (0/4 -> 4/4 on blind bridges up to 1M tokens!)
text_mh, m_mh = eng.generate_multihop(blind_bridge_prompt, hierarchy_cache=cache)

# 4. Stratified L2 Map-Reduce (3/3 summarization + 128K global counting/summation!)
text_mr, m_mr = eng.generate_stratified_mapreduce(global_audit_prompt, n_strata=8)
```

---

## Live OpenAI / Hermes Streaming Server (`photon/server.py` — PHOTON v5 Hyper-ZeroMat)

This repo includes a drop-in in-process **OpenAI-compatible live-streaming HTTP server + Web Chat UI** (`photon/server.py`) powered by **PHOTON v5 Hyper-ZeroMat** (`2,128–2,847+ tok/s` lossless single-stream decode on a single RTX 4090!) for **Hermes**, **Cline**, **Cursor**, and **OpenAI SDK**:

```bash
# Build native/bin/photon_v5_bridge.dll (Windows, once) then launch:
native\build_v5_bridge.cmd
python photon/server.py \
  --model /path/to/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  --sidecar weights/inkling2_mini.photon.gguf \
  --host 127.0.0.1 --port 8088
```

- **Endpoints:** Web UI `http://127.0.0.1:8088/` · OpenAI/Hermes API `http://127.0.0.1:8088/v1` (Model ID `photon-v5-zeromat-inkling-2-mini-iq3s`) · `/v1/models`, `/props`, `/health` (advertise `context_length: 1048576`).
- **Zero-Materialization Triton-FP8 / BF16 Verifier (`M≤2047`) + Native Zero-Copy `DSpark-7`:** Eliminates the `157 ms/step` `[M, 200058]` logit bottleneck via zero-copy `cb_eval` D2D hidden capture into a `406.5 TFLOPS` fused Triton online-argmax kernel (`4.4–15.9 ms` total across an entire 3K-token file!). Achieves **`2,128.4 tok/s`** 100% lossless **NO-PATCH**, **`2,785–2,847 tok/s`** peak / **`2,314–2,377 tok/s`** 4-task mean lossless with `SpecPatch-v2` (**`2,925.7 tok/s`** in `PROTO-A MoE K=6`), **`2,819.0 tok/s`** live over chunked SSE (`2,988 tok/s` mid-stream!), and an honest **`175.8–189.6 tok/s`** (`2.5×` baseline) on pure novel from-scratch coding.
- **Stop-Aware Dual-Phase Coding Gear (`52.8 ms` KV Resume!) + JSON Tool Mirror:** Streams creative `temp=1.0` thinking at **`142.6 tok/s`** (`DSpark-4`), stops strictly before `<|end_message|>`, resumes Phase-2 coding gear in **`52.8 ms`** (`2` appended tokens!) to emit live `write_file` JSON at **`1,763.9 tok/s`** (`2,703 tok/s` mid-stream; `1,155.6 tok/s` combined!).
- **PHOTON v5.5 5-Level Host-RAM Prefix KV Cache + `swa_full` Multi-Turn DSpark-7 (`3.26×` Headless Hermes OSWorld Wall-Time Speedup!):** Adds an LRU-6 Host-RAM FULL-state prefix KV cache (`0 MiB` VRAM, `93/93` bit-exact parity, **`61–76 ms` restore** vs `5,400 ms` cold prefill on `12.85K`-token Hermes tool/system prefixes), `swa_full=true` on the 3-layer DSpark draft context (eliminating multi-turn SWA `seq_rm` corruption), `n_toks - 2` `n_rs_seq` boundary splitting (100% live GPU `L2` hits on every tool turn), `DSpark-7` at `temp > 0`, and zero-overhead Phase-2 tool calls — cutting 9-task real **Headless Hermes OSWorld** wall time (`10/10 PASS`, `0` loops, 100% lossless `K=8`) from **`195.56 s` → `119.98 s`** (unchanged cold `hermes.exe`, `1.63×`), **`113.28 s`** (`-Q` + `HERMES_DISABLE_LAZY_INSTALLS=1`, `10.91 s` steady-state), **`73.50 s`** (warm persistent `AIAgent` @ `temp=1.0`, `2.66×`), and **`59.95 s`** (`6.66 s/task`, **`3.26×` faster!** in `--default-temp 0.0` Single-Phase Agentic Gear) while lifting `105K` Epoch `write_file` speed to **`864.4 tok/s`**!

---

## Repository Contents

- `inkling2_mini.photon.gguf` — Trained `84.55 MiB` FP32 PHOTON sidecar GGUF
- `paper/PHOTON_Unofficial_Paper.md` & `paper/PHOTON_Unofficial_Paper.tex` — Full v3 Apogee research paper
- `figures/fig1..fig10_*.png` — All 10 publication-grade 300 DPI figures
- `benchmarks/*.json` — Complete raw verified RTX 4090 telemetry logs (all 18 JSON suites covering 64K–100M scaling, 504 tok/s cascades, AST code-block snapping, multi-user `np=4/8`, v3/v4 Tensor-Core Triton TurboQuant roofline, Stratified L2 Map-Reduce, live 1.57M `llama.cpp` repo, INT4 sidecar, Track A `752M` FP8/Triton BF16 training, and `temp=1.0` wall-clock Rolling-Thought continuation)

---

## Citation

```bibtex
@misc{adyba2026photonunofficialv3,
  title  = {Unofficial PHOTON (v3 -- Apogee Edition): Breaking 504 tok/s Decode, 100M-Token Single-GPU Context, and 1.97x Above the RTX 4090 Physical FP16 Roofline on 26B Inkling-2-Mini},
  author = {Adyba (adybag14-cyber / Tdamre)},
  year   = {2026},
  url    = {https://github.com/adybag14-cyber/Photon-unofficial}
}
```
