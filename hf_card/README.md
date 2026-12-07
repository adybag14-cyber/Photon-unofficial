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

# Unofficial PHOTON (v3 — Apogee Edition) for 26B Inkling-2-Mini (`inkling2_mini.photon.gguf`)

An **`84.55 MiB` FP32 $L=2$ hierarchical compression sidecar** (`22,161,285` parameters; `C1=16, C2=8, B=128`) — compressible at runtime down to **`81.38 MiB` total GPU VRAM (`BF16w + INT4t` group-64)** — for **[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** and zero-shot compatible across **[ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)** (`IQ3_S`, `Q2_K_XL`, `IQ2_S`) with zero retraining!

- **Full Codebase, 504 tok/s Cascades, 100M-Token Streaming, AST Snapping & v4 Triton TurboQuant:** [github.com/adybag14-cyber/Photon-unofficial](https://github.com/adybag14-cyber/Photon-unofficial)
- **Research Paper (v3 Apogee Edition):** [`paper/PHOTON_Unofficial_Paper.md`](paper/PHOTON_Unofficial_Paper.md) | [`paper/PHOTON_Unofficial_Paper.tex`](paper/PHOTON_Unofficial_Paper.tex)

![Master RTX 4090 Pareto Frontier](figures/fig10_pareto_vram_speed_frontier.png)

---

## v3 Apogee Highlights (Verified Live on One Consumer RTX 4090)

| Milestone / Operating Point | Total GPU VRAM | Fixed CUDA KV | Prefill / Context | Verified Decode Throughput | Verified Score |
|---|---:|---:|---|---:|---:|
| Dense 64K Baseline (`UD-Q4_K_XL`, WDDM spill) | >24 GB | 12,000 MiB | WDDM CPU spill | `12.4 tok/s` | — |
| **`IQ3_S` Direct PHOTON (`Q4_0` SWA-native)** | **10.70 GB** | **85.5 MiB** (`0.057 bpe@128K`) | **469 ms @ 128K (`273K tok/s`)** | `97.3–100.9 tok/s` | **7/7** |
| **`IQ3_S` + `DSpark-Q4_0` (`198 MiB` draft, Pure Neural)** | **11.11 GB** | 304.0 MiB (`F16`) | `575 ms @ 64K` | `217.2` mean / **`273.4 tok/s`** peak | **4/4** |
| **`IQ2_S` Cascade + AST Snap (`m=128`, `< 9 GB`!)** | **8.90 GB** | 336.0 MiB (`F16`) | `761 ms @ 64K` | **`285.2` mean / `475.3 tok/s` peak** | **6/6** |
| **`IQ3_S` Cascade + AST Snap (`m=128`, `INT4` Sidecar)** | **11.15 GB** | 336.0 MiB (`F16`) | `709 ms @ 64K` (`1.80 s` E2E!) | **`300.8` mean / `496.3` (`527.0`*) peak** | **6/6** |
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

## Live OpenAI / Hermes Streaming Server (`photon/server.py`)

This repo includes a drop-in **OpenAI-compatible live-streaming HTTP server + Web Chat UI** (`photon/server.py`) for **Hermes**, **Cline**, **Cursor**, and the **OpenAI SDK**:

```bash
python photon/server.py \
  --model /path/to/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  --sidecar weights/inkling2_mini.photon.gguf \
  --host 127.0.0.1 --port 8088 \
  --n-ctx 65536 --direct-threshold 36864 --budget 20480 \
  --max-output-ceiling 1048576 \
  --spec-type auto --spec-n-max 4 --spec-p-min 0.0 --spec-draft-sampling probabilistic \
  --spec-ngram-match 12 --spec-ngram-max 64 \
  --default-temp 1.0 --default-effort 0.99
```

- **Endpoints:** Web UI `http://127.0.0.1:8088/` · OpenAI/Hermes API `http://127.0.0.1:8088/v1` (Model ID `photon-v3-apogee-inkling-2-mini-iq3s`) · `/v1/models`, `/props`, `/health` (advertise `context_length: 1048576`).
- **Epoch Append-Only 3-Zone `PHOTON-AGENT` Memory (Anti-Amnesia + `45×` Faster Prefill):** Sessions $\le 36,864$ tokens run **100% lossless direct** with prefix KV reuse (`78–252 ms` prefill on `14.4K`-token Hermes tool turns, dropping past `reasoning_content` scratchpads). Above `36,864` tokens (up to `100M`), `server.py` compacts once per ~16K-token epoch into a frozen `~20.5K` base (pinning `tool_declare` + system + all earlier user turns at the prefix and newest assistant/tool turns verbatim at the tail with zero-orphan pairing + `1,536`-tok per-tool cap) and strictly appends consecutive tool turns for **`99.4%` KV cache reuse (`216–241 ms` prefill = `274K–397K eff tok/s` on `66K–86K` sessions!)**.
- **True Chunked SSE + Exact Token-ID Splitting + Instant Disconnect Abort:** Streams `reasoning_content`, `content`, and OpenAI `tool_calls` live across all reasoning efforts (including `effort=0.0`) using `Inkling-2-Mini`'s exact control token IDs, and aborts upstream GPU slots in `< 10 ms` cleanly on client disconnect.
- **PHOTON Rolling-Thought Continuation (`1M` Single-Turn Output Ceiling):** When continuous thinking or code generation reaches `n_ctx`, `server.py` compresses earlier thought onto the `81.38 MiB` GPU sidecar while pinning the last `3,072` tokens verbatim and resuming seamlessly in the same SSE stream — verified up to **`96,000` continuous tokens (`4` hops, `45.8 ms` total GPU compress)** at flat **`15.16 GiB` VRAM** (`benchmarks/flappy3d_wallclock_v2_results.json`).
- **Probabilistic `temp=1.0` Speculative Cascade (`speculative_active: true` at `65K`):** Uses `ngram-mod(12/64) -> DSpark(n=4, p_min=0.0, probabilistic)` (`204.7 tok/s` = `2.23×` baseline on `temp=1.0` TypeScript edits, `110–174 tok/s` at `37–80%` acc on `66K–86K` tool turns, and `94.6 tok/s` on creative thinking — fixing `llama.cpp b13030`'s silent disable on `p_min=0.75`).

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
