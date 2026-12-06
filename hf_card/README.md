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

# Unofficial PHOTON (v2 — Extreme Limits Edition) for 26B Inkling-2-Mini (`inkling2_mini.photon.gguf`)

An **`84.55 MiB` FP32 $L=2$ hierarchical compression sidecar** (`22,161,285` parameters; `C1=16, C2=8, B=128`) — compressible at runtime down to **`81.38 MiB` total GPU VRAM (`BF16w + INT4t` group-64)** — for **[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** and zero-shot compatible across **[ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)** (`IQ3_S`, `Q2_K_XL`, `IQ2_S`) with zero retraining!

- **Full Codebase, Speculative Cascade Engine, v3 Tensor-Core Triton TurboQuant & Benchmarks:** [github.com/adybag14-cyber/Photon-unofficial](https://github.com/adybag14-cyber/Photon-unofficial)
- **Research Paper (v2 Extreme Limits Edition):** [`paper/PHOTON_Unofficial_Paper.md`](paper/PHOTON_Unofficial_Paper.md) | [`paper/PHOTON_Unofficial_Paper.tex`](paper/PHOTON_Unofficial_Paper.tex)

![Master RTX 4090 Pareto Frontier](figures/fig10_pareto_vram_speed_frontier.png)

---

## v2 Extreme Limits Highlights (Verified Live on One Consumer RTX 4090)

| Milestone / Operating Point | Total GPU VRAM | Fixed CUDA KV | Prefill / Context | Verified Decode Throughput | Verified Score |
|---|---:|---:|---|---:|---:|
| Dense 64K Baseline (`UD-Q4_K_XL`, WDDM spill) | >24 GB | 12,000 MiB | WDDM CPU spill | `12.4 tok/s` | — |
| **`IQ3_S` Direct PHOTON (`Q4_0` SWA-native)** | **10.70 GB** | **85.5 MiB** (`0.057 bpe@128K`) | **469 ms @ 128K (`273K tok/s`)** | `97.3–100.9 tok/s` | **7/7** |
| **`IQ3_S` + `DSpark-Q4_0` (`198 MiB` draft, Pure Neural)** | **11.11 GB** | 304.0 MiB (`F16`) | `575 ms @ 64K` | `217.2` mean / **`273.4 tok/s`** peak | **4/4** |
| **`IQ2_S` + `DSpark-Q8_0` (`Pure Neural`, `< 9 GB`!)** | **8.85 GB** | 304.0 MiB (`F16`) | `610 ms @ 64K` | `225.4` mean / **`293.7 tok/s`** peak | **5/5** |
| **`IQ2_S` Hybrid Cascade (`Ngram-Mod -> DSpark-Q8_0`)** | **8.85 GB** | 304.0 MiB (`F16`) | `614 ms @ 64K` | **`264.7` mean / `384.3 tok/s` peak** | **5/5** |
| **`IQ3_S` Hybrid Cascade (`Ngram-Mod -> DSpark-Q4_0`)** | **11.11 GB** | 304.0 MiB (`F16`) | `612 ms @ 64K` (`1.90 s` E2E!) | **`261.7` mean / `414.3 tok/s` peak!!** | **5/5** |
| **Multi-User `np=4` (`4× 64K` Concurrent)** | **11.50 GB** | 646.0 MiB (`161.5/slot`) | 4 simultaneous 64K users | **`242.5 agg tok/s`** decode | **4/4** |
| **Live `16,000,000` (16M) Token Scaling** | ~12.4 GB | **85.5 MiB** (**`34,265×` KV cut!**) | **2.72 s Cold (`5.89M/s`) / `617 ms` Cached (`25.92M tok/s`!)** | `0.00047 eff bpe` (vs. `2.86 TB` FP16!) | **3/3** |
| **Blind-Bridge 2-Hop (`64K–1M`) & Map-Reduce (`4K–128K`)** | 11.1–11.5 GB | `85.5–161.5 MiB/slot` | 16–21 ms cached 2-hop; 8.9 s 128K 8-depot sum | Solves `summarize_shipment` `3/3` + 128K `$624K` sum | **9/9** |
| **v3 Tensor-Core Triton TurboQuant (`Hq=24, Hkv=8, d=128`)** | `3.88×–5.95×` less KV | `8.26 GB` @ 256K (`T2.5`) | **`0.561 ms` @ 256K (`1.90×` faster than `1,008 GB/s` FP16 SoL!)** | **`1,913 GB/s` eff. BW (`33.3×` vs. SDPA)** | `err=6.1e-5` |
| **Ultra-Compact `INT4` Folded Sidecar** | **81.38 MiB** (`2.85×` cut!) | 304.0 MiB (`F16`) | `cos_k0 = 0.9943`, `0.59 ms` 64K lookup | **`370.8 tok/s` peak** live 64K verified | **4/4** |
| **Track A `751.9M` `PhotonLM` RTX 4090 Training** | `4.96–5.17 GB` | Exact ACL 2026 `L=2` | **`61.8K tok/s` (`1.77×` Triton BF16)** / `55.5K` (`1.59×` FP8) | `-0.73 GB` VRAM in Dynamic FP8 | `ΔL=0.002` |

![Breaking 414.3 tok/s Decode](figures/fig6_extreme_decode_414tps.png)
![16M Context Scaling and Multi-Hop/Map-Reduce](figures/fig7_16m_context_and_multihop.png)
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

Run **414 tok/s Hybrid Cascade (`Ngram-Mod -> DSpark-Q4_0`)**, **16M-token streaming**, **2-Hop Agentic Re-Scanning**, or **Stratified L2 Map-Reduce**:

```python
from photon.speculative import PhotonSpeculativeEngine

eng = PhotonSpeculativeEngine(
    base_model_path="Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",   # or IQ2_S.gguf (8.05 GB!)
    sidecar_gguf_path="weights/inkling2_mini.photon.gguf",
    draft_model_path="weights/drafts/dspark-Inkling-2-Mini-Q4_0.gguf",  # 198 MiB!
    spec_type="ngram-mod,draft-dspark",
    spec_draft_n_max=7,
    spec_ngram_n=16,
    spec_ngram_m=48,
    n_ctx=2048,
    kv_type_k="f16",          # 304 MiB fixed KV (or "q4_0" -> 85.5 MiB fixed KV!)
    kv_type_v="f16",
    table_dtype="int4",       # 81.38 MiB total sidecar VRAM (or "fp8" -> 116.65 MiB)
    sidecar_half=True,
)

# 1. Fast 1-hop speculative decode (up to 414.3 tok/s at 64K-16M context!)
text, metrics, cache = eng.generate(long_prompt, max_new_tokens=512, return_cache=True)

# 2. Instant cached Turn 2+ (0.0 ms re-compress -> up to 25.92M eff tok/s at 16M!)
text2, m2 = eng.generate(followup_prompt, hierarchy_cache=cache)

# 3. 2-Hop Agentic Multi-Hop Re-Scan (0/4 -> 4/4 on blind bridges up to 1M tokens!)
text_mh, m_mh = eng.generate_multihop(blind_bridge_prompt, hierarchy_cache=cache)

# 4. Stratified L2 Map-Reduce (3/3 summarization + 128K global counting/summation!)
text_mr, m_mr = eng.generate_stratified_mapreduce(global_audit_prompt, n_strata=8)
```

---

## Repository Contents

- `inkling2_mini.photon.gguf` — Trained `84.55 MiB` FP32 PHOTON sidecar GGUF
- `paper/PHOTON_Unofficial_Paper.md` & `paper/PHOTON_Unofficial_Paper.tex` — Full v2 Extreme Limits research paper
- `figures/fig1..fig10_*.png` — All 10 publication-grade 300 DPI figures
- `benchmarks/*.json` — Complete raw verified RTX 4090 telemetry logs (all 13 JSON suites covering 64K–16M scaling, 414 tok/s cascades, multi-user `np=4/8`, v3 Tensor-Core Triton TurboQuant roofline, Stratified L2 Map-Reduce, live 1.57M `llama.cpp` repo, INT4 sidecar, and Track A `752M` FP8/Triton BF16 training)

---

## Citation

```bibtex
@misc{adyba2026photonunofficialv2,
  title  = {Unofficial PHOTON (v2 -- Extreme Limits Edition): Breaking 414 tok/s Decode, 16M-Token Single-GPU Context, and the RTX 4090 Physical FP16 Roofline on 26B Inkling-2-Mini},
  author = {Adyba (adybag14-cyber / Tdamre)},
  year   = {2026},
  url    = {https://github.com/adybag14-cyber/Photon-unofficial}
}
```
