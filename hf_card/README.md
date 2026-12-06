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
  - hiergen
  - recgen
  - inkling
  - moe
  - sub-bit-kv
---

# Unofficial PHOTON Sidecar for Inkling-2-Mini (`inkling2_mini.photon.gguf`)

An **`84.55 MiB` FP32 $L=2$ hierarchical compression sidecar** (`22,161,285` parameters; `C1=16, C2=8, B=128`) for **[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (and zero-shot compatible with **[ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)** `IQ3_S`), inspired by Fujitsu's ACL 2026 **PHOTON** (`arXiv:2512.20687`) and `kiyo_shin`'s community Note.com engineering reports.

- **Full Codebase, Engine, TurboQuant & Benchmarks:** [github.com/adybag14-cyber/Photon-unofficial](https://github.com/adybag14-cyber/Photon-unofficial)
- **Research Paper:** [`paper/PHOTON_Unofficial_Paper.md`](paper/PHOTON_Unofficial_Paper.md) | [`paper/PHOTON_Unofficial_Paper.tex`](paper/PHOTON_Unofficial_Paper.tex)

![Architecture Overview](figures/fig5_architecture_pipeline.png)

---

## Highlights (Measured Live on a Single RTX 4090)

| Operating Configuration | Base Model Size | Fixed CUDA KV | Sidecar+Folded VRAM | 64K Prefill (Tok/s) | 128K Prefill (Tok/s) | Decode | Hard 32K+60K Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`UD-Q4_K_XL` + PHOTON (`F16`, `fa=0`)** | 16.42 GB | 264.0 MiB (`swa=F`) | 231.8 MiB | 968 ms (66.1K/s) | 964 ms (132.8K/s) | 53.9/s | **7/7** |
| **`UD-Q4_K_XL` + PHOTON (`F16`, `fa=1`)** | 16.42 GB | 384.0 MiB (`swa=T`) | 231.8 MiB | 607 ms (105.4K/s) | 602 ms (212.6K/s) | 55.2/s | **7/7** |
| **`UD-Q4_K_XL` + PHOTON (`Q5_0`, `fa=1`)** | 16.42 GB | **132.0 MiB** | 231.8 MiB | 616 ms (98.2K/s) | — | 51.7/s | **7/7** |
| **`UD-Q4_K_XL` + PHOTON (`Q4_0 SWA`, `fa=1`)** | 16.42 GB | **85.5 MiB** (`0.057 bpe@128K`) | 231.8 MiB | **591 ms** (102.4K/s) | — | 51.2/s | **7/7** |
| **`UD-Q4_K_XL` + PHOTON `2×` Window (`4K Q4_0`)** | 16.42 GB | **216.0 MiB** (`2×` budget!) | 231.8 MiB | 1,392 ms (43.5K/s) | — | 41.3/s | **7/7** |
| **`IQ3_S` Zero-Shot + PHOTON (`F16`, `b13030`)** | **10.50 GB** | 304.0 MiB | 231.8 MiB | **457 ms** (**140.0K/s**, `72.8×` PF / `20.8×` E2E) | **469 ms** (**272.8K/s**) | **100.9/s** | **7/7** |
| **`IQ3_S` Zero-Shot + PHOTON (`Q4_0`, `b13030`)** | **10.50 GB** | **85.5 MiB** (`~10.82 GB` total!) | 231.8 MiB | **473 ms** (**135.3K/s**, `70.3×` PF / `20.0×` E2E) | **469 ms** (**273.0K/s**) | **97.3/s** | **7/7** |

> **12 GB Consumer GPU Unlock:** `Inkling-2-Mini-GSQ-RCO-IQ3_S` (`10.50 GB` GPU weights, 99.2% base retention) + `inkling2_mini.photon.gguf` folded sidecar (`231.8 MiB`) + `Q4_0` fixed KV (`85.5 MiB`) fits 26B-parameter **128K-context inference** in **`~10.82 GB` total GPU VRAM** at **`97.3 tok/s` decode** and **`469 ms` TTFT**!

![Prefill Latency and Effective Throughput](figures/fig1_scaling_speedup.png)

---

## Model Specifications (`inkling2_mini.photon.gguf`)

| Property | Value |
|---|---|
| **Format** | Standard GGUF v3, pure **FP32** tensors (`84.55 MiB`, bit-exact `0.0e+00` round-trip) |
| **Parameters** | `22,161,285` |
| **Target Base Architecture** | `thinkingmachines/Inkling-2-Mini` (`n_embd = 2304`, `n_vocab = 201024`, works across `inkling2` & `inkling2_loop` quants!) |
| **Hierarchy** | $L=2$: `C1 = 16` (L0→L1), `C2 = 8` (L1→L2), total stride `B = 128`, sidecar width `d = 512` |
| **Initialization** | SVD of RMS-normalized base `token_embd.weight` (`2304 → 512`) |
| **Training Objective** | Multi-level reconstruction ($\alpha_{\text{rec}}=0.35$) + **Layer-48 deep teacher self-distillation** + BPE surface-form EN/JA alignment on local general corpora (FineWeb-Edu, WikiText-103, FineMath; zero benchmark overlap!) |
| **Held-Out Sidecar Metrics** | `L_rec = 0.1616`, Unseen 1,024-chunk L1 Retrieval Top-1 = **`100.0%`**, Held-out JA→EN L0 Top-1 = **`88.9%`** |
| **Compression Throughput** | **`7.01 ms`** for 64K tokens (`9.13M tok/s`) on RTX 4090 with folded FP16 lookup tables |

---

## KV Quantization & Google TurboQuant Sub-Bit Results

![KV Footprint and Sub-Bit Frontier](figures/fig2_kv_memory_subbit.png)

1. **Native CUDA Quantized KV (26B live):** Compressing the bounded working KV cache from `384.0 MiB` (`F16`) down to **`85.5 MiB`** (`Q4_0 SWA-native`) drives effective precision to **`0.114 bpe @ 64K`** and **`0.057 bpe @ 128K`** (`-99.29%` vs. dense 64K FP16) with **`7/7`** accuracy on 32K+60K tasks.
2. **Google TurboQuant (`arXiv:2504.19874`) in `photon/turboquant.py`:** On heavy-tail outlier `d=128` attention, `Turbo2-MSE` (`2.12 bpe`) achieves **`11.8×` lower KL** than uniform block-32 `Q2_0` (`0.437` vs. `5.141`), while 1-bit **QJL** slashes aligned needle-key shrinkage bias by **`14.1×`** (`-10.88% → +0.77%`). Composing paper-spec `PhotonLM RecGen` (`16×`) × `Turbo2-QJL` / `Turbo1-MSE` achieves **`0.074 eff bpe` (`215.6×`)** and **`0.039 eff bpe` (`409.6×`)** at `100.0%` token agreement.

![TurboQuant Frontier](figures/fig3_turboquant_frontier.png)

---

## Quality Evaluation (39 Cases: Transformer vs. Unofficial PHOTON)

![Quality Benchmark](figures/fig4_quality_benchmark.png)

| Category | Note Part 2 Ref | Full-Context Transformer | Unofficial PHOTON (Ours) |
|---|---:|---:|---:|
| Short Code / Math / JA (8) | — | **6/8** | **6/8** (exact direct path) |
| Single-Key Retrieval 4K–32K (9) | 100% | **9/9** | **9/9** |
| Multi-Key Retrieval 4K–32K (3) | 100% | **3/3** | **3/3** |
| **Similar-Info Disambiguation (6)** | **0/9 (0%)** | 3/6 (50%) | **6/6 (100%)** |
| **Cross-Entity Synthesis (3)** | **2/9 (22%)** | **3/3** | **3/3 (100%)** |
| Summarization 4K–32K (3)\* | 1/3 | 1/3 | 0/3\* |
| **Zero-Overlap Unseen Domains (6)** | — | — | **6/6 (100%)** |
| **Live 60,272-Token Needle (1)** | — | **1/1** (`IQ3_S`) | **1/1 (100%)** (`453–644 ms`) |

*\*Summarization caveat: Span-recall auditing confirms PHOTON retrieves **3/3** required facts at 4K & 32K (2/3 at 16K), while base `Inkling-2-Mini` at `reasoning_effort=0.0` omits 1 field during bullet formatting.*

---

## Quickstart

```bash
# 1. Clone the engine repository
git clone https://github.com/adybag14-cyber/Photon-unofficial.git
cd Photon-unofficial

# 2. Download this sidecar GGUF (84.55 MiB)
hf download Tdamre/Photon-Unofficial-Inkling-2-Mini inkling2_mini.photon.gguf --local-dir weights

# 3. Download a base Inkling-2-Mini GGUF (recommended: 10.5 GB IQ3_S with llama.cpp b13030+)
hf download ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF --include "*IQ3_S.gguf" --local-dir models
```

```python
import os
os.environ["PHOTON_LLAMA_BIN_DIR"] = r"path/to/llama-b13030"
os.environ["PHOTON_BRIDGE_DLL"] = r"native/bin/photon_bridge_b13030.dll"

from photon.engine import PhotonHierGenEngine

engine = PhotonHierGenEngine(
    base_model_path="models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
    sidecar_gguf_path="weights/inkling2_mini.photon.gguf",
    n_ctx=2048,
    flash_attn=1,
    swa_full=False,
    kv_type_k="q4_0",   # 85.5 MiB fixed CUDA KV! (or "q5_0" -> 104.5 MiB)
    kv_type_v="q4_0",
)

response, metrics = engine.generate(long_64k_prompt, max_new_tokens=128, temp=0.0)
print(f"TTFT: {metrics.total_prefill_ms:.1f} ms ({metrics.effective_prefill_tok_s:,.0f} tok/s)")
print(f"Decode: {metrics.decode_tok_s:.1f} tok/s | KV: {metrics.cuda_kv_mib:.1f} MiB")
engine.close()
```

---

## Limitations & Scope

- **Sidecar Scanner vs. Scratch-Pretrained PHOTON Backbone:** This sidecar powers a hierarchical compression + vertical multi-resolution scanning engine over a frozen GGUF Transformer (`Track B`). For tasks that require simultaneous holistic aggregation across every single sentence in a 128K document without query-localizable anchors, full-context attention (or expanding to `n_ctx=4096` with `Q4_0`/`Q5_0`) is recommended. The GitHub repo also provides `photon/core.py`, a complete paper-faithful ACL 2026 `PhotonLM` (`Track A`) with `HierGen`/`RecGen` and `TurboQuantKVCache` for end-to-end training.
- **Total Memory Accounting:** Total GPU residency equals base weights + fixed CUDA KV (`85.5–384.0 MiB`) + folded GPU sidecar tables (`231.77 MiB`).

## Files in This Repository

- `inkling2_mini.photon.gguf` — Trained FP32 $L=2$ PHOTON sidecar weights (`84.55 MiB`).
- `paper/PHOTON_Unofficial_Paper.md` & `paper/PHOTON_Unofficial_Paper.tex` — Complete research paper.
- `figures/` — All 5 publication figures (`300 DPI PNG`).
- `benchmarks/` — Raw verified JSON logs (`speed_results_final.json`, `quality_results.json`, `kv_quant_results.json`, `shrunk_iq3s_64k_results.json`).

## License & Citation

Sidecar code, weights, and paper are released under **Apache 2.0** (matching `thinkingmachines/Inkling-2-Mini`; its Acceptable Use Policy applies when using base weights).

```bibtex
@misc{unofficial_photon_2026,
  title  = {Unofficial PHOTON: Hierarchical Sidecar Compression, Vertical Multi-Resolution Scanning, and Sub-Bit Quantized KV Caching for Consumer-GPU Long-Context Inference},
  author = {Adyba},
  year   = {2026},
  url    = {https://github.com/adybag14-cyber/Photon-unofficial},
  note   = {Model weights: https://huggingface.co/Tdamre/Photon-Unofficial-Inkling-2-Mini}
}
```
