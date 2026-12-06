# Unofficial PHOTON (`Photon-unofficial`)

[![HuggingFace Model](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Tdamre%2FPhoton--Unofficial--Inkling--2--Mini-FFD21E?style=for-the-badge)](https://huggingface.co/Tdamre/Photon-Unofficial-Inkling-2-Mini)
[![Research Paper](https://img.shields.io/badge/Paper-Markdown%20%7C%20LaTeX-0072B2?style=for-the-badge)](paper/PHOTON_Unofficial_Paper.md)
[![License](https://img.shields.io/badge/License-Apache%202.0-19a34a?style=for-the-badge)](#license)

> **Hierarchical Sidecar Compression, Vertical Multi-Resolution Scanning, Google TurboQuant (`PolarQuant` + `QJL`), and Sub-Bit Quantized KV Caching for Consumer-GPU Long-Context Inference**

- **Pretrained Sidecar Weights & Model Card (HuggingFace):** **[huggingface.co/Tdamre/Photon-Unofficial-Inkling-2-Mini](https://huggingface.co/Tdamre/Photon-Unofficial-Inkling-2-Mini)** (`inkling2_mini.photon.gguf`, `84.55 MiB` FP32 GGUF)
- **Full Research Paper:** [`paper/PHOTON_Unofficial_Paper.md`](paper/PHOTON_Unofficial_Paper.md) | [`paper/PHOTON_Unofficial_Paper.tex`](paper/PHOTON_Unofficial_Paper.tex)
- **Inspired by:** Fujitsu ACL 2026 **PHOTON** (`arXiv:2512.20687`), `kiyo_shin`'s Note.com engineering reports ([Part 1](https://note.com/kiyo_shin/n/n65182286adea), [Part 2](https://note.com/kiyo_shin/n/n4a4ccdf21bfd)), Google **TurboQuant** (`arXiv:2504.19874`), and ISTA-DASLab's **GSQ-RCO** compact `Inkling-2-Mini` GGUFs (`arXiv:2604.18556`, `arXiv:2605.00649`).

![Unofficial PHOTON Dual-Track Architecture](paper/figures/fig5_architecture_pipeline.png)

---

## Headline Results (Measured Live on a Single RTX 4090)

### 1. Shrunk 10.5 GB `Inkling-2-Mini-GSQ-RCO-IQ3_S` — True 100%-in-VRAM 64K Head-to-Head (`llama.cpp b13030`)

Plugging our exact [`inkling2_mini.photon.gguf`](https://huggingface.co/Tdamre/Photon-Unofficial-Inkling-2-Mini) sidecar **zero-shot (zero retraining!)** onto ISTA-DASLab's 10.50 GB looped-MoE `IQ3_S` checkpoint (`99.2%` base benchmark retention) eliminates Windows WDDM spillover completely, enabling verified 64K baselines (`QUASAR-8841` needle verified at 60,475 tokens) and pushing 26B 128K inference into **`~10.82 GB` total GPU VRAM** (fits on a 12 GB consumer GPU!):

| Engine / KV Profile (`IQ3_S`, `10.50 GB` GPU, `fa=1`) | CUDA KV | 32K Prefill | 64K Prefill (Tok/s) | 128K Prefill (Tok/s) | 64K Decode | 64K E2E (Speedup) | 32K+60K Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline `F16` (`swa=F`)** | 2,248.0 MiB | 12,735 ms | 32,154 ms (2.0K/s) | — | 78.6/s | 33.77 s (`1.0×`) | *Ref* |
| **Baseline `Q5_0` (`swa=F`)** | 772.8 MiB | 13,180 ms | 33,257 ms (1.9K/s) | — | 53.2/s | 35.64 s (`1.0×`) | *60K Pass* |
| **Baseline `Q4_0` (`swa=F`)** | 632.2 MiB | 13,562 ms | 33,040 ms (1.9K/s) | — | 84.2/s | 34.55 s (`1.0×`) | *Ref* |
| **PHOTON `F16` (`n_ctx=2K`)** | 304.0 MiB | **455.5 ms** | **457.2 ms** (**140.0K/s**, `72.8×`) | **469.2 ms** (272.8K/s) | **100.9/s** | **1.72 s (`19.7×–20.8×`)** | **7/7** |
| **PHOTON `Q5_0` (`n_ctx=2K`)** | **104.5 MiB** | **462.4 ms** | **464.8 ms** (**137.7K/s**, `71.6×`) | **475.2 ms** (269.4K/s) | **93.1/s** | **1.83 s (`19.5×`)** | **7/7** |
| **PHOTON `Q4_0` (`n_ctx=2K`)** | **85.5 MiB** | **471.6 ms** | **473.1 ms** (**135.3K/s**, `70.3×`) | **468.8 ms** (**273.0K/s**) | **97.3/s** | **1.78 s (`19.4×–20.0×`)** | **7/7** |
| **PHOTON `Q5_0` `2×` Win (`4K`)** | 264.0 MiB | 1,024.1 ms | 1,011.8 ms (63.3K/s, `32.9×`) | 987.2 ms (129.7K/s) | 86.0/s | 2.49 s (`14.3×`) | **7/7** |

![Prefill Latency Scaling and Effective Throughput](paper/figures/fig1_scaling_speedup.png)

### 2. Native CUDA Quantized KV Cache Sweep (`UD-Q4_K_XL`) & Sub-Bit Regime (`< 0.1 bpe`)

On `Inkling-2-Mini-UD-Q4_K_XL` (16.42 GB), apples-to-apples (`swa_full=False, fa=0`) PHOTON reaches **`45.4×` faster prefill** (`43,530 ms → 959 ms`), **`14.17×` faster E2E**, **`1.46×` faster decode**, and **`-78.1%` KV** at 32K, scaling to **`602 ms` (`212,579 tok/s`)** at 128K with `fa=1`. Quantizing the bounded working KV cache pushes live 26B operation deep into the **sub-bit regime** (all profiles add a fixed `231.77 MiB` folded GPU sidecar footprint):

| PHOTON Config (`UD-Q4_K_XL`) | Fixed CUDA KV | Eff. bpe @64K / @128K | KV vs. 64K FP16 | 60K Needle PF (Tok/s) | Decode | Hard 32K+60K Score |
|---|---:|---:|---:|---:|---:|---:|
| `n_ctx=2048 F16 (fa=0)` | 384.0 MiB | 0.512 / 0.256 | -96.80% | 950 ms (63.7K/s) | 44.4/s | **7/7** |
| `n_ctx=2048 F16 (fa=1)` | 384.0 MiB | 0.512 / 0.256 | -96.80% | 619 ms (97.8K/s) | 51.8/s | **7/7** |
| `n_ctx=2048 K=Q5_0/V=F16 (fa=0)` | 258.0 MiB | 0.344 / 0.172 | -97.85% | 952 ms (63.5K/s) | 43.9/s | **7/7** |
| `n_ctx=2048 Q8_0 (fa=1)` | 204.0 MiB | 0.272 / 0.136 | -98.30% | 608 ms (99.5K/s) | 50.5/s | **7/7** |
| `n_ctx=2048 Q5_0 (fa=1)` | **132.0 MiB** | 0.176 / 0.088 | -98.90% | 616 ms (98.2K/s) | **51.7/s** | **7/7** |
| `n_ctx=2048 Q4_0 (fa=1)` | **108.0 MiB** | 0.144 / 0.072 | -99.10% | 601 ms (100.7K/s) | 50.0/s | **7/7** |
| **`n_ctx=2048 Q4_0 SWA-native (fa=1)`** | **85.5 MiB** | **0.114 / 0.057** | **-99.29%** | **591 ms (102.4K/s)** | **51.2/s** | **7/7** |
| **`n_ctx=4096 Q5_0 (2× window)`** | **264.0 MiB** | 0.352 / 0.176 | -97.80% | 1,381 ms (43.8K/s) | 40.8/s | **7/7** |
| **`n_ctx=4096 Q4_0 (2× window)`** | **216.0 MiB** | 0.288 / 0.144 | -98.20% | 1,392 ms (43.5K/s) | 41.3/s | **7/7** |

![Live CUDA KV Cache Footprint and Compound Sub-Bit Compression](paper/figures/fig2_kv_memory_subbit.png)

### 3. Google TurboQuant (`PolarQuant` + 1-Bit `QJL`) & Compound Sub-Bit `PhotonLM`

- **Heavy-Tail Outlier Immunity (`d=128`):** Uniform block-32 `Q2_0` (`2.50 bpe`) collapses (`KL = 5.14`, `cos = 0.304`), whereas **`Turbo2-MSE` (`2.12 bpe`)** achieves **`11.8×` lower KL (`0.437`, `cos = 0.785`)** and **`Turbo4-MSE` (`4.12 bpe`)** beats `Uniform Q4_0` (`4.50 bpe`) by **`3.8×`** (`KL = 0.043` vs. `0.163`).
- **Unbiased Needle-Key Retrieval via 1-Bit QJL:** On aligned high-affinity needle keys (`cos ≈ 0.85`), 1-bit QJL cuts shrinkage bias by **`14.1×`** at 2-bit (`-10.88% → +0.77%`, rel. RMSE `12.22% → 7.05%`) and **`19.6×`** at 3.5-bit (`-2.94% → +0.15%`).
- **Compound Sub-Bit `PhotonLM` (`L=2, 16× RecGen`) × TurboQuant:** Reaches **`0.105 eff bpe` (`151.7×`)** with `Turbo3-QJL`, **`0.074 eff bpe` (`215.6×`)** with `Turbo2-QJL`, and **`0.039 eff bpe` (`409.6×`)** with `Turbo1-MSE` at **`100.0%` token agreement (`KL = 0.00000`)**.

![Google TurboQuant Distortion-Rate Frontier](paper/figures/fig3_turboquant_frontier.png)

### 4. Quality Breakthrough (39 Cases: Solving Disambiguation & Synthesis)

![Quality Benchmark](paper/figures/fig4_quality_benchmark.png)

- **Short Tasks:** `6/8` vs. `6/8` baseline (exact lossless direct path when prompt `< n_ctx - 512`).
- **Single-Key & Multi-Key (4K–32K):** `9/9` & `3/3` (`100%`).
- **Similar-Info Disambiguation (4K–32K):** **`6/6` (100%)** vs. `3/6` full-context baseline and `0/9` in `kiyo_shin` Note Part 2.
- **Cross-Entity Synthesis (4K–32K):** **`3/3` (100%)** vs. `2/9` in `kiyo_shin` Note Part 2.
- **Zero-Overlap Unseen Domains (Astronomy & Botany, 4K–32K):** **`6/6` (100%)** + **`1/1`** live 60,272-token needle (`QUASAR-8841`).
- **Honest Summarization Caveat:** `0/3` vs. `1/3` baseline on 3-field shipment formatting at `reasoning_effort=0.0`, despite verified `3/3` span recall into the working window at 4K & 32K (`2/3` at 16K).

---

## Repository Layout

```text
Photon-unofficial/
├── photon/
│   ├── core.py            # Track A: Paper-faithful ACL 2026 PhotonLM (Eq.1 L_rec, YaRN, HierGen, RecGen)
│   ├── turboquant.py      # GPU Google TurboQuant (FWHT PolarQuant + Lloyd-Max + 1-bit QJL + TurboQuantKVCache)
│   ├── sidecar.py         # Track B: L=2 FP32 PhotonSidecar, folded GPU tables, bit-exact .photon.gguf I/O
│   ├── train_sidecar.py   # SVD init + Layer-48 deep teacher self-distillation + BPE surface alignment trainer
│   ├── gguf_embd.py       # Fast GPU base GGUF token_embd loader (Q8_0 compact, zero-copy BF16, fallback)
│   ├── bridge.py          # Python ctypes wrapper to native CUDA photon_bridge.dll (WeakSet safe teardown)
│   └── engine.py          # PhotonHierGenEngine (vertical L2+L1+L0 Z-score scanner + 3-cov submodular selector)
├── native/
│   ├── photon_bridge.cpp       # Zero-overhead C++ CUDA llama.dll bridge (prefill, embd, forced/greedy decode)
│   ├── build_bridge.cmd        # MSVC build script for Inkling build-v2 runtime
│   └── build_bridge_b13030.cmd # MSVC build script for upstream llama.cpp b13030+ (inkling2_loop / IQ3_S)
├── tests/
│   ├── test_core.py               # Causality (0.00e+00), HierGen parity (1.01e-06), Theorem B.6 RecGen (0.00e+00)
│   └── test_engine_edge_cases.py  # Multi-turn, small-body, pad-masking, unseen Astronomy/Botany 6/6, span recall
├── benchmarks/
│   ├── bench_speed.py             # Apples-to-apples 1K–128K speed & KV benchmark
│   ├── bench_quality.py           # 32-case + unseen long-context quality suite (sandboxed code grader)
│   ├── bench_kv_quant.py          # Part A TurboQuant/Sub-Bit + Part B live CUDA Q8/Q5/Q4 KV sweep
│   ├── bench_shrunk_64k.py        # 10.5 GB IQ3_S 100%-in-VRAM 64K head-to-head + zero-shot PHOTON suite
│   └── *_results*.json            # Raw verified benchmark JSON logs
├── paper/
│   ├── PHOTON_Unofficial_Paper.md  # Full research paper (Markdown)
│   ├── PHOTON_Unofficial_Paper.tex # Camera-ready two-column LaTeX source
│   ├── generate_figures.py         # Reproducible 300 DPI matplotlib figure generator
│   └── figures/                    # All 5 publication figures (PNG)
└── hf_card/
    └── README.md                   # Source of the HuggingFace Model Card
```

---

## Quickstart

### 1. Download Trained Sidecar Weights (from HuggingFace)

```bash
pip install -U torch numpy huggingface_hub gguf matplotlib
hf download Tdamre/Photon-Unofficial-Inkling-2-Mini inkling2_mini.photon.gguf --local-dir weights
```

### 2. Build the Native CUDA Bridge (`llama.cpp b13030+` for `IQ3_S`)

1. Download the Windows CUDA release of [`ggml-org/llama.cpp` (`b13030`+)](https://github.com/ggml-org/llama.cpp/releases) and update `BDIR` in [`native/build_bridge_b13030.cmd`](native/build_bridge_b13030.cmd).
2. Compile `native/bin/photon_bridge_b13030.dll`:
   ```cmd
   native\build_bridge_b13030.cmd
   ```

### 3. Run Inference (26B Model @ 128K Context in ~10.82 GB VRAM)

```python
import os
os.environ["PHOTON_LLAMA_BIN_DIR"] = r"C:\path\to\llama-b13030"
os.environ["PHOTON_BRIDGE_DLL"] = r"native\bin\photon_bridge_b13030.dll"

from photon.engine import PhotonHierGenEngine

engine = PhotonHierGenEngine(
    base_model_path=r"C:\path\to\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
    sidecar_gguf_path=r"weights\inkling2_mini.photon.gguf",
    n_ctx=2048,
    flash_attn=1,
    swa_full=False,
    kv_type_k="q4_0",   # 85.5 MiB fixed CUDA KV! ("q5_0" -> 104.5 MiB, "f16" -> 304.0 MiB)
    kv_type_v="q4_0",
)

out, m = engine.generate(long_prompt, max_new_tokens=128, temp=0.0)
print(f"TTFT: {m.total_prefill_ms:.1f} ms ({m.effective_prefill_tok_s:,.0f} tok/s) | Decode: {m.decode_tok_s:.1f} tok/s")
engine.close()
```

### 4. Run Verification Tests & Benchmarks

```bash
# Track A paper-spec PhotonLM formal verification (causality, HierGen parity, Theorem B.6 RecGen)
python tests/test_core.py

# Track B engine edge cases + unseen zero-overlap Astronomy/Botany domains
python tests/test_engine_edge_cases.py

# Google TurboQuant + Compound Sub-Bit RecGen + Native CUDA Q8/Q5/Q4 KV sweep
python benchmarks/bench_kv_quant.py

# 10.5 GB IQ3_S 64K in-VRAM head-to-head + zero-shot PHOTON benchmark
python benchmarks/bench_shrunk_64k.py

# Regenerate all 5 publication figures
python paper/generate_figures.py
```

---

## License

Released under the **Apache 2.0** license. Base model weights (`thinkingmachines/Inkling-2-Mini` and `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`) remain subject to their respective upstream licenses and Acceptable Use Policies.
