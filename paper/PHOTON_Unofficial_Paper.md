# Unofficial PHOTON: Hierarchical Sidecar Compression, Vertical Multi-Resolution Scanning, and Sub-Bit Quantized KV Caching for Consumer-GPU Long-Context Inference

**Author:** Adyba (`adybag14-cyber` / `Tdamre`)  
**Repository:** [github.com/adybag14-cyber/Photon-unofficial](https://github.com/adybag14-cyber/Photon-unofficial)  
**Model Weights:** [huggingface.co/Tdamre/Photon-Unofficial-Inkling-2-Mini](https://huggingface.co/Tdamre/Photon-Unofficial-Inkling-2-Mini)  
**Date:** December 6, 2026  

---

## Abstract

Standard Transformer inference suffers from quadratic prefill latency $\mathcal{O}(T^2)$ and linear Key-Value (KV) cache memory growth $\mathcal{O}(T)$, creating a severe deployment bottleneck on 12–24 GB consumer GPUs. Inspired by Fujitsu's ACL 2026 **PHOTON** architecture (*Parallel Hierarchical Operation for TOp-down Networks*, `arXiv:2512.20687`) and the community engineering study by `kiyo_shin` adapting PHOTON concepts to frozen GGUF weights, we design, audit, and empirically evaluate **Unofficial PHOTON** across two unified tracks:

1. **Track A — Paper-Faithful `PhotonLM` (`HierGen` & `RecGen`) with Compound Sub-Bit Google TurboQuant:** We implement an exact ACL 2026 $L$-level hierarchical autoregressive language model incorporating full multi-level reconstruction regularization ($\mathcal{L}_{\text{rec}}$ across $l=1 \dots L$), frequency-dependent YaRN RoPE, strict causality verification ($0.00 \times 10^0$ leak), exact training-vs-`HierGen` parity ($1.01 \times 10^{-6}$ FP32), and Theorem B.6 `RecGen` equivalence ($0.00 \times 10^0$ max difference). Composing `PhotonLM` `RecGen` ($16\times$ token-axis compression) with our GPU implementation of Google **TurboQuant** (`arXiv:2504.19874`: two-stage Randomized Fast Walsh-Hadamard Transform + optimal Lloyd-Max Gaussian codebooks + 1-bit QJL unbiased inner-product residual correction) pushes KV caches deep into the **sub-bit regime** — down to **`0.074` effective bits/element (`215.6×` vs. flat FP16) with `Turbo2-QJL`** and **`0.039` effective bits/element (`409.6×`) with `Turbo1-MSE`** at `100.0%` token agreement. On realistic heavy-tail outlier `d=128` attention, `Turbo2-MSE` reduces softmax KL divergence by **`11.8×`** over uniform block-32 `Q2_0` (`0.437` vs. `5.141`), while 1-bit QJL cuts high-affinity needle-key inner-product shrinkage bias by **`14.1×`** (`-10.88%` → `+0.77%`).
2. **Track B — Frozen-GGUF Hierarchical Sidecar Engine (`inkling2_mini.photon.gguf`) + Quantized CUDA KV Caching + Zero-Shot Looped-MoE Transfer:** For pretrained 26B-parameter **`Inkling-2-Mini`** models on a single RTX 4090 (24 GB), we train an **`84.55 MiB` FP32 $L=2$ hierarchical sidecar** ($C_1=16, C_2=8, B=128$; `22.16M` params; `231.77 MiB` total GPU footprint with folded lookup tables) via SVD-initialized embeddings, Layer-48 deep teacher self-distillation, and BPE surface-form alignment. Coupled with a **vertical multi-resolution Z-score outlier scanner** ($L2+L1+L0$), 4-token phrase queries, and **3-coverage submodular span selection** over a native CUDA `llama.dll` C++ bridge (`photon_bridge.dll`), Unofficial PHOTON compresses 64K tokens in **`7.01 ms`** (`9.13M tok/s`) and achieves:
   - **On `Inkling-2-Mini-UD-Q4_K_XL` (16.4 GB, apples-to-apples `fa=0`):** **`45.4×` faster prefill** (`43,530 ms` → `959 ms`), **`14.17×` faster end-to-end latency**, **`1.46×` faster decode**, and **`-78.1%` CUDA KV memory** at 32K; scaling to **`602 ms` (`212,579 tok/s`)** at 128K with `fa=1` inside the bounded `n_ctx=2048` window.
   - **Native CUDA Quantized KV Sweep (26B live):** Compressing the bounded working KV cache from `F16` (`384.0 MiB`) → `Q8_0` (`204.0 MiB`) → `Q5_0` (`132.0 MiB`) → `Q4_0` (`108.0 MiB`) → **`Q4_0` SWA-native (`85.5 MiB` fixed, `0.114` eff bpe @ 64K / `0.057` eff bpe @ 128K, `-99.29%` vs. 64K FP16)** maintains a **`7/7` (100%) score** across 32K multi-key, disambiguation, cross-entity synthesis, zero-overlap unseen domains, and 60K needle retrieval in **`591 ms`** (`102,367 tok/s`). Expanding to a **`2×` larger working window (`n_ctx=4096`)** with `Q4_0`/`Q5_0` requires only **`216–264 MiB`** (still `31%–44%` *less* KV VRAM than `F16` `n_ctx=2048`) while preserving **`7/7`**.
   - **Zero-Shot Transfer to Shrunk 10.5 GB `Inkling-2-Mini-GSQ-RCO-IQ3_S` (`llama.cpp b13030`):** Plugging our exact `inkling2_mini.photon.gguf` sidecar onto ISTA-DASLab's 10.5 GB looped-MoE quant (`99.2%` base benchmark retention) with **zero retraining** unlocks true **100%-in-VRAM 64K head-to-head benchmarking** (zero Windows WDDM paging), achieving **`70.3×–72.8×` faster 64K prefill** (`32.15–33.26 s` → **`457–473 ms`**, **`135K–140K tok/s`**), **`19.5×–20.8×` faster end-to-end latency**, **`273,028 tok/s` at 128K**, **`97–101 tok/s` decode**, and **`7/7` accuracy** in just **`~10.82 GB` total GPU VRAM** — enabling 26B 128K inference on a 12 GB consumer GPU.
   - **Quality Breakthrough Over Prior Unofficial Attempts:** Solves the failure modes documented in `kiyo_shin`'s Note Part 2 (`0/9` disambiguation, `2/9` cross-entity synthesis), achieving **`6/6` (100%)** on similar-information disambiguation (outperforming full-context `UD-Q4_K_XL` at `3/6`), **`3/3` (100%)** on cross-entity synthesis, **`6/6` (100%)** on zero-overlap unseen Astronomy/Botany domains, and **`1/1`** on live 60,272-token unseen needle retrieval.

![Unofficial PHOTON Dual-Track Architecture](figures/fig5_architecture_pipeline.png)

---

## 1. Introduction & Motivation

Long-context reasoning over 32K–128K+ tokens has become a foundational workload for code synthesis, document auditing, and agentic pipelines. Yet autoregressive Transformers incur two orthogonal costs that scale unfavorably on single-GPU consumer hardware (12–24 GB VRAM):

1. **Quadratic Prefill Compute ($\mathcal{O}(T^2)$) & Memory-Bandwidth-Bound Decode:** Processing 64K tokens on a 26B-parameter model requires tens of seconds of Time-To-First-Token (TTFT), and every subsequent generated token must stream gigabytes of KV state across memory bandwidth.
2. **Linear KV Cache Growth ($\mathcal{O}(T)$) & Windows WDDM Spillover:** On a 48-layer, 8-KV-head, $d=128$ model such as `Inkling-2-Mini`, an uncompressed FP16 KV cache occupies `187.5 MiB` per 1,024 tokens (`12,000 MiB` at 64K; `24,000 MiB` at 128K when `swa_full=True`). Paired with a 16.4 GB `UD-Q4_K_XL` weight file on a 24 GB RTX 4090 under Windows WDDM, dense 64K prefill silently overflows into host RAM over PCIe, stalling compute rather than raising a clean CUDA OOM.

Two recent lines of research offer complementary leverage:
- **Token-Axis Hierarchical Compression (PHOTON, ACL 2026):** Rather than attending densely over all flat tokens, PHOTON builds an $L$-level hierarchy of latent states compressed by stride factors $C_1, \dots, C_L$ ($B = \prod_{l=1}^L C_l$) via bottom-up chunk encoders and reconstructs local token spans top-down in parallel (`HierGen` and recursive `RecGen`), bounding global context length by $T/B$.
- **Precision-Axis Quantization (GGML Block KV & Google TurboQuant, 2025–2026):** Rather than storing 16-bit floats per KV element, block-wise integer formats (`Q8_0`, `Q5_0`, `Q4_0`) and data-oblivious orthogonal rotation quantizers (**TurboQuant**: PolarQuant + 1-bit QJL) shrink precision to 2–5 bits/element with near-lossless attention fidelity.

In parallel, community work by `kiyo_shin` demonstrated that a lightweight FP32 `.photon.gguf` sidecar attached to a frozen GGUF `Inkling-2-Mini` runtime can cap CUDA KV memory at a constant **`384.0 MiB`** (`n_ctx=2048`, `swa_full=True`) with flat TTFT up to 128K — while candidly documenting severe retrieval gaps on similar-information disambiguation (`0/9`) and cross-entity synthesis (`2/9`).

**Contributions.** This work bridges formal PHOTON theory, practical frozen-GGUF systems engineering, ultra-low-bit KV quantization, and compact looped-MoE weight compression:
1. We implement and formally verify a paper-faithful PyTorch `PhotonLM` (`photon/core.py`) with exact multi-level $\mathcal{L}_{\text{rec}}$, frequency-dependent YaRN RoPE, `HierGen`/`RecGen`, and a drop-in GPU **Google TurboQuant** KV cache (`photon/turboquant.py`), demonstrating **compound sub-bit compression down to `0.039–0.121` eff bpe**.
2. We build a zero-overhead native CUDA C++ bridge (`native/photon_bridge.cpp` → `photon_bridge.dll` & `photon_bridge_b13030.dll`) and an **`84.55 MiB` FP32 `.photon.gguf` sidecar** (`photon/sidecar.py`, `photon/train_sidecar.py`) trained with SVD-initialized input projections, Layer-48 deep teacher distillation, and BPE surface-form bilingual alignment.
3. We introduce **vertical multi-resolution Z-score outlier scanning** ($L2+L1+L0$), 4-token phrase-window query encoding, and **3-coverage submodular span selection** (`photon/engine.py`), raising disambiguation from `0/9` (prior Note baseline) to **`6/6` (100%)** and cross-entity synthesis from `2/9` to **`3/3` (100%)** without any task-specific regex rules or token-ID string hacks.
4. We push the system along two new frontiers: (i) **native CUDA quantized KV caches (`Q8_0`/`Q5_0`/`Q5_1`/`Q4_0`)** down to **`85.5 MiB` fixed KV** (`0.057` eff bpe @ 128K) and expanded `2×` windows (`n_ctx=4096`) in `216–264 MiB`; and (ii) **zero-shot transfer** of the exact same sidecar onto ISTA-DASLab's **`10.50 GB` `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`** looped MoE (`llama.cpp b13030`), unlocking true 100%-in-VRAM 64K head-to-head benchmarks (`72.8×` faster prefill, `20.8×` faster E2E, `273K tok/s` at 128K, `~10.82 GB` total GPU VRAM).
5. We subject the entire codebase to an adversarial peer audit (via Codex CLI `gpt-6.2-astra`), fix every mathematical, memory-safety, and benchmarking defect discovered, and report all caveats transparently.

---

## 2. Architecture & Mathematical Formulation

### 2.1 Track A: Paper-Faithful ACL 2026 `PhotonLM` (`photon/core.py`)

Given an input token sequence $x^{(0)} = (x_1^{(0)}, \dots, x_T^{(0)}) \in \mathbb{R}^{T \times d}$ and $L$ hierarchical levels with chunk compression factors $(C_1, \dots, C_L)$ and total stride $B = \prod_{l=1}^L C_l$:

1. **Bottom-Up Hierarchical Encoder:** At each level $l \in \{1, \dots, L\}$, non-overlapping chunks of $C_l$ states from level $l-1$ are processed by causal Transformer blocks and pooled into level-$l$ latent states $z^{(l)} \in \mathbb{R}^{(T/\prod_{j=1}^l C_j) \times d}$. Strictly causal shifting guarantees that decoding chunk $i$ at level $l-1$ conditions *only* on strictly prior latent contexts $z_{<i}^{(l)}$.
2. **Top-Down Parallel Local Decoder & Full Eq. 1 Reconstruction Loss:** Each level-$l$ state $z_i^{(l)}$ is expanded by a learned converter of length $K_l$ into conditioning prefixes for local chunk generation at level $l-1$. Training jointly optimizes token cross-entropy and multi-level latent reconstruction across *all* levels $l = 1 \dots L$:
   $$\mathcal{L}_{\text{PHOTON}} = \mathcal{L}_{\text{token}} + \alpha_{\text{rec}} \sum_{l=1}^{L} \frac{1}{N_l} \sum_{i=1}^{N_l} \left\| \hat{x}_i^{(l-1)} - \operatorname{sg}\!\left(x_i^{(l-1)}\right) \right\|_2^2$$
   where $\operatorname{sg}(\cdot)$ denotes stop-gradient (or joint regularization when enabled) and level $l=1$ reconstructs token-level embeddings while higher levels reconstruct latent chunk representations.
3. **True Frequency-Dependent YaRN RoPE:** For context extension by scale $s = L_{\text{target}} / L_{\text{base}}$, rather than uniform linear position interpolation (which smears high-frequency local attention), each rotary dimension pair $j$ with wavelength $\lambda_j = 2\pi \theta^{2j/d}$ receives a smooth ramp blend $\gamma_j = \operatorname{clip}\!\left(\frac{r_j - \alpha}{\beta - \alpha}, 0, 1\right)$ where $r_j = L_{\text{base}} / \lambda_j$, interpolating low-frequency dimensions by $1/s$ while preserving unscaled high-frequency wavelengths, paired with attention temperature scaling $\sqrt{1 + 0.1 \ln s}$.
4. **Theorem B.6 `RecGen` Equivalence:** In `HierGen`, the global context maintains KV states at top level $L$ while local decoders generate $C_l$-length chunks in parallel. In `RecGen`, recursively feeding top-level latent predictions reduces global KV cache length by $B = \prod_{l=1}^L C_l$ while remaining mathematically equivalent to full hierarchical rollout when level states match.

**Formal Verification (`tests/test_core.py`):**
- Strict causality (perturbing any future token $t' > t$): max logit perturbation = **`0.00e+00`** (exact zero).
- Exact FP32 `forward()` vs. `HierGen` autoregressive parity: max difference = **`1.01e-06`** (machine epsilon).
- Theorem B.6 `RecGen` exactness for both $L=2$ and $L=1$: max difference = **`0.00e+00`**; `5.00×` global KV reduction with **`100.0%`** token agreement.
- 45-step end-to-end training convergence: $\mathcal{L}_{\text{token}}: 5.000 \to 0.004$, $\mathcal{L}_{\text{rec}}: 1.9533 \to 0.0227$.

---

### 2.2 Google TurboQuant (`arXiv:2504.19874`) & Compound Sub-Bit KV Compression

Flat low-bit KV quantizers (e.g., uniform block-32 `Q4_0` or `Q2_0`) degrade sharply below 4 bits because Transformer Key tensors exhibit massive channel-wise outliers ($5\times\text{–}10\times$ larger variance in fixed feature channels), wasting dynamic range across every block.

We implement **Google TurboQuant** on GPU (`photon/turboquant.py`) as a two-stage, **zero-calibration, data-oblivious** quantizer:

1. **Stage 1 — PolarQuant (Two-Stage Randomized Fast Walsh-Hadamard Transform + Optimal Lloyd-Max):**
   Given a head vector $x \in \mathbb{R}^d$ ($d=128$), we separate its Euclidean norm $\rho = \|x\|_2$ (stored in FP16) to obtain unit-sphere vector $u = x / \rho \in \mathbb{S}^{d-1}$, and apply an $\mathcal{O}(d \log d)$ orthonormal Randomized Hadamard Transform (RHT):
   $$y = \mathbf{H}\mathbf{D}_2\mathbf{H}\mathbf{D}_1 u, \qquad \mathbf{D}_1, \mathbf{D}_2 = \operatorname{diag}(\pm 1)$$
   Because RHT is orthonormal ($\langle Rx, Ry\rangle = \langle x, y\rangle$) and spreads channel outliers isotropically across all $d$ coordinates, each rotated coordinate follows a Beta distribution tightly concentrated around $\mathcal{N}(0, 1/d)$. We quantize each coordinate using the exact optimal **Lloyd-Max** scalar centroids $c_k^{(b)} / \sqrt{d}$ for $\mathcal{N}(0, 1)$ at $b \in \{1, 2, 3, 4\}$ bits (using `2^b` centroids and midpoint boundaries via `torch.bucketize`).
2. **Stage 2 — 1-Bit QJL Unbiased Inner-Product Residual Estimator (Key Cache):**
   MSE-optimal Lloyd-Max quantization systematically shrinks reconstructed vectors toward zero ($\mathbb{E}[\|\hat{u}_{\text{mse}}\|^2] = 1 - D_{\text{mse}} < 1$), creating a **negative inner-product bias** on aligned high-affinity query-key pairs (such as retrieval needles). Following TurboQuant Algorithm 2, we encode the residual $r = u - \hat{u}_{\text{mse}}$ using a 1-bit Quantized Johnson-Lindenstrauss (QJL) sign sketch $z = \operatorname{sign}(\mathbf{S} r) \in \{-1, +1\}^d$ (with i.i.d. $\mathbf{S}_{ij} \sim \mathcal{N}(0, 1)$) plus FP16 residual norm $\|r\|_2$:
   $$\widehat{\langle q, k \rangle} = \rho_k \left\langle \mathbf{R} q, \hat{y}_{\text{mse}} \right\rangle + \sqrt{\frac{\pi}{2}}\,\frac{\rho_k \|r\|_2}{d} \left\langle \mathbf{S} q, z \right\rangle$$
   This estimator satisfies $\mathbb{E}[\widehat{\langle q, k \rangle}] = \langle q, k \rangle$ identically (zero inner-product bias for softmax attention!).
3. **Compound Sub-Bit Regime:** Because PHOTON compresses along the **sequence axis** (factor $B$) while TurboQuant / GGML KV quantization compresses along the **element precision axis** ($16 \to b$ bits), their compression ratios **multiply**:
   $$b_{\text{eff}} = \frac{b_{\text{kv}}}{B} \quad (\text{or } 16 \cdot \frac{\text{KV}_{\text{PHOTON}}}{\text{KV}_{\text{flat FP16}}(T)})$$
   driving effective storage strictly below `0.10 bits/element` without collapsing retrieval accuracy.

---

### 2.3 Track B: Frozen-GGUF Sidecar & Vertical Multi-Resolution Scanner (`photon/sidecar.py`, `photon/engine.py`)

When the base LLM is a frozen 26B GGUF checkpoint (`Inkling-2-Mini`, $d_{\text{base}}=2304$, $V=201{,}024$, 48 virtual layers, 24 Q-heads / 8 KV-heads, hybrid 5:1 SWA-1024 + global attention), we cannot backpropagate through 26B quantized weights on a single 24 GB GPU. Instead, we design an **`84.55 MiB` FP32 `.photon.gguf` sidecar** (`22,161,285` parameters, hidden width $d_s = 512$, $L=2$ with $C_1=16, C_2=8 \Rightarrow B=128$):

- **Avoiding Sidecar Representation Collapse (Key Engineering Lesson):** Early random-projection training with $\alpha_{\text{rec}}=1.5$ collapsed chunk latents (`0.0%` held-out L1 retrieval, `5.6%` bilingual alignment). We eliminated collapse via four architectural fixes:
  1. **SVD Initialization of `in_proj` ($2304 \to 512$):** Computed directly from the base model's RMS-normalized `token_embd.weight` so epoch 0 begins with maximum-variance semantic geometry.
  2. **Shift-Invariant Pooling + Learned Positional Residual:** Prevents chunk-boundary phase shifts from scrambling cosine similarity when facts cross 16-token boundaries.
  3. **Residual Retrieval Keys (`a1 + 0.5 * x1`) + Balanced $\alpha_{\text{rec}}=0.35$:** Preserves crisp lexical/entity discriminability while still learning abstract semantic groupings.
  4. **Folded GPU Lookup Tables (`231.77 MiB` total sidecar + folded tables):** At engine startup, `token_embd.weight @ in_proj.T` and `token_embd.weight @ k0_proj.T` are pre-folded in FP16 on GPU, and the raw `492–883 MiB` `token_embd` buffer is immediately freed. Compressing 64K raw tokens into $4{,}096$ L1 chunks and $512$ L2 super-chunks takes **`7.01 ms`** (`9.13M tok/s`) on RTX 4090.
- **Sidecar Training (`photon/train_sidecar.py`):** Trained strictly on local general-domain corpora (FineWeb-Edu, WikiText-103, FineMath) + **Layer-48 deep teacher self-distillation** cached from `Inkling-2-Mini` (`data/inkling2_train_cache.pt`) + general English-Japanese BPE casing/space surface-form augmentation (zero benchmark leakage!). Held-out metrics: $\mathcal{L}_{\text{rec}} = 0.1616$, unseen 1,024-chunk L1 Retrieval Top-1 = **`100.0%`**, held-out JA→EN L0 Top-1 = **`88.9%`**, and bit-exact (`0.0e+00`) FP32 `.photon.gguf` export/reload.
- **Vertical Multi-Resolution Scanner & 3-Coverage Submodular Selector (`photon/engine.py`):**
  For prompts shorter than `direct_threshold` ($n_{\text{ctx}} - 512$), the engine executes the base LLM directly (100% lossless short-context parity). For long inputs up to 128K+:
  1. **Structural Partition:** Splits prompt into immutable head anchor (`64` tok), compressible body, and immutable tail/query anchor (`192` tok + full user question). Multi-turn histories are handled safely without empty-body crashes.
  2. **4-Token Phrase-Window Query Encoding:** Extracts deduplicated overlapping 4-token query facets (capturing compound entities like `"EAST sector"`, `"PRODUCTION-TOKYO"`, `"Subaru-8m"`, plus bilingual terms) and projects them into the sidecar's shared L2/L1/L0 retrieval space.
  3. **Full-Hierarchy L2 + L1 + L0 Z-Score Outlier Fusion:** Computes normalized cosine similarity matrices across all three hierarchy levels simultaneously (`L2` macro-topic + `L1` 16-token chunk + `L0` max-pooled fine token peaks), standardizes each facet column via Z-score (guarded against small-body $N \le 8$ degeneracy and padding ID `0` masking), and applies an adjacent-window co-occurrence boost so neighboring chunks carrying complementary facets reinforce each other.
  4. **3-Coverage Submodular Selection + `±1` Neighbor Expansion:** Greedily selects top chunks under a diminishing-returns coverage objective (allowing up to 3 independent passages per query facet — critical when BOTH a `DRAFT` and a `CONFIRMED` entry match the same entity, or when `NORTH` and `SOUTH` entities live 20K tokens apart!) and expands each winner `g` with `(g, g+1, g-1)` neighbors to guarantee complete sentence/clause boundaries. Selected spans are concatenated in original chronological order into the bounded working budget (`~1,324` tokens for `n_ctx=2048`; `~2,839` tokens for `n_ctx=4096`) and prefilled into the frozen base LLM via native CUDA `photon_bridge.dll`.

---

## 3. Experimental Setup

- **Hardware:** Single NVIDIA GeForce RTX 4090 (24,564 MiB VRAM, SM_89, Driver 621.35) on Windows 11.
- **Base Models Tested (Zero Retraining of Sidecar Across Both!):**
  1. **`Inkling-2-Mini-UD-Q4_K_XL.gguf`** (`16.42 GB` on disk/GPU, `arch=inkling2`, 48 layers, Q8_0 `token_embd`, run via `llama.cpp` `build-v2` CUDA runtime).
  2. **`Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`** (`11.43 GB` total / **`10.50 GB` GPU VRAM**, BF16 `token_embd` in host RAM, `arch=inkling2_loop`, 24 physical blocks looped to 48 virtual layers, **99.2%** task-average retention on AIME25/GPQA-Diamond/LiveCodeBench v6 by ISTA-DASLab, run via `llama.cpp b13030` CUDA runtime + `photon_bridge_b13030.dll`).
- **Sidecar Artifact:** `weights/inkling2_mini.photon.gguf` (`84.55 MiB` FP32 GGUF; `231.77 MiB` total GPU VRAM including folded FP16 lookup tables).
- **Attention & Timing Protocol:** All latency benchmarks run 1 warmup pass followed by timed trials using deterministic 128-token forced-decode loops (`pb_decode_loop` in C++ with `llama_synchronize` fences) to eliminate output-length variance, matching `kiyo_shin`'s methodology. We report exact attention mode (`fa=0` vs. `fa=1`), SWA cache mode (`swa_full=True` vs. `False`), CUDA KV allocation parsed directly from `llama.cpp` logs, and sidecar VRAM separately.

---

## 4. Results & Analysis

### 4.1 Speed & Scaling on `Inkling-2-Mini-UD-Q4_K_XL` (16.4 GB)

Table 1 summarizes apples-to-apples speed and KV scaling (`swa_full=False, fa=0` for exact parity with baseline, plus `swa_full=True` matching `kiyo_shin`'s `384.0 MiB` operating point and `fa=1` inside PHOTON's bounded `n_ctx=2048` window).

| Input Length | Baseline PF (`fa=0`, `swa=F`) | Baseline KV | PHOTON PF (`fa=0`, `264 MiB`) | Speedup (PF / E2E / Dec) | KV Savings | PHOTON `fa=1` (`384 MiB`) PF / Eff. Tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| **998** | 862.6 ms (1,158/s) | 240.0 MiB | **649.0 ms** (1,540/s) | `1.33×` / `1.23×` / `1.20×` | +10.0% | **442.9 ms** (2,255 tok/s) |
| **3,998** | 3,397.2 ms (1,177/s) | 336.0 MiB | **967.7 ms** (4,132/s) | `3.51×` / `1.90×` / `1.23×` | -21.4% | **618.5 ms** (6,465 tok/s) |
| **15,998** | 16,586.1 ms (965/s) | 704.0 MiB | **958.9 ms** (16,684/s) | `17.30×` / `5.92×` / `1.26×` | -62.5% | **610.0 ms** (26,227 tok/s) |
| **20,352** | 24,228.2 ms (840/s) | 840.0 MiB | **940.5 ms** (21,645/s) | **`25.76×` / `8.38×` / `1.43×`** | **-68.6%** | **611.8 ms** (33,265 tok/s) |
| **31,998** | 43,529.9 ms (735/s) | 1,208.0 MiB | **958.7 ms** (33,394/s) | **`45.40×` / `14.17×` / `1.46×`** | **-78.1%** | **609.3 ms** (52,519 tok/s) |
| **63,998** | *WDDM Spill (>24 GB)* | — | **968.0 ms** (66,120/s) | *Unbounded* | **-96.8%\*** | **607.3 ms** (**105,374 tok/s**) |
| **127,998** | *WDDM Spill (>24 GB)* | — | **963.9 ms** (132,801/s) | *Unbounded* | **-98.4%\*** | **602.2 ms** (**212,579 tok/s**) |

*\*KV savings at 64K/128K compared against dense 48-layer FP16 KV (`12,000 MiB` / `24,000 MiB`). Under `swa_full=True, fa=0` at `15,998` tokens, Baseline requires `26,017 ms` and `3,024 MiB` KV vs. PHOTON's `967.4 ms` and `384.0 MiB` (`26.9×` faster PF, `-87.3%` KV). Sidecar + folded GPU tables add a fixed `231.77 MiB` independent of context length.*

**Key Observation — Strict $\mathcal{O}(1)$ Prefill Wall-Time:** Across a `32×` increase in input length from 4K to 128K tokens, PHOTON's GPU bottom-up compression grows gently from `7.8 ms` to `12.5 ms` while vertical scanning remains flat at `~16.0 ms` and bounded base-LLM prefill holds constant at `~574–942 ms`. Total TTFT stays invariant at **`~602–618 ms`** (`fa=1`) or **`~940–968 ms`** (`fa=0`) all the way to 128K tokens.

![Prefill Latency Scaling and Effective Throughput](figures/fig1_scaling_speedup.png)

---

### 4.2 Pushing Further I: Native CUDA Quantized KV Cache Sweep (`F16` → `Q4_0` SWA-Native & `2×` Expanded Windows)

Because `llama.cpp` requires `flash_attn=1` whenever the Value cache is quantized, and PHOTON keeps the working context strictly inside `n_ctx=2048–4096` where FlashAttention is both faster and numerically clean, we sweep quantized KV formats directly on `Inkling-2-Mini-UD-Q4_K_XL` and evaluate every profile on a demanding **7-case 32K + 60K benchmark** (`single_32k_middle`, `multi_32k`, `disambig_east_32k`, `synthesis_ns_32k`, `unseen_astro_32k`, `unseen_botany_32k`, and the 60,272-token unseen needle `QUASAR-8841`).

| PHOTON Configuration (`UD-Q4_K_XL`) | `n_ctx` (Budget) | CUDA KV | Eff. bpe @64K / @128K | KV vs. 64K FP16 | 32K Mean PF | 60K Needle PF (Tok/s) | Mean Decode | Hard 32K+60K Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `F16 (fa=0, swa=T)` | 2048 (1380) | 384.0 MiB | 0.512 / 0.256 | -96.80% | 1,054 ms | 950 ms (63.7K/s) | 44.4/s | **7/7** |
| `F16 (fa=1, swa=T)` | 2048 (1380) | 384.0 MiB | 0.512 / 0.256 | -96.80% | 679 ms | 619 ms (97.8K/s) | 51.8/s | **7/7** |
| `K=Q5_0 / V=F16 (fa=0)` | 2048 (1380) | 258.0 MiB | 0.344 / 0.172 | -97.85% | 992 ms | 952 ms (63.5K/s) | 43.9/s | **7/7** |
| `Q8_0 (fa=1, swa=T)` | 2048 (1380) | 204.0 MiB | 0.272 / 0.136 | -98.30% | 674 ms | 608 ms (99.5K/s) | 50.5/s | **7/7** |
| `Q5_0 (fa=1, swa=T)` | 2048 (1380) | **132.0 MiB** | 0.176 / 0.088 | -98.90% | 667 ms | 616 ms (98.2K/s) | **51.7/s** | **7/7** |
| `Q5_1 (fa=1, swa=T)` | 2048 (1380) | 144.0 MiB | 0.192 / 0.096 | -98.80% | 658 ms | 595 ms (101.7K/s) | 48.8/s | **7/7** |
| `Q4_0 (fa=1, swa=T)` | 2048 (1380) | **108.0 MiB** | 0.144 / 0.072 | -99.10% | 647 ms | 601 ms (100.7K/s) | 50.0/s | **7/7** |
| **`Q4_0 SWA-native (fa=1)`** | **2048 (1380)** | **85.5 MiB** | **0.114 / 0.057** | **-99.29%** | **641 ms** | **591 ms (102.4K/s)** | **51.2/s** | **7/7** |
| **`Q5_0 2× Window (fa=1)`** | **4096 (2900)** | **264.0 MiB** | 0.352 / 0.176 | -97.80% | 1,378 ms | 1,381 ms (43.8K/s) | 40.8/s | **7/7** |
| **`Q4_0 2× Window (fa=1)`** | **4096 (2900)** | **216.0 MiB** | 0.288 / 0.144 | -98.20% | 1,366 ms | 1,392 ms (43.5K/s) | 41.3/s | **7/7** |
| `Q4_0 4× Window (fa=1)` | 8192 (5600) | 432.0 MiB | 0.576 / 0.288 | -96.40% | 2,719 ms | 2,676 ms (22.6K/s) | 46.6/s | *6/7* |

**Three Practical Insights:**
1. **True Sub-Bit Live 26B Operation:** `Q4_0 SWA-native` compresses the live CUDA KV buffer to **`85.5 MiB`** (`0.114 eff bpe @ 64K` and **`0.057 eff bpe @ 128K`**, a **`-99.29%`** reduction vs. dense 64K FP16) while *improving* 60K TTFT to **`591 ms`** (`102,367 tok/s`) and preserving **`7/7` (100%)** accuracy.
2. **2× Larger Reconstruction Budget in Less VRAM:** Quantizing `n_ctx=4096` to `Q5_0` (`264 MiB`) or `Q4_0` (`216 MiB`) doubles PHOTON's active reasoning window (`1,380 → 2,900` tokens) while still consuming **`31%–44%` less KV VRAM** than `kiyo_shin`'s `384 MiB` F16 `n_ctx=2048` configuration — also scoring **`7/7`**.
3. **Asymmetric Dense Fallback (`K=Q5_0 / V=F16, fa=0`):** Even on runtimes where FlashAttention is disabled, quantizing Keys alone saves `32.8%` KV (`384 → 258 MiB`) with **`7/7`** accuracy and zero latency penalty. Conversely, expanding to `n_ctx=8192` under older `build-v2` `fa=1` drops to `6/7` and quadruples prefill latency, confirming `n_ctx=2048–4096` as the optimal PHOTON window.

![Live CUDA KV Cache Footprint and Compound Sub-Bit Compression](figures/fig2_kv_memory_subbit.png)

---

### 4.3 Pushing Further II: Google TurboQuant (`Turbo2`/`Turbo3`/`Turbo4`) & Compound Sub-Bit `PhotonLM`

Table 3 compares uniform block-32 quantization (`Q8_0`–`Q2_0`) against our GPU Google TurboQuant implementation on heavy-tail outlier `d=128` attention (6 massive `6.5×` outlier channels + 10 `2.5×` channels, matching real Transformer KV statistics), alongside high-affinity aligned needle-key bias (`cos ≈ 0.85`).

| Quantizer (`d=128` Heavy-Tail Outliers) | Avg bpe | Compression vs. FP16 | Score RMSE | Softmax KL ↓ | Output Cosine ↑ | Needle Shrinkage Bias (Aligned $q, k^*$) |
|---|---:|---:|---:|---:|---:|---:|
| `FP16 (baseline)` | 16.00 | 1.00× | 0.0019 | 0.00000 | 1.00000 | 0.00% |
| `Uniform Q8_0 (block-32)` | 8.50 | 1.88× | 0.0391 | 0.00055 | 0.99970 | — |
| `Uniform Q5_0 (block-32)` | 5.50 | 2.91× | 0.3301 | 0.03404 | 0.98084 | — |
| `Uniform Q4_0 (block-32)` | 4.50 | 3.56× | 0.7060 | 0.16317 | 0.92017 | — |
| `Uniform Q3_0 (block-32)` | 3.50 | 4.57× | 1.6285 | 0.83714 | 0.71628 | — |
| `Uniform Q2_0 (block-32)` | 2.50 | 6.40× | 4.5012 | **5.14099** | **0.30410** | — |
| **`Turbo4-MSE (PolarQuant)`** | **4.12** | **3.88×** | 0.3443 | **0.04257** | **0.97614** | — |
| **`Turbo3.5-QJL (3+1 K, 3 V)`** | 3.69 | 4.34× | 0.7760 | 0.19019 | 0.90753 | **`+0.15%`** (rel RMSE `2.41%`) |
| **`Turbo3-MSE (PolarQuant)`** | **3.12** | **5.12×** | 0.6943 | **0.16563** | **0.90995** | `-2.94%` (rel RMSE `4.05%`) |
| **`Turbo3-QJL (2+1 K, 3 V)`** | 3.19 | 5.02× | 1.4432 | 0.52381 | 0.80761 | **`+0.39%`** (rel RMSE `4.41%`) |
| **`Turbo2-MSE (PolarQuant)`** | **2.12** | **7.53×** | 1.5302 | **0.43667** | **0.78512** | `-10.88%` (rel RMSE `12.22%`) |
| **`Turbo2-QJL (1+1 K, 2 V)`** | 2.19 | 7.31× | 2.5955 | 1.42216 | 0.62300 | **`+0.77%`** (rel RMSE **`7.05%`**) |
| `Turbo1-MSE (1-bit Polar)` | 1.12 | 14.22× | 3.7371 | 0.96936 | 0.55100 | — |

**Analysis of PolarQuant vs. QJL:**
- **Outlier Immunity:** Uniform `Q2_0` (`2.50 bpe`) collapses catastrophically (`KL = 5.14`, `cos = 0.304`), whereas `Turbo2-MSE` (`2.12 bpe`) preserves `cos = 0.785` with **`11.8×` lower KL (`0.437`)**. Likewise, `Turbo3-MSE` (`3.12 bpe`) matches `Uniform Q4_0` (`4.50 bpe`) at `1.44×` fewer bits, and `Turbo4-MSE` (`4.12 bpe`) beats `Uniform Q4_0` by **`3.8×` lower KL** (`0.043` vs. `0.163`).
- **Why Google's 1-bit QJL Matters:** On aligned needle keys (`cos ≈ 0.85`), pure MSE quantization exhibits severe shrinkage bias (`-10.88%` at 2-bit; `-2.94%` at 3-bit), which exponentially suppresses needle attention probabilities over long sequences. Adding 1-bit QJL slashes bias by **`14.1×`** at 2-bit (`-10.88% → +0.77%`) and **`19.6×`** at 3.5-bit (`-2.94% → +0.15%`), while also cutting 2-bit needle-key relative RMSE nearly in half (`12.22% → 7.05%`).

**Compound Sub-Bit `PhotonLM` (`L=2`, `4×4=16×` `RecGen`) × TurboQuant:**
When mounted inside our paper-spec `PhotonLM` global KV cache, `RecGen` + TurboQuant achieves **`100.0%` greedy token agreement (`KL = 0.00000`)** down to extreme sub-bit regimes:
- `PHOTON-RecGen + FP16`: `0.5000 eff bpe` (`32.0×` vs. flat FP16)
- `PHOTON-RecGen + Turbo3.5-QJL`: **`0.1211 eff bpe`** (`132.1×`)
- `PHOTON-RecGen + Turbo3-QJL`: **`0.1055 eff bpe`** (`151.7×`)
- `PHOTON-RecGen + Turbo2.5-QJL`: **`0.0898 eff bpe`** (`178.1×`)
- `PHOTON-RecGen + Turbo2-QJL`: **`0.0742 eff bpe`** (`215.6×`)
- `PHOTON-RecGen + Turbo1-MSE`: **`0.0391 eff bpe`** (`409.6×`)

![Google TurboQuant Distortion-Rate Frontier and Needle-Key Bias](figures/fig3_turboquant_frontier.png)

---

### 4.4 Pushing Further III: Zero-Shot Transfer to Shrunk 10.5 GB `Inkling-2-Mini-GSQ-RCO-IQ3_S` & True 64K In-VRAM Head-to-Head

Because `UD-Q4_K_XL` (`16.42 GB`) exceeded 24 GB VRAM under dense 64K prefill on Windows, we tested ISTA-DASLab's **`Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`** (`10.50 GB` GPU VRAM, 99.2% task-average retention, `arch=inkling2_loop` compiled against `llama.cpp b13030`) with our exact **`inkling2_mini.photon.gguf` sidecar loaded zero-shot (zero retraining!)**.

First, we verified that `llama.cpp b13030` fixes `Inkling-2-Mini` FlashAttention at 60K: the full-context `Q5_0 (fa=1)` baseline retrieved **`QUASAR-8841`** cleanly at `60,475` tokens in `27.27 s` (`734.2 MiB` KV, 100% in-VRAM). Table 4 reports the full 100%-in-VRAM head-to-head comparison up to 64K and PHOTON scaling to 128K.

| Engine / KV Profile (`IQ3_S`, `10.50 GB` GPU, `b13030`, `fa=1`) | CUDA KV (64K / Fixed) | 32K PF (Tok/s) | 64K PF (Tok/s) | 128K PF (Tok/s) | 64K Decode | 64K E2E Time (Speedup) | 32K+60K Quality |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline `F16` (`swa=F`)** | 2,248.0 MiB | 12,735 ms (2.5K/s) | 32,154 ms (2.0K/s) | — | 78.6/s | 33.77 s (`1.0×`) | *Ref* |
| **Baseline `Q5_0` (`swa=F`)** | 772.8 MiB | 13,180 ms (2.4K/s) | 33,257 ms (1.9K/s) | — | 53.2/s | 35.64 s (`1.0×`) | *60K Pass* |
| **Baseline `Q4_0` (`swa=F`)** | 632.2 MiB | 13,562 ms (2.4K/s) | 33,040 ms (1.9K/s) | — | 84.2/s | 34.55 s (`1.0×`) | *Ref* |
| **PHOTON `F16` (`n_ctx=2K`, `swa=F`)** | 304.0 MiB | **455.5 ms** (70.3K/s) | **457.2 ms** (**140.0K/s**) | **469.2 ms** (272.8K/s) | **100.9/s** | **1.72 s (`19.7×–20.8×`)** | **7/7** |
| **PHOTON `Q5_0` (`n_ctx=2K`, `swa=F`)** | **104.5 MiB** | **462.4 ms** (69.2K/s) | **464.8 ms** (**137.7K/s**) | **475.2 ms** (269.4K/s) | **93.1/s** | **1.83 s (`19.5×`)** | **7/7** |
| **PHOTON `Q4_0` (`n_ctx=2K`, `swa=F`)** | **85.5 MiB** | **471.6 ms** (67.9K/s) | **473.1 ms** (**135.3K/s**) | **468.8 ms** (**273.0K/s**) | **97.3/s** | **1.78 s (`19.4×–20.0×`)** | **7/7** |
| **PHOTON `Q5_0` `2×` Win (`n_ctx=4K`)** | 264.0 MiB | 1,024.1 ms (31.2K/s) | 1,011.8 ms (63.3K/s) | 987.2 ms (129.7K/s) | 86.0/s | 2.49 s (`14.3×`) | **7/7** |

**Standout Findings from the Shrunk 10.5 GB `IQ3_S` Campaign:**
1. **Zero-Shot Sidecar Portability:** Because `inkling2_mini.photon.gguf` operates on the base model's RMS-normalized `token_embd` subspace (shared in BF16/Q8_0 across every `Inkling-2-Mini` quant and looped variant), it transfers **zero-shot** from `UD-Q4_K_XL` to `IQ3_S` (`inkling2_loop`) with **`7/7` (100%)** accuracy across all four KV profiles — no retraining required!
2. **Eliminating the `Q5_0` Long-Context Decode Cliff:** Full-context `Q5_0` suffers a steep decode throughput collapse from `94.0 tok/s` (1K) to **`53.2 tok/s`** (64K) due to CUDA FlashAttention `Q5_0` dequantization overhead over 64K cached tokens. PHOTON completely eliminates this cliff, sustaining **`93.1 tok/s`** (`1.75×` faster decode!) at 64K and 128K.
3. **26B-Parameter 128K Inference Inside 12 GB VRAM:** Combining `IQ3_S` (`10.50 GB` GPU weights) + `PHOTON Q4_0` (`85.5 MiB` fixed KV) + folded sidecar (`231.8 MiB`) totals **`~10.82 GB` GPU VRAM** while processing **128K tokens in `468.8 ms` (`273,028 tok/s`)** and generating at **`97.3 tok/s`**!

---

### 4.5 Comprehensive Quality Evaluation & Failure Mode Analysis

Table 5 reports our full 39-case quality evaluation (`benchmarks/quality_results.json` + unseen zero-overlap tests in `tests/test_engine_edge_cases.py`), contrasted directly against the full-context Transformer baseline (`UD-Q4_K_XL`, `fa=0`) and `kiyo_shin`'s Note Part 2 reference.

| Task Category | Note Part 2 Ref | Full-Context Transformer | Unofficial PHOTON (Ours) | Diagnostic Notes |
|---|---:|---:|---:|---|
| Short Code (3) | — | **3/3** | **3/3** | Exact lossless direct path (`< n_ctx - 512`) |
| Short Math (3, effort=0.0) | — | 1/3 | 1/3 | Identical outputs; base model needs CoT (`effort > 0`) |
| Short Japanese (2) | — | **2/2** | **2/2** | Exact lossless direct path |
| Single-Key Retrieval (4K/16K/32K) | 100% | **9/9** | **9/9** | Start / middle / end needles all exact |
| Multi-Key Retrieval (4K/16K/32K) | 100% | **3/3** | **3/3** | Dual independent station codes retrieved |
| **Similar-Info Disambiguation** | **0/9 (0%)** | **3/6 (50%)** | **6/6 (100%)** | **PHOTON beats full-context baseline (`+50%`)** by filtering distractors while keeping both `DRAFT` & `CONFIRMED` spans via 3-coverage! |
| **Cross-Entity Synthesis** | **2/9 (22%)** | **3/3 (100%)** | **3/3 (100%)** | **Solved via 4-tok phrase facets + multi-coverage** |
| Summarization (4K/16K/32K) | 1/3 (33%) | 1/3 (33%) | **0/3 (0%)\*** | **\*Honest caveat:** Span-recall audit confirms PHOTON retrieves **3/3** required facts into the working window at 4K & 32K (2/3 at 16K), but base `Inkling-2-Mini` at `effort=0.0` drops 1 field (`未記載` / reasoning truncation). |
| **Unseen Zero-Overlap Domains** | — | — | **6/6 (100%)** | Unseen Astronomy & Botany domains across 4K/16K/32K (zero training overlap!) |
| **Live 60,272-Token Needle** | — | **1/1** (`IQ3_S`) | **1/1 (100%)** | `QUASAR-8841` exact in `453–644 ms` |

![Quality Benchmark Across All Task Categories](figures/fig4_quality_benchmark.png)

**Why PHOTON Outperformed Full-Context Baseline on Disambiguation (`6/6` vs. `3/6`):** At 16K and 32K tokens, full-context `Inkling-2-Mini` at `reasoning_effort=0.0` entered verbose meta-commentary (*"The user is asking in Japanese..."*) and exhausted its 48-token budget before emitting the confirmed code (`disambig_east_16k`, `disambig_east_32k`, `disambig_release_32k`). Because PHOTON's 3-coverage submodular selector pruned 95% of unrelated haystack distractors while preserving *both* the draft and confirmed dispatch entries side-by-side inside a focused 1,320-token window, the base model immediately emitted the exact confirmed code in all `6/6` cases.

---

## 5. Adversarial Peer Audit & Engineering Hardening

To eliminate confirmation bias and silent bugs, we submitted the Phase 1 codebase to an independent adversarial audit using Codex CLI (`gpt-6.2-astra`, `xhigh` reasoning effort). Every single high- and medium-severity finding was fixed and regression-tested:

1. **Paper-Spec `PhotonLM` (`photon/core.py`):** Fixed training-vs-`HierGen` top-down conditioning misalignment (achieving `1.01e-06` FP32 parity), added the missing Eq. 1 level-$1$ reconstruction term, and replaced linear position interpolation with true frequency-dependent YaRN RoPE.
2. **Native C++ Bridge (`native/photon_bridge.cpp`, `photon/bridge.py`):** Added negative-length capacity guards, mapped positive `llama_decode` failure codes to negative errors in `pb_extract_last_embedding` while always restoring `embeddings=false`, used `llama_model_n_embd_inp`/`out`, and tracked child contexts via `WeakSet` on `LlamaModel.close()` to prevent use-after-free crashes.
3. **Engine Edge Cases (`photon/engine.py`, `tests/test_engine_edge_cases.py`):** Fixed empty-body crashes on multi-turn short queries, small-body ($N \le 8$) Z-score degeneracy, pad-ID `0` cosine leakage, `keep_head`/`keep_tail` budget overflow, and omitted prompt-partition overhead in reported TTFT.
4. **Benchmark Rigor (`benchmarks/bench_speed.py`, `benchmarks/bench_quality.py`):** Replaced `np.max` mislabeled as `p95` with true `np.percentile(..., 95)`, guarded against `inf` speedup on failed runs, and sandboxed Python code grading inside a 3-second-timeout subprocess.

---

## 6. Limitations & Honest Caveats

1. **Retrieval-Augmented Bounded Window vs. End-to-End Latent Pretraining:** Our frozen-GGUF engine (`Track B`) is an *unofficial* hierarchical sidecar + vertical multi-resolution scanner operating over a frozen Transformer, rather than a 26B model pretrained end-to-end from scratch with PHOTON's native top-down latent decoder (`Track A`). Tasks requiring global aggregation over every single sentence simultaneously (e.g., counting all occurrences of a word across 128K tokens or holistic narrative summarization without query-localizable anchors) cannot be lossless inside a 1,324-token working budget — though doubling the window to `n_ctx=4096` with `Q4_0`/`Q5_0` (`216–264 MiB`) significantly expands coverage.
2. **Sidecar Memory Overhead:** Reporting only `85.5 MiB` (or `384.0 MiB`) CUDA KV omits the `231.77 MiB` GPU footprint of the FP32 sidecar + folded FP16 lookup tables. We report both numbers transparently everywhere.
3. **TurboQuant Kernel Fusion:** Our `TurboQuant` implementation runs in PyTorch GPU ops (`photon/turboquant.py`) and is verified end-to-end inside `PhotonLM` (`Track A`), whereas `Track B` uses native CUDA `llama.cpp` block quantizers (`Q8_0`/`Q5_0`/`Q4_0`). Fusing Randomized Hadamard + Lloyd-Max + 1-bit QJL directly into `ggml-cuda` FlashAttention kernels is the highest-impact next step to unlock sub-4-bit `Turbo2`/`Turbo3` live inside `llama.cpp`!

---

## 7. Conclusion & Future Work

We demonstrated that combining hierarchical token-axis compression (PHOTON), vertical multi-resolution Z-score scanning with 3-coverage submodular selection, precision-axis KV quantization (`Q5_0`, `Q4_0`, and Google TurboQuant), and compact looped-MoE weight quantization (`GSQ-RCO IQ3_S`) transforms 64K–128K inference on a 26B model from a multi-ten-second, >24 GB WDDM-paging bottleneck into a **sub-second (`457–473 ms`), `~10.82 GB` GPU VRAM, `97–101 tok/s` decode** workload with **`7/7` long-context accuracy** and up to **`72.8×` prefill / `20.8×` end-to-end speedup** on a single consumer RTX 4090.

**Future Work:**
1. Implementing native CUDA `ggml` kernels for **PolarQuant (`Turbo3`/`Turbo2`) + 1-bit QJL** inside `llama.cpp` FlashAttention to push `Track B` fixed working KV below **`45 MiB`** (`< 0.03 eff bpe @ 128K`).
2. Extending `PhotonHierGenEngine` with iterative multi-hop scanning (feeding intermediate draft answers back into the L2/L1/L0 scanner for multi-hop reasoning chains).
3. Scaling native `Track A` `PhotonLM` pretraining with Triton FP8 (`E4M3`/`E5M2`) kernels on consumer Ada/Blackwell GPUs.

---

## References

1. Fujitsu Research (2026). *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*. ACL 2026 (`arXiv:2512.20687`, `aclanthology.org/2026.acl-long.1778`).
2. `kiyo_shin` (2026). *Unofficial PHOTON Engineering Notes (Parts 1 & 2)*. Note.com (`note.com/kiyo_shin/n/n65182286adea`, `note.com/kiyo_shin/n/n4a4ccdf21bfd`).
3. Zandieh, A., Daliri, M., Majidifar, M., & Mirrokni, V. (2025). *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*. Google Research (`arXiv:2504.19874`).
4. Dadgarnia, A., et al. (2026). *GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling*. IST Austria (`arXiv:2604.18556`).
5. Helcig, M., & Alistarh, D. (2026). *Model Compression with Exact Budget Constraints via Riemannian Manifolds (RCO)*. IST Austria (`arXiv:2605.00649`).
6. Thinking Machines (2026). *Inkling-2-Mini: 26B Looped Mixture-of-Experts*. HuggingFace (`thinkingmachines/Inkling-2-Mini`).
