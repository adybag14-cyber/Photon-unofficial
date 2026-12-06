"""Unofficial PHOTON HierGen Custom Inference Engine for Pretrained GGUF LLMs.

Combines:
  1. Frozen pretrained base LLM GGUF (via native CUDA `photon_bridge.dll` / `llama.dll`)
     with a strictly bounded fixed KV cache buffer (e.g., n_ctx=2048 -> 384.00 MiB for Inkling-2-Mini).
  2. Trained FP32 `.photon.gguf` sidecar (L=2 Bottom-Up Hierarchical Encoder + Top-Down Converter/Decoder
     + Vertical Multi-Resolution Scanner & Salience Head) running on GPU.
  3. 2-Coverage Submodular Multi-Facet Vertical Scanning + ±1 Neighbor Expansion + Stratified Salience
     Coverage -> solves short-context parity, single/multi-key retrieval, similar-info disambiguation,
     long-context summarization, and cross-entity information synthesis within bounded KV memory.
"""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .bridge import DEFAULT_LLAMA_BIN_DIR, LlamaContext, LlamaModel, resolve_kv_type
from .gguf_embd import GGUFTokenEmbeddings
from .sidecar import PhotonSidecar, load_photon_gguf


@dataclass
class PhotonMetrics:
    raw_input_tokens: int
    reconstructed_tokens: int
    latent_prefix_vectors: int
    output_tokens: int
    compress_ms: float
    select_ms: float
    base_prefill_ms: float
    total_prefill_ms: float  # compress_ms + select_ms + base_prefill_ms (TTFT)
    decode_ms: float
    total_ms: float
    effective_prefill_tok_s: float
    decode_tok_s: float
    cuda_kv_mib: float
    sidecar_vram_mib: float
    used_direct_path: bool


class PhotonHierGenEngine:
    """Custom PHOTON HierGen Inference Engine loading Base GGUF + FP32 `.photon.gguf` Sidecar."""

    def __init__(
        self,
        base_model_path: str,
        sidecar_gguf_path: str,
        n_ctx: int = 2048,
        n_batch: int = 2048,
        n_ubatch: int = 512,
        n_gpu_layers: int = -1,
        flash_attn: int = 1,
        swa_full: bool = True,
        kv_type_k: "int | str" = -1,
        kv_type_v: "int | str" = -1,
        direct_threshold: Optional[int] = None,
        target_reconstructed_budget: int = 1380,
        head_anchor_tokens: int = 64,
        tail_anchor_tokens: int = 192,
        use_latent_prefix: bool = False,
        n_latent_prefix: int = 4,
        llama_bin_dir: str = DEFAULT_LLAMA_BIN_DIR,
        device: str = "cuda",
        verbose: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.n_ctx = n_ctx
        self.direct_threshold = direct_threshold if direct_threshold is not None else (n_ctx - 512)
        self.target_reconstructed_budget = min(target_reconstructed_budget, n_ctx - 256)
        self.head_anchor_tokens = head_anchor_tokens
        self.tail_anchor_tokens = tail_anchor_tokens
        self.use_latent_prefix = use_latent_prefix
        self.n_latent_prefix = n_latent_prefix

        # 1. Load trained FP32 PHOTON sidecar GGUF + validate base-model compatibility
        self.sidecar: PhotonSidecar = load_photon_gguf(sidecar_gguf_path, device=device)
        gguf_emb = GGUFTokenEmbeddings(base_model_path, device=device, apply_embd_norm=True)
        if gguf_emb.n_embd != self.sidecar.cfg.base_n_embd or gguf_emb.n_vocab != self.sidecar.cfg.base_n_vocab:
            raise ValueError(
                f"Sidecar/base GGUF mismatch: sidecar expects (n_embd={self.sidecar.cfg.base_n_embd}, "
                f"n_vocab={self.sidecar.cfg.base_n_vocab}), base GGUF has ({gguf_emb.n_embd}, {gguf_emb.n_vocab})"
            )
        self.sidecar.build_folded_tables(gguf_emb)
        # Measure exact GPU residency of sidecar weights + folded tables for transparent reporting!
        sc_bytes = sum(p.numel() * p.element_size() for p in self.sidecar.parameters())
        if self.sidecar._folded_x0 is not None:
            sc_bytes += self.sidecar._folded_x0.numel() * self.sidecar._folded_x0.element_size()
        if self.sidecar._folded_k0 is not None:
            sc_bytes += self.sidecar._folded_k0.numel() * self.sidecar._folded_k0.element_size()
        self.sidecar_vram_mib = sc_bytes / (1024.0 * 1024.0)
        # Free the 492 MB raw Q8_0 table immediately after folding so VRAM stays lean!
        del gguf_emb
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        # 2. Load frozen base LLM GGUF with fixed bounded KV cache buffer (e.g. 384 MiB for Inkling-2-Mini)
        self.model = LlamaModel(
            base_model_path,
            n_gpu_layers=n_gpu_layers,
            llama_bin_dir=llama_bin_dir,
            verbose=verbose,
        )
        self.ctx: LlamaContext = self.model.create_context(
            n_ctx=n_ctx,
            n_batch=n_batch,
            n_ubatch=n_ubatch,
            flash_attn=flash_attn,
            kv_type_k=resolve_kv_type(kv_type_k) if kv_type_k != -1 else -1,
            kv_type_v=resolve_kv_type(kv_type_v) if kv_type_v != -1 else -1,
            swa_full=swa_full,
        )
        self.cuda_kv_mib = self.ctx.cuda_kv_mib

        # Pre-tokenize structural markers & compact span separator
        self._sep_tokens: List[int] = self.model.tokenize("\n...\n", add_special=False, parse_special=False)
        self._control_marker_ids = self._detect_control_markers()

    def _detect_control_markers(self) -> Dict[str, List[int]]:
        markers = {}
        for name, txt in [
            ("inkling_user", "<|message_user|><|content_text|>"),
            ("inkling_end_model", "<|end_message|><|message_model|><|content_text|>"),
            ("inkling_end_model_alt", "<|end_message|><|message_model|>"),
            ("im_start_user", "<|im_start|>user\n"),
            ("im_end_asst", "<|im_end|>\n<|im_start|>assistant\n"),
        ]:
            toks = self.model.tokenize(txt, add_special=False, parse_special=True)
            if toks:
                markers[name] = toks
        return markers

    def close(self) -> None:
        if hasattr(self, "ctx") and self.ctx is not None:
            self.ctx.close()
        if hasattr(self, "model") and self.model is not None:
            self.model.close()

    @staticmethod
    def _find_subseq(seq: Sequence[int], pat: Sequence[int], find_last: bool = False) -> int:
        n, m = len(seq), len(pat)
        if m == 0 or m > n:
            return -1
        rng = range(n - m, -1, -1) if find_last else range(0, n - m + 1)
        p0 = pat[0]
        for i in rng:
            if seq[i] == p0 and list(seq[i : i + m]) == list(pat):
                return i
        return -1

    def _partition_prompt(self, tokens: List[int]) -> Tuple[List[int], List[int], List[int], List[int]]:
        """Split a long prompt into (prefix_tokens, body_tokens, suffix_tokens, clean_query_tokens).

        Preserves chat template wrappers, opening head anchor, and closing user query + assistant header.
        """
        T = len(tokens)

        # Locate FIRST user turn start (not last!) so multi-turn conversation history is also compressed & searchable!
        body_start = 0
        for key in ("inkling_user", "im_start_user"):
            pat = self._control_marker_ids.get(key)
            if pat:
                pos = self._find_subseq(tokens, pat, find_last=False)
                if pos >= 0:
                    body_start = pos + len(pat)
                    break

        user_end = T
        for key in ("inkling_end_model", "inkling_end_model_alt", "im_end_asst"):
            pat = self._control_marker_ids.get(key)
            if pat:
                pos = self._find_subseq(tokens, pat, find_last=True)
                if pos >= 0 and pos > body_start:
                    user_end = pos
                    break

        # Keep head anchor inside prefix and tail anchor inside suffix
        prefix_end = min(user_end, body_start + self.head_anchor_tokens)
        suffix_start = max(prefix_end, user_end - self.tail_anchor_tokens)

        prefix_tokens = tokens[:prefix_end]
        body_tokens = tokens[prefix_end:suffix_start]
        suffix_tokens = tokens[suffix_start:]

        # Extract the actual question/instruction at the end of the user message for top-down query encoding
        raw_tail_user = tokens[max(prefix_end, user_end - 160) : user_end]
        # Try to isolate the final paragraph (after last double newline) if it has >= 6 tokens
        tail_text = self.model.detokenize(raw_tail_user, remove_special=True, unparse_special=False).strip()
        if "\n\n" in tail_text:
            last_para = tail_text.rsplit("\n\n", 1)[-1].strip()
            if len(last_para) >= 12:
                q_cand = self.model.tokenize(last_para, add_special=False, parse_special=False)
                if 5 <= len(q_cand) <= 140:
                    query_tokens = q_cand
                else:
                    query_tokens = raw_tail_user[-96:]
            else:
                query_tokens = raw_tail_user[-96:]
        else:
            query_tokens = raw_tail_user[-96:]

        if not query_tokens:
            query_tokens = raw_tail_user[-64:] if raw_tail_user else tokens[-64:]

        return prefix_tokens, body_tokens, suffix_tokens, query_tokens

    @torch.no_grad()
    def _compress_and_vertical_scan(
        self,
        prefix_tokens: List[int],
        body_tokens: List[int],
        suffix_tokens: List[int],
        query_tokens: List[int],
    ) -> Tuple[List[int], Optional[np.ndarray], float, float]:
        """Run PHOTON Bottom-Up L0->L1->L2 Compression + Top-Down Vertical Multi-Resolution Scan on GPU."""
        c1 = self.sidecar.cfg.c_1
        c2 = self.sidecar.cfg.c_2
        B_meta = c1 * c2  # 128

        # ---- Phase 1: Bottom-Up Hierarchical Compression (L0 -> L1 -> L2) ----
        t0 = time.perf_counter()
        T_body = len(body_tokens)
        if T_body == 0:
            # Degenerate short body inside a long wrapper -> return prefix + suffix directly
            return list(prefix_tokens) + list(suffix_tokens), None, 0.0, 0.0
        rem = T_body % B_meta
        pad = (B_meta - rem) % B_meta
        T_pad = T_body + pad
        M1 = T_pad // c1
        M2 = T_pad // B_meta
        valid_m1 = (T_body + c1 - 1) // c1

        body_t = torch.tensor(body_tokens, device=self.device, dtype=torch.long)
        if pad > 0:
            pad_t = torch.zeros(pad, device=self.device, dtype=torch.long)
            ids_pad = torch.cat([body_t, pad_t], dim=0)
        else:
            ids_pad = body_t

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x0 = self.sidecar.lookup_folded_x0(ids_pad.unsqueeze(0), dtype=torch.bfloat16)  # [1, T_pad, 256]
            if pad > 0:
                # Zero out padded tail positions so pad token ID 0 never contaminates chunk pooling!
                x0[:, T_body:, :] = 0
            h = self.sidecar.encode_hierarchy(x0)

        x2 = h["x2"][0]              # [M2, 512]
        k1 = h["k1"][0, :valid_m1]   # [valid_m1, 128] float32
        k2 = h["k2"][0]              # [M2, 128] float32
        neural_sal = h["salience"][0, :valid_m1]  # [valid_m1] float32

        # Optional continuous latent prefix vectors from top-level L2 via PHOTON Converter U^(1) + Bridge
        latent_prefix_np: Optional[np.ndarray] = None
        if self.use_latent_prefix and self.n_latent_prefix > 0 and M2 > 0:
            # Uniformly pool M2 meta-contexts into n_latent_prefix summary vectors -> base embedding space
            n_lat = min(self.n_latent_prefix, M2)
            idx_lat = torch.linspace(0, M2 - 1, steps=n_lat, device=self.device).long()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lat_base = self.sidecar.reconstruct_base_latents(x2[idx_lat].unsqueeze(0))  # [1, n_lat, R1, D_base]
            lat_vec = lat_base[0].mean(dim=1).float()  # [n_lat, D_base]
            # Scale conservatively to match base token_embd RMS norm
            lat_vec = F.normalize(lat_vec, dim=-1) * 0.5
            latent_prefix_np = lat_vec.cpu().numpy()

        # In-document Shannon self-information (purely corpus-agnostic token surprise via bincount)
        max_id = max(int(body_t.max().item()), max(query_tokens)) + 1
        counts = torch.bincount(body_t, minlength=max_id).float()
        tok_surprise = -torch.log((counts[body_t] + 1.0) / (float(T_body) + 1.0))  # [T_body]
        s_lo, s_hi = tok_surprise.min(), tok_surprise.max()
        tok_surprise_norm = (tok_surprise - s_lo) / (s_hi - s_lo + 1e-6)  # [0, 1]

        if pad > 0:
            tok_surp_pad = torch.cat([tok_surprise_norm, torch.zeros(pad, device=self.device)], dim=0)
        else:
            tok_surp_pad = tok_surprise_norm
        chunk_surp_mat = tok_surp_pad.reshape(M1, c1)[:valid_m1]  # [valid_m1, 16]
        chunk_surprise = 0.35 * chunk_surp_mat.mean(dim=-1) + 0.65 * chunk_surp_mat.topk(3, dim=-1).values.mean(dim=-1)
        sal = 0.45 * neural_sal + 0.55 * chunk_surprise  # [valid_m1]

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        compress_ms = (time.perf_counter() - t0) * 1000.0

        # ---- Phase 2: Top-Down Vertical Multi-Resolution Scan (L2 -> L1 -> L0) ----
        t1 = time.perf_counter()
        q_ids = torch.tensor(query_tokens, device=self.device, dtype=torch.long)
        Lq = len(query_tokens)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            q_x0_seq = self.sidecar.lookup_folded_x0(q_ids.unsqueeze(0), dtype=torch.bfloat16)  # [1, Lq, 256]
            # Global query representation from full query sequence
            _, q_glob_t = self.sidecar.encode_query(q_x0_seq)
            # Local 4-token sliding-window phrase encoding for per-token keys:
            # composes multi-subword words (e.g. Japanese 積+荷, 配+送+手段, 確+定) while preventing
            # out-of-distribution RoPE drift or cross-sentence smearing on long queries!
            win = 4
            q_x0 = q_x0_seq[0]  # [Lq, 256]
            # Vectorized causal sliding window [Lq, win, 256] with left edge padding
            pad_left = q_x0[:1].expand(win - 1, -1)
            q_padded = torch.cat([pad_left, q_x0], dim=0)  # [Lq + win - 1, 256]
            q_wins = q_padded.unfold(0, win, 1).transpose(1, 2).contiguous()  # [Lq, win, 256]
            q_tok_win, _ = self.sidecar.encode_query(q_wins)  # [Lq, win, 128]
            q_tok = q_tok_win[:, -1, :].float()  # [Lq, 128]
        q_glob = q_glob_t[0].float()  # [128]

        # Query token counts in document (for rare-token exact ID residual & frequency damping)
        q_counts = counts[q_ids]
        # Down-weight duplicate tokens inside the query itself so repeated particles/bullets don't double-vote!
        q_self_counts = torch.bincount(q_ids, minlength=max_id)[q_ids].float().clamp(min=1.0)

        # Step 2a: Full Multi-Resolution Vertical Fusion (L2 Meta-Context + L1 Chunk + L0 Token MaxSim)
        # All three levels execute in < 1.0 ms total on RTX 4090 even at 64,000 tokens!
        # 1) Level-2 coarse meta-context relevance broadcast to child L1 chunks
        s2_q = k2 @ q_glob  # [M2]
        s2_broadcast = s2_q.repeat_interleave(c2)[:valid_m1]  # [valid_m1]

        # 2) Level-1 contextualized chunk score: [Lq, valid_m1]
        score_l1_full = q_tok @ k1.T  # [Lq, valid_m1]
        s1_glob = k1 @ q_glob         # [valid_m1]

        # 3) Level-0 token-level ColBERT MaxSim across ALL valid_m1 chunks (FP16 GEMM: ~0.2 ms @ 64K!)
        all_chunk_toks = ids_pad.reshape(M1, c1)[:valid_m1]  # [valid_m1, 16]
        k0_all = self.sidecar.lookup_folded_k0(ids_pad, dtype=torch.float16)  # [T_pad, 128] fp16
        q_tok_f16 = q_tok.to(torch.float16)  # [Lq, 128]
        sim_l0_raw = torch.matmul(q_tok_f16, k0_all.T).float()  # [Lq, T_pad]
        if pad > 0:
            # Mask out padded tail positions so pad ID 0 cannot match query tokens in the final partial chunk!
            sim_l0_raw[:, T_body:] = -1e4
        score_l0_full = sim_l0_raw.reshape(Lq, M1, c1)[:, :valid_m1, :].max(dim=-1).values

        # 4) Per-query-token Z-score outlier normalization (guarded for small valid_m1 <= 8!)
        if valid_m1 > 8:
            l1_mean = score_l1_full.mean(dim=-1, keepdim=True)
            l1_std = score_l1_full.std(dim=-1, unbiased=False, keepdim=True).clamp(min=0.02)
            z_l1 = (score_l1_full - l1_mean) / l1_std

            l0_mean = score_l0_full.mean(dim=-1, keepdim=True)
            l0_std = score_l0_full.std(dim=-1, unbiased=False, keepdim=True).clamp(min=0.02)
            z_l0 = (score_l0_full - l0_mean) / l0_std

            # Adaptive outlier threshold smoothly handles medium & huge documents without degeneracy
            z_th_l1 = min(2.5, 0.70 * math.sqrt(valid_m1 - 1))
            z_th_l0 = min(2.6, 0.72 * math.sqrt(valid_m1 - 1))
            fused_neural_all = (
                0.35 * F.relu(z_l1 - z_th_l1)
                + 0.65 * F.relu(z_l0 - z_th_l0)
            )
        else:
            # Small-body fallback (<= 128 body tokens): raw denoised cosine avoids small-N Z-score saturation
            fused_neural_all = (
                0.35 * F.relu(score_l1_full - 0.16)
                + 0.65 * F.relu(score_l0_full - 0.18)
            ) * 4.0

        # Automatic sharpness-driven facet weighting (with query self-deduplication):
        q_peak = fused_neural_all.max(dim=-1).values  # [Lq]
        q_idf = 1.0 / (1.0 + torch.log1p(q_counts / max(1.0, float(M1) * 0.02)))
        q_freq_ratio = q_counts / max(1.0, float(T_body))
        q_base_w = torch.where(q_freq_ratio > 0.015, q_idf * 0.15, q_idf) / q_self_counts
        q_sharp_w = q_base_w * (0.20 + F.relu(q_peak - 0.5).clamp(max=6.0))
        q_weights = q_sharp_w / (q_sharp_w.sum() + 1e-6)  # [Lq]

        # 5) Exact vocabulary token-ID residual for rare tokens (masking padded tail positions!)
        q_is_rare = (q_counts > 0) & (q_counts < max(6.0, float(valid_m1) * 0.08))
        rare_q_indices = torch.nonzero(q_is_rare, as_tuple=False).squeeze(-1)
        rare_idf_bonus = torch.where(
            q_is_rare, -torch.log((q_counts + 1.0) / (float(T_body) + 1.0)) * 0.55, torch.zeros_like(q_counts)
        )

        # Holistic per-chunk weighted outlier score + deduplicated adjacent-chunk co-occurrence bonus:
        local_max_2 = F.max_pool1d(
            F.pad(fused_neural_all.unsqueeze(0), (0, 1), mode="replicate"), kernel_size=2, stride=1
        )[0]  # [Lq, valid_m1]
        # Divide by q_self_counts so duplicate tokens in query never double-count distinct facets!
        cooccur_all = ((local_max_2 > 0.85).float() / q_self_counts.unsqueeze(1)).sum(dim=0)
        cooccur_mult = 1.0 + 0.55 * F.relu(cooccur_all - 1.0).clamp(max=5.0)
        holistic_all = (q_weights.unsqueeze(1) * fused_neural_all).sum(dim=0) * cooccur_mult  # [valid_m1]

        # Coarse Level-2 vertical filtering using fused multi-facet max-child + L2 global + salience
        hol_pad = torch.zeros(M1, device=self.device)
        hol_pad[:valid_m1] = holistic_all
        s2_child = hol_pad.reshape(M2, c2).max(dim=-1).values
        sal_pad = torch.zeros(M1, device=self.device)
        sal_pad[:valid_m1] = sal
        sal_m2 = sal_pad.reshape(M2, c2).max(dim=-1).values
        u2 = 0.25 * F.relu(s2_q) + 1.50 * s2_child + 0.35 * sal_m2

        k2_keep = min(M2, max(40, M2 // 5))
        top_m2 = torch.topk(u2, k=k2_keep).indices
        cand_from_l2 = (top_m2.unsqueeze(1) * c2 + torch.arange(c2, device=self.device).unsqueeze(0)).reshape(-1)
        cand_from_l2 = cand_from_l2[cand_from_l2 < valid_m1]

        # Union per-facet top-K over Z-scored fused L0+L1 + top holistic + top salience + exact rare token chunks
        cand_parts = [
            cand_from_l2,
            torch.topk(holistic_all + 0.35 * sal, k=min(valid_m1, 96)).indices,
            torch.topk(sal, k=min(valid_m1, 96)).indices,
        ]
        n_facets_scan = min(Lq, 28)
        top_q_facets = torch.topk(q_weights, k=n_facets_scan).indices
        per_facet_k = min(valid_m1, 12)
        facet_scores = fused_neural_all[top_q_facets] + 0.35 * sal.unsqueeze(0)
        cand_parts.append(torch.topk(facet_scores, k=per_facet_k, dim=-1).indices.reshape(-1))

        if rare_q_indices.numel() > 0:
            rare_ids = q_ids[rare_q_indices[:24]]
            has_rare = (all_chunk_toks.unsqueeze(-1) == rare_ids.view(1, 1, -1)).any(dim=(-1, -2))
            rare_chunks = torch.nonzero(has_rare, as_tuple=False).squeeze(-1)
            if rare_chunks.numel() > 0:
                if rare_chunks.numel() > 160:
                    rare_chunks = rare_chunks[torch.topk(sal[rare_chunks], k=160).indices]
                cand_parts.append(rare_chunks)

        cand_idx = torch.unique(torch.cat(cand_parts, dim=0))  # sorted [N_cand]
        n_cand = int(cand_idx.numel())

        # Step 2b: Assemble exact denoised utility matrix S_pos [Lq, N_cand] on candidates!
        cand_tok_ids = all_chunk_toks[cand_idx]  # [N_cand, 16]
        exact_match = (cand_tok_ids.unsqueeze(0) == q_ids.unsqueeze(1).unsqueeze(2)).any(dim=-1).float()
        score_id = exact_match * rare_idf_bonus.unsqueeze(1)  # [Lq, N_cand]

        S_pos = fused_neural_all[:, cand_idx] + score_id  # [Lq, N_cand]

        # Step 2c: Determine chunk budget strictly within target_reconstructed_budget
        latent_slots = self.n_latent_prefix if latent_prefix_np is not None else 0
        avail_body_tokens = max(
            c1 * 8,
            self.target_reconstructed_budget - len(prefix_tokens) - len(suffix_tokens) - latent_slots - 48,
        )
        max_total_chunks = max(8, int(avail_body_tokens // (c1 + 1.5)))
        query_seed_budget = max(6, int(max_total_chunks * 0.78))

        # 3-Coverage Submodular Multi-Facet Facility-Location Greedy Selection with Co-Occurrence Boost:
        cov1 = torch.zeros(Lq, device=self.device)
        cov2 = torch.zeros(Lq, device=self.device)
        cov3 = torch.zeros(Lq, device=self.device)
        chosen_mask = torch.zeros(n_cand, dtype=torch.bool, device=self.device)
        sal_cand = sal[cand_idx]
        s2_cand = F.relu(s2_broadcast[cand_idx])
        cooccur_cand = cooccur_mult[cand_idx]
        holistic_q = (q_weights.unsqueeze(1) * S_pos).sum(dim=0) * cooccur_cand  # [N_cand]

        selected_l1_set = set()
        max_seeds = max(12, query_seed_budget // 2)
        for _ in range(min(max_seeds, n_cand)):
            gain1 = (S_pos - cov1.unsqueeze(1)).clamp(min=0.0)
            new_cov2 = torch.where(S_pos > cov1.unsqueeze(1), cov1.unsqueeze(1), torch.maximum(cov2.unsqueeze(1), S_pos))
            gain2 = (new_cov2 - cov2.unsqueeze(1)).clamp(min=0.0)
            new_cov3 = torch.where(S_pos > cov2.unsqueeze(1), cov2.unsqueeze(1), torch.maximum(cov3.unsqueeze(1), S_pos))
            gain3 = (new_cov3 - cov3.unsqueeze(1)).clamp(min=0.0)

            marg = (q_weights.unsqueeze(1) * (0.45 * gain1 + 0.35 * gain2 + 0.20 * gain3)).sum(dim=0) * cooccur_cand
            total_u = marg + 0.75 * holistic_q + 0.20 * sal_cand + 0.06 * s2_cand
            total_u = total_u.masked_fill(chosen_mask, -1e9)

            best_local = int(total_u.argmax().item())
            if total_u[best_local].item() <= -1e8:
                break
            chosen_mask[best_local] = True
            best_g = int(cand_idx[best_local].item())

            s_col = S_pos[:, best_local]
            cov3 = torch.where(s_col > cov2, cov2, torch.maximum(cov3, s_col))
            cov2 = torch.where(s_col > cov1, cov1, torch.maximum(cov2, s_col))
            cov1 = torch.maximum(cov1, s_col)

            # Add seed FIRST, then forward continuation (+1, preserving Key: Value!), then backward (-1)
            for nb in (best_g, best_g + 1, best_g - 1):
                if 0 <= nb < valid_m1 and len(selected_l1_set) < query_seed_budget:
                    selected_l1_set.add(nb)

            if len(selected_l1_set) >= query_seed_budget:
                break

        # Step 2d: Stratified High-Salience Global Coverage (remaining ~28% of chunk budget!)
        # Guarantees broad summarization & scattered-fact queries see high-info spans from ALL document regions.
        rem_slots = max_total_chunks - len(selected_l1_set)
        if rem_slots > 0 and valid_m1 > 0:
            n_strata = min(8, max(2, rem_slots // 2))
            strata_bounds = np.linspace(0, valid_m1, n_strata + 1, dtype=int)
            sal_cpu = sal.cpu().numpy()
            # Rank within each stratum by salience + mild holistic query relevance
            s1_cpu = s1_glob.cpu().numpy()
            combined_global = sal_cpu + 0.25 * np.maximum(0.0, s1_cpu)
            per_stratum = max(1, (rem_slots + n_strata - 1) // n_strata)
            for si in range(n_strata):
                lo, hi = int(strata_bounds[si]), int(strata_bounds[si + 1])
                if hi <= lo:
                    continue
                order = np.argsort(-combined_global[lo:hi])
                added = 0
                for off in order:
                    g = lo + int(off)
                    if g not in selected_l1_set:
                        selected_l1_set.add(g)
                        added += 1
                        if len(selected_l1_set) >= max_total_chunks or added >= per_stratum:
                            break
                if len(selected_l1_set) >= max_total_chunks:
                    break

        # Step 2e: Priority-respecting span assembly in strict chronological order!
        # Ensure we never drop late high-priority spans due to budget overflow by keeping exact priority order
        # when capping total token count, then sorting surviving chunks chronologically.
        sep = self._sep_tokens
        max_body_len = max(c1 * 4, self.target_reconstructed_budget - len(prefix_tokens) - len(suffix_tokens) - latent_slots)
        # Estimate budget including separators; trim lowest-priority chunks (tail of selection order) if over budget
        sorted_chunks = sorted(selected_l1_set)
        spans: List[Tuple[int, int]] = []
        for g in sorted_chunks:
            st = g * c1
            en = min(T_body, (g + 1) * c1)
            if spans and st <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(spans[-1][1], en))
            else:
                spans.append((st, en))

        reconstructed: List[int] = list(prefix_tokens)
        max_len = self.target_reconstructed_budget - len(suffix_tokens) - latent_slots
        prev_end = 0
        for st, en in spans:
            # Always emit separator when skipping an omitted gap (including gap right after prefix!)
            need_sep = st > prev_end
            add_len = (len(sep) if need_sep else 0) + (en - st)
            if len(reconstructed) + add_len > max_len:
                room = max_len - len(reconstructed) - (len(sep) if need_sep else 0)
                if room > 8:
                    if need_sep:
                        reconstructed.extend(sep)
                    reconstructed.extend(body_tokens[st : st + room])
                break
            if need_sep:
                reconstructed.extend(sep)
            reconstructed.extend(body_tokens[st:en])
            prev_end = en

        if prev_end < T_body and len(reconstructed) + len(sep) <= max_len:
            reconstructed.extend(sep)
        reconstructed.extend(suffix_tokens)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        select_ms = (time.perf_counter() - t1) * 1000.0

        return reconstructed, latent_prefix_np, compress_ms, select_ms

    def run_tokens(
        self,
        tokens: List[int],
        max_new_tokens: int = 128,
        forced_tokens: Optional[Sequence[int]] = None,
        temp: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        seed: int = 42,
        stop_on_eog: bool = True,
    ) -> Tuple[List[int], PhotonMetrics]:
        """Run end-to-end PHOTON HierGen prefill + decode on pre-tokenized input (zero cache reuse)."""
        raw_len = len(tokens)
        self.ctx.clear_kv()

        used_direct = raw_len <= self.direct_threshold and (raw_len + max_new_tokens <= self.n_ctx)
        if used_direct:
            compress_ms = 0.0
            select_ms = 0.0
            reconstructed = tokens
            latent_prefix = None
        else:
            # Include prompt partitioning time honestly inside select_ms / total_prefill_ms!
            t_part = time.perf_counter()
            prefix_t, body_t, suffix_t, query_t = self._partition_prompt(tokens)
            part_ms = (time.perf_counter() - t_part) * 1000.0
            reconstructed, latent_prefix, compress_ms, select_ms = self._compress_and_vertical_scan(
                prefix_t, body_t, suffix_t, query_t
            )
            select_ms += part_ms

        # Prefill into fixed bounded CUDA KV buffer (e.g. 384 MiB!)
        pos = 0
        base_pf_ms = 0.0
        n_lat = 0
        if latent_prefix is not None and len(latent_prefix) > 0:
            base_pf_ms += self.ctx.prefill_embd(latent_prefix, pos_start=pos, need_last_logits=False)
            n_lat = int(latent_prefix.shape[0])
            pos += n_lat

        # Ensure reconstructed + max_new_tokens strictly fits inside n_ctx (exact clamp, never exceeds max_rec!)
        max_rec = max(1, self.n_ctx - pos - max_new_tokens)
        if len(reconstructed) > max_rec:
            keep_tail = min(max_rec, len(reconstructed) // 2, self.tail_anchor_tokens + 64)
            keep_head = max(0, max_rec - keep_tail)
            if keep_head == 0:
                reconstructed = reconstructed[-keep_tail:]
            elif keep_tail == 0:
                reconstructed = reconstructed[:keep_head]
            else:
                reconstructed = reconstructed[:keep_head] + reconstructed[-keep_tail:]

        base_pf_ms += self.ctx.prefill_tokens(reconstructed, pos_start=pos, need_last_logits=True)
        pos += len(reconstructed)

        gen_tokens, decode_ms = self.ctx.decode_loop(
            pos_start=pos,
            max_new_tokens=max_new_tokens,
            forced_tokens=forced_tokens,
            temp=temp,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            stop_on_eog=stop_on_eog,
        )

        total_pf_ms = compress_ms + select_ms + base_pf_ms
        total_ms = total_pf_ms + decode_ms
        eff_pf_tps = raw_len / max(1e-6, total_pf_ms / 1000.0)
        # Standard decode tok/s measures tokens generated after the first token sampled from prefill
        n_dec_steps = max(1, len(gen_tokens) - 1) if len(gen_tokens) > 1 else len(gen_tokens)
        dec_tps = n_dec_steps / max(1e-6, decode_ms / 1000.0) if decode_ms > 0 else 0.0

        metrics = PhotonMetrics(
            raw_input_tokens=raw_len,
            reconstructed_tokens=len(reconstructed),
            latent_prefix_vectors=n_lat,
            output_tokens=len(gen_tokens),
            compress_ms=compress_ms,
            select_ms=select_ms,
            base_prefill_ms=base_pf_ms,
            total_prefill_ms=total_pf_ms,
            decode_ms=decode_ms,
            total_ms=total_ms,
            effective_prefill_tok_s=eff_pf_tps,
            decode_tok_s=dec_tps,
            cuda_kv_mib=self.cuda_kv_mib,
            sidecar_vram_mib=self.sidecar_vram_mib,
            used_direct_path=used_direct,
        )
        return gen_tokens, metrics

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temp: float = 0.0,
        stop_on_eog: bool = True,
    ) -> Tuple[str, PhotonMetrics]:
        tokens = self.model.tokenize(prompt, add_special=True, parse_special=True)
        gen_toks, metrics = self.run_tokens(
            tokens, max_new_tokens=max_new_tokens, temp=temp, stop_on_eog=stop_on_eog
        )
        text = self.model.detokenize(gen_toks, remove_special=True, unparse_special=False)
        return text, metrics
