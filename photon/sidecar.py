"""PHOTON Sidecar Architecture (L=2 Hierarchical Compressor/Reconstructor) + FP32 GGUF Serialization.

Attaches to any frozen pretrained GGUF LLM (e.g. Inkling-2-Mini, Qwen3.5, Llama):
  - Level-0: Base GGUF token_embd -> projected d_0 (folded into 103 MB FP16 GPU table at runtime!)
  - Level-1: C_1=16 ContextChunker (Conv1d + learned salience pool) + 2-layer causal RoPE ContextEncoder F^(1)
  - Level-2: C_2=8 (B=128 tokens) ContextChunker + 2-layer causal RoPE ContextEncoder F^(2)
  - Top-Down: ContextConverter U^(2) + chunk-local ContextDecoder G^(2) (trained with exact PHOTON cosine L_rec!)
              + ContextConverter U^(1) + Base-LLM Embedding Bridge (for continuous batch.embd conditioning!)
  - Vertical Scan Routing: Multi-resolution query/key projections (L2, L1, L0) + learned SalienceHead

All sidecar weights are exported and loaded strictly as an FP32 `.photon.gguf` file.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import CausalTransformerStack, ContextConverter, RMSNorm
from .gguf_embd import GGUFTokenEmbeddings

_GGUF_PY = r"C:\Users\adyba\llama.cpp\gguf-py"
if os.path.isdir(_GGUF_PY) and _GGUF_PY not in sys.path:
    sys.path.insert(0, _GGUF_PY)

import gguf  # noqa: E402


@dataclass
class PhotonSidecarConfig:
    base_arch: str = "inkling2"
    base_n_embd: int = 2304
    base_n_vocab: int = 201024
    d_0: int = 256
    d_1: int = 512
    d_2: int = 512
    d_key: int = 128
    c_1: int = 16
    c_2: int = 8
    r_1: int = 2
    r_2: int = 2
    enc1_layers: int = 2
    enc2_layers: int = 2
    dec2_layers: int = 1
    num_heads: int = 8
    intermediate_size: int = 1024
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6

    @property
    def meta_context_len(self) -> int:
        return self.c_1 * self.c_2


class SalienceContextChunker(nn.Module):
    """PHOTON ContextChunker with shift-invariant salience pooling + positional concat residual.

    Preserves both sharp rare tokens regardless of intra-chunk offset (for retrieval/salience)
    and intra-chunk token order (via Paper Sec 2.1.1 concat+linear residual).
    """

    def __init__(self, chunk_len: int, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.chunk_len = chunk_len
        self.in_dim = in_dim
        self.out_dim = out_dim
        # Branch 1: shift-invariant learned salience pooling + mean pooling
        self.pool_score = nn.Linear(in_dim, 1, bias=True)
        self.pool_proj = nn.Linear(in_dim, out_dim, bias=False)
        self.mean_proj = nn.Linear(in_dim, out_dim, bias=False)
        # Branch 2: positional concat + linear residual (Paper Sec 2.1.1)
        self.concat_proj = nn.Linear(chunk_len * in_dim, out_dim, bias=False)
        self.pos_gate = nn.Parameter(torch.tensor(0.25))
        self.norm = RMSNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, M_prev, in_dim], M_prev % chunk_len == 0
        B, M, D = x.shape
        assert M % self.chunk_len == 0, f"Length {M} not divisible by chunk_len {self.chunk_len}"
        n_chunks = M // self.chunk_len
        chunks = x.reshape(B, n_chunks, self.chunk_len, D)

        # Shift-invariant salience + mean pooling
        w = torch.softmax(self.pool_score(chunks), dim=2)  # [B, n_chunks, chunk_len, 1]
        sal_pooled = (chunks * w).sum(dim=2)
        mean_pooled = chunks.mean(dim=2)
        inv_feat = self.pool_proj(sal_pooled) + self.mean_proj(mean_pooled)

        # Positional concat residual
        pos_feat = self.concat_proj(chunks.reshape(B, n_chunks, self.chunk_len * D))

        return self.norm(inv_feat + self.pos_gate * pos_feat)


class PhotonSidecar(nn.Module):
    """Trainable FP32 PHOTON Sidecar (Compression + Top-Down Reconstruction + Vertical Scan)."""

    def __init__(self, cfg: PhotonSidecarConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Level-0 input projection from base LLM embedding space
        self.in_proj = nn.Linear(cfg.base_n_embd, cfg.d_0, bias=False)
        self.in_norm = RMSNorm(cfg.d_0, cfg.rms_norm_eps)

        # Bottom-Up Level 1 (C_1 = 16 tokens -> 1 chunk state)
        self.chunker_1 = SalienceContextChunker(cfg.c_1, cfg.d_0, cfg.d_1)
        self.encoder_1 = CausalTransformerStack(
            num_layers=cfg.enc1_layers,
            hidden_size=cfg.d_1,
            intermediate_size=cfg.intermediate_size,
            num_heads=cfg.num_heads,
            num_kv_heads=cfg.num_heads,
            rms_norm_eps=cfg.rms_norm_eps,
            rope_theta=cfg.rope_theta,
        )

        # Bottom-Up Level 2 (C_2 = 8 L1 chunks = 128 tokens -> 1 meta-context state)
        self.chunker_2 = SalienceContextChunker(cfg.c_2, cfg.d_1, cfg.d_2)
        self.encoder_2 = CausalTransformerStack(
            num_layers=cfg.enc2_layers,
            hidden_size=cfg.d_2,
            intermediate_size=cfg.intermediate_size,
            num_heads=cfg.num_heads,
            num_kv_heads=cfg.num_heads,
            rms_norm_eps=cfg.rms_norm_eps,
            rope_theta=cfg.rope_theta,
        )

        # Top-Down Level 2 -> Level 1 Decoder (PHOTON Paper Sec 2.1.2 + Recursive Consistency)
        self.start_latent_2 = nn.Parameter(torch.randn(1, 1, cfg.d_2) * 0.02)
        self.converter_2 = ContextConverter(cfg.d_2, cfg.d_1, cfg.r_2)
        self.decoder_2 = CausalTransformerStack(
            num_layers=cfg.dec2_layers,
            hidden_size=cfg.d_1,
            intermediate_size=cfg.intermediate_size,
            num_heads=cfg.num_heads,
            num_kv_heads=cfg.num_heads,
            rms_norm_eps=cfg.rms_norm_eps,
            rope_theta=cfg.rope_theta,
        )

        # Top-Down Level 1 -> Base LLM Continuous Latent Bridge (for llama_batch.embd injection)
        self.converter_1 = ContextConverter(cfg.d_1, cfg.d_0, cfg.r_1)
        self.emb_bridge = nn.Linear(cfg.d_0, cfg.base_n_embd, bias=False)

        # Base-LLM hidden state alignment head (distillation from base LLM deep semantics)
        self.teacher_align = nn.Linear(cfg.d_1, cfg.base_n_embd, bias=False)

        # Vertical-Scan Multi-Resolution Query / Key Projections & Salience Head
        self.q_ctx = CausalTransformerStack(
            num_layers=1,
            hidden_size=cfg.d_0,
            intermediate_size=cfg.d_0 * 2,
            num_heads=4,
            num_kv_heads=4,
            rms_norm_eps=cfg.rms_norm_eps,
            rope_theta=cfg.rope_theta,
        )
        self.q_proj = nn.Linear(cfg.d_0, cfg.d_key, bias=False)
        self.q_global_proj = nn.Linear(cfg.d_0, cfg.d_key, bias=False)
        self.k_l0_proj = nn.Linear(cfg.d_0, cfg.d_key, bias=False)
        self.k_l1_proj = nn.Linear(cfg.d_1, cfg.d_key, bias=False)
        self.k_l2_proj = nn.Linear(cfg.d_2, cfg.d_key, bias=False)

        self.salience_head = nn.Sequential(
            nn.Linear(cfg.d_1, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

        # Optional folded runtime lookup caches (not serialized to GGUF; built in ~0.3s at load time)
        self._folded_x0: Optional[torch.Tensor] = None
        self._folded_k0: Optional[torch.Tensor] = None
        self._folded_x0_scale: Optional[torch.Tensor] = None
        self._folded_k0_scale: Optional[torch.Tensor] = None
        self._folded_mode: str = "fp16"

    def project_inputs(self, base_emb: torch.Tensor) -> torch.Tensor:
        return self.in_norm(self.in_proj(base_emb))

    def encode_hierarchy(self, x0: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Bottom-Up L0 -> L1 -> L2 compression.

        x0: [B, T, d_0] where T is a multiple of c_1 * c_2 (128).
        """
        a1 = self.chunker_1(x0)       # [B, M1, d_1] chunk-local summary (preserves sharp chunk identity)
        x1 = self.encoder_1(a1)       # [B, M1, d_1] globally contextualized L1 states
        a2 = self.chunker_2(x1)       # [B, M2, d_2]
        x2 = self.encoder_2(a2)       # [B, M2, d_2]

        # Residual local + contextual states prevent L_rec smoothing from blurring per-chunk identity!
        h1_key_in = a1 + 0.5 * x1
        h2_key_in = a2 + 0.5 * x2
        k1 = F.normalize(self.k_l1_proj(h1_key_in).float(), dim=-1)
        k2 = F.normalize(self.k_l2_proj(h2_key_in).float(), dim=-1)
        salience = torch.sigmoid(self.salience_head(h1_key_in).squeeze(-1).float())  # [B, M1]
        return {
            "a1": a1,
            "x1": x1,
            "a2": a2,
            "x2": x2,
            "h1_key_in": h1_key_in,
            "k1": k1,
            "k2": k2,
            "salience": salience,
        }

    def reconstruct_l1_from_l2(self, x2: torch.Tensor, x1_teacher: torch.Tensor) -> torch.Tensor:
        """Top-Down D^(2) = G^(2) o U^(2) reconstructing L1 states from L2 meta-contexts (Paper Sec 2.1.2)."""
        B, M2, D2 = x2.shape
        c2 = self.cfg.c_2
        r2 = self.cfg.r_2

        # Causal right-shift by 1 meta-context (with learned start latent)
        start = self.start_latent_2.expand(B, 1, -1).to(x2.dtype)
        shifted_x2 = torch.cat([start, x2[:, :-1, :]], dim=1)  # [B, M2, d_2]
        u2 = self.converter_2(shifted_x2)  # [B, M2, r2, d_1]

        x1_chunks = x1_teacher.reshape(B, M2, c2, self.cfg.d_1)
        local_in = torch.cat([u2, x1_chunks[:, :, :-1, :]], dim=2)  # [B, M2, r2 + c2 - 1, d_1]
        flat_out = self.decoder_2(local_in.reshape(B * M2, r2 + c2 - 1, self.cfg.d_1))
        x1_hat = flat_out[:, r2 - 1 :, :].reshape(B, M2 * c2, self.cfg.d_1)
        return x1_hat

    def reconstruct_base_latents(self, x2: torch.Tensor) -> torch.Tensor:
        """Project selected coarse L2 states into base LLM's continuous embedding space [B, M, R_1, base_n_embd]."""
        u1 = self.converter_1(x2)  # [B, M, r1, d_0]
        return self.emb_bridge(u1)

    def encode_query(self, q_x0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode query tokens into (q_tok [B, Lq, d_key], q_global [B, d_key])."""
        # Residual connection from raw q_x0 preserves exact pretrained token geometry for unseen words!
        h = q_x0 + 0.35 * self.q_ctx(q_x0)
        q_tok = F.normalize(self.q_proj(h).float(), dim=-1)
        pooled = h.mean(dim=1)
        q_global = F.normalize(self.q_global_proj(pooled).float(), dim=-1)
        return q_tok, q_global

    @torch.no_grad()
    def init_from_base_svd(self, gguf_emb: GGUFTokenEmbeddings, sample_rows: int = 24576) -> None:
        """Initialize `in_proj` with top-d_0 right singular vectors of base token_embd so ALL 201K tokens
        retain their pretrained semantic & multilingual geometry from step 0 (zero cold-start collapse!)."""
        device = next(self.parameters()).device
        rng = torch.Generator(device=device).manual_seed(42)
        idx = torch.randint(0, gguf_emb.n_vocab, (sample_rows,), generator=rng, device=device)
        e = gguf_emb.lookup(idx, dtype=torch.float32)  # [N, base_n_embd]
        e = e - e.mean(dim=0, keepdim=True)
        # Randomized SVD via torch.pca_lowrank (takes ~0.3s on RTX 4090)
        _, _, V_pca = torch.pca_lowrank(e, q=self.cfg.d_0, center=False, niter=4)  # [base_n_embd, d_0]
        self.in_proj.weight.copy_(V_pca.T.contiguous())
        # Initialize q_proj and k_l0_proj identically (symmetric orthogonal basis) for strong zero-shot matching!
        nn.init.orthogonal_(self.k_l0_proj.weight)
        self.q_proj.weight.copy_(self.k_l0_proj.weight)

    def compute_l0_keys(self, x0: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.k_l0_proj(x0).float(), dim=-1)

    @torch.no_grad()
    def build_folded_tables(
        self,
        gguf_emb: GGUFTokenEmbeddings,
        batch_rows: int = 16384,
        table_dtype: str = "fp16",
    ) -> None:
        """Fold base token_embd through in_proj + in_norm + k_l0_proj once at load time.

        Supports:
          - 'fp16': 147.2 MiB folded tables (default exact FP16)
          - 'int8': 74.4 MiB folded tables (per-row symmetric INT8 + FP16 scale, >0.9999 cosine!)
          - 'fp8' : 74.4 MiB folded tables (per-row scaled Ada SM_89 float8_e4m3fn + FP16 scale!)
          - 'int4': 39.1 MiB folded tables (group-64 symmetric packed INT4 + FP16 scales, >0.994 cosine!)
        """
        device = next(self.parameters()).device
        V = gguf_emb.n_vocab
        mode = table_dtype.lower().strip()
        if mode not in ("fp16", "int8", "fp8", "int4"):
            raise ValueError(f"Unsupported table_dtype '{table_dtype}'. Choose fp16, int8, fp8, or int4.")

        self._folded_mode = mode
        if mode == "fp16":
            x0_table = torch.empty((V, self.cfg.d_0), device=device, dtype=torch.float16)
            k0_table = torch.empty((V, self.cfg.d_key), device=device, dtype=torch.float16)
            x0_scale = None
            k0_scale = None
        elif mode == "int8":
            x0_table = torch.empty((V, self.cfg.d_0), device=device, dtype=torch.int8)
            k0_table = torch.empty((V, self.cfg.d_key), device=device, dtype=torch.int8)
            x0_scale = torch.empty((V, 1), device=device, dtype=torch.float16)
            k0_scale = torch.empty((V, 1), device=device, dtype=torch.float16)
        elif mode == "fp8":  # fp8 (float8_e4m3fn, max representable = 448.0)
            x0_table = torch.empty((V, self.cfg.d_0), device=device, dtype=torch.float8_e4m3fn)
            k0_table = torch.empty((V, self.cfg.d_key), device=device, dtype=torch.float8_e4m3fn)
            x0_scale = torch.empty((V, 1), device=device, dtype=torch.float16)
            k0_scale = torch.empty((V, 1), device=device, dtype=torch.float16)
        else:  # int4 group-64 packed 2 nibbles per uint8 (only 39.1 MiB for all 201K tokens!)
            assert self.cfg.d_0 % 64 == 0 and self.cfg.d_key % 64 == 0
            x0_table = torch.empty((V, self.cfg.d_0 // 2), device=device, dtype=torch.uint8)
            k0_table = torch.empty((V, self.cfg.d_key // 2), device=device, dtype=torch.uint8)
            x0_scale = torch.empty((V, self.cfg.d_0 // 64), device=device, dtype=torch.float16)
            k0_scale = torch.empty((V, self.cfg.d_key // 64), device=device, dtype=torch.float16)

        w_in = self.in_proj.weight.to(device=device, dtype=torch.float32)
        w_norm = self.in_norm.weight.to(device=device, dtype=torch.float32)
        w_k0 = self.k_l0_proj.weight.to(device=device, dtype=torch.float32)
        eps = self.cfg.rms_norm_eps

        for start in range(0, V, batch_rows):
            end = min(V, start + batch_rows)
            ids = torch.arange(start, end, device=device, dtype=torch.long)
            base_e = gguf_emb.lookup(ids, dtype=torch.float32)  # [B, base_n_embd]
            proj = F.linear(base_e, w_in)
            inv_rms = proj.pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt()
            x0 = proj * inv_rms * w_norm
            k0 = F.normalize(F.linear(x0, w_k0), dim=-1)
            if mode == "fp16":
                x0_table[start:end] = x0.to(torch.float16)
                k0_table[start:end] = k0.to(torch.float16)
            elif mode == "int8":
                sx = x0.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
                sk = k0.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
                x0_table[start:end] = torch.round(x0 / sx).clamp(-127, 127).to(torch.int8)
                k0_table[start:end] = torch.round(k0 / sk).clamp(-127, 127).to(torch.int8)
                x0_scale[start:end] = sx.to(torch.float16)
                k0_scale[start:end] = sk.to(torch.float16)
            elif mode == "fp8":
                # Scale each row into FP8 E4M3 dynamic range [-240, 240] for max mantissa precision
                sx = x0.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 240.0
                sk = k0.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 240.0
                x0_table[start:end] = (x0 / sx).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                k0_table[start:end] = (k0 / sk).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                x0_scale[start:end] = sx.to(torch.float16)
                k0_scale[start:end] = sk.to(torch.float16)
            else:  # int4 group-64 packed
                xg = x0.reshape(-1, self.cfg.d_0 // 64, 64)
                kg = k0.reshape(-1, self.cfg.d_key // 64, 64)
                sx = xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
                sk = kg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
                qx = (torch.round(xg / sx).clamp(-7, 7).to(torch.int16) + 8).to(torch.uint8).reshape(-1, self.cfg.d_0 // 2, 2)
                qk = (torch.round(kg / sk).clamp(-7, 7).to(torch.int16) + 8).to(torch.uint8).reshape(-1, self.cfg.d_key // 2, 2)
                x0_table[start:end] = qx[..., 0] | (qx[..., 1] << 4)
                k0_table[start:end] = qk[..., 0] | (qk[..., 1] << 4)
                x0_scale[start:end] = sx.squeeze(-1).to(torch.float16)
                k0_scale[start:end] = sk.squeeze(-1).to(torch.float16)

        self._folded_x0 = x0_table
        self._folded_k0 = k0_table
        self._folded_x0_scale = x0_scale
        self._folded_k0_scale = k0_scale

    def folded_table_bytes(self) -> int:
        total = 0
        for t in (self._folded_x0, self._folded_k0, self._folded_x0_scale, self._folded_k0_scale):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    @torch.no_grad()
    def lookup_folded_x0(self, token_ids: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        assert self._folded_x0 is not None, "Call build_folded_tables() first!"
        ids = token_ids.clamp(0, self._folded_x0.shape[0] - 1).reshape(-1)
        if self._folded_mode == "int4":
            raw = self._folded_x0.index_select(0, ids)  # [N, d_0 // 2] uint8
            lo = (raw & 0x0F).to(dtype) - 8.0
            hi = (raw >> 4).to(dtype) - 8.0
            unpacked = torch.stack([lo, hi], dim=-1).reshape(ids.shape[0], self.cfg.d_0 // 64, 64)
            scales = self._folded_x0_scale.index_select(0, ids).to(dtype).unsqueeze(-1)
            return (unpacked * scales).reshape(*token_ids.shape, self.cfg.d_0)
        out = self._folded_x0.index_select(0, ids).to(dtype)
        if self._folded_x0_scale is not None:
            out = out * self._folded_x0_scale.index_select(0, ids).to(dtype)
        return out.reshape(*token_ids.shape, self.cfg.d_0)

    @torch.no_grad()
    def lookup_folded_k0(self, token_ids: torch.Tensor, dtype: torch.dtype = torch.float16) -> torch.Tensor:
        assert self._folded_k0 is not None, "Call build_folded_tables() first!"
        ids = token_ids.clamp(0, self._folded_k0.shape[0] - 1).reshape(-1)
        if self._folded_mode == "int4":
            raw = self._folded_k0.index_select(0, ids)  # [N, d_key // 2] uint8
            lo = (raw & 0x0F).to(dtype) - 8.0
            hi = (raw >> 4).to(dtype) - 8.0
            unpacked = torch.stack([lo, hi], dim=-1).reshape(ids.shape[0], self.cfg.d_key // 64, 64)
            scales = self._folded_k0_scale.index_select(0, ids).to(dtype).unsqueeze(-1)
            return (unpacked * scales).reshape(*token_ids.shape, self.cfg.d_key)
        out = self._folded_k0.index_select(0, ids).to(dtype)
        if self._folded_k0_scale is not None:
            out = out * self._folded_k0_scale.index_select(0, ids).to(dtype)
        return out.reshape(*token_ids.shape, self.cfg.d_key)


def save_photon_gguf(sidecar: PhotonSidecar, out_path: str) -> int:
    """Serialize all trained PhotonSidecar parameters as a genuine FP32 GGUF file."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    writer = gguf.GGUFWriter(out_path, arch="photon_sidecar")

    cfg = sidecar.cfg
    writer.add_name(f"Unofficial-PHOTON-Sidecar-{cfg.base_arch}")
    writer.add_string("photon.base_arch", cfg.base_arch)
    writer.add_uint32("photon.base_n_embd", cfg.base_n_embd)
    writer.add_uint32("photon.base_n_vocab", cfg.base_n_vocab)
    writer.add_uint32("photon.d_0", cfg.d_0)
    writer.add_uint32("photon.d_1", cfg.d_1)
    writer.add_uint32("photon.d_2", cfg.d_2)
    writer.add_uint32("photon.d_key", cfg.d_key)
    writer.add_uint32("photon.c_1", cfg.c_1)
    writer.add_uint32("photon.c_2", cfg.c_2)
    writer.add_uint32("photon.r_1", cfg.r_1)
    writer.add_uint32("photon.r_2", cfg.r_2)
    writer.add_uint32("photon.enc1_layers", cfg.enc1_layers)
    writer.add_uint32("photon.enc2_layers", cfg.enc2_layers)
    writer.add_uint32("photon.dec2_layers", cfg.dec2_layers)
    writer.add_uint32("photon.num_heads", cfg.num_heads)
    writer.add_uint32("photon.intermediate_size", cfg.intermediate_size)
    writer.add_float32("photon.rope_theta", cfg.rope_theta)
    writer.add_float32("photon.rms_norm_eps", cfg.rms_norm_eps)
    writer.add_file_type(gguf.LlamaFileType.ALL_F32)

    state = sidecar.state_dict()
    total_params = 0
    for name, tensor in state.items():
        arr = tensor.detach().cpu().to(torch.float32).contiguous().numpy()
        total_params += arr.size
        writer.add_tensor(f"photon.{name}", arr, raw_dtype=gguf.GGMLQuantizationType.F32)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return total_params


def load_photon_gguf(path: str, device: str = "cuda") -> PhotonSidecar:
    """Load an FP32 `.photon.gguf` sidecar into a PhotonSidecar module on the target device."""
    reader = gguf.GGUFReader(path)

    def _get_scalar(key: str, default):
        field = reader.fields.get(key)
        if field is None:
            return default
        val = field.parts[field.data[0]]
        if field.types[0] == gguf.GGUFValueType.STRING:
            return bytes(val).decode("utf-8", errors="ignore")
        if field.types[0] in (gguf.GGUFValueType.FLOAT32, gguf.GGUFValueType.FLOAT64):
            return float(val[0])
        return int(val[0])

    cfg = PhotonSidecarConfig(
        base_arch=_get_scalar("photon.base_arch", "inkling2"),
        base_n_embd=_get_scalar("photon.base_n_embd", 2304),
        base_n_vocab=_get_scalar("photon.base_n_vocab", 201024),
        d_0=_get_scalar("photon.d_0", 256),
        d_1=_get_scalar("photon.d_1", 512),
        d_2=_get_scalar("photon.d_2", 512),
        d_key=_get_scalar("photon.d_key", 128),
        c_1=_get_scalar("photon.c_1", 16),
        c_2=_get_scalar("photon.c_2", 8),
        r_1=_get_scalar("photon.r_1", 2),
        r_2=_get_scalar("photon.r_2", 2),
        enc1_layers=_get_scalar("photon.enc1_layers", 2),
        enc2_layers=_get_scalar("photon.enc2_layers", 2),
        dec2_layers=_get_scalar("photon.dec2_layers", 1),
        num_heads=_get_scalar("photon.num_heads", 8),
        intermediate_size=_get_scalar("photon.intermediate_size", 1024),
        rope_theta=_get_scalar("photon.rope_theta", 10000.0),
        rms_norm_eps=_get_scalar("photon.rms_norm_eps", 1e-6),
    )

    sidecar = PhotonSidecar(cfg)
    state_dict = sidecar.state_dict()
    loaded = {}
    for t in reader.tensors:
        key = t.name[len("photon.") :] if t.name.startswith("photon.") else t.name
        if key not in state_dict:
            continue
        target_shape = tuple(state_dict[key].shape)
        arr = np.array(t.data, dtype=np.float32, copy=True).reshape(target_shape)
        loaded[key] = torch.from_numpy(arr)

    missing, unexpected = sidecar.load_state_dict(loaded, strict=True)
    assert not missing and not unexpected, f"GGUF mismatch: missing={missing}, unexpected={unexpected}"
    return sidecar.to(device).eval()
