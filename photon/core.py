"""Faithful PyTorch implementation of Fujitsu PHOTON (ACL 2026 / arXiv:2512.20687).

Implements:
- L-level Bottom-Up Hierarchical Encoder (ContextChunker + causal ContextEncoder with true YaRN RoPE + KV cache)
- L-level Top-Down Hierarchical Decoder (ContextConverter + chunk-parallel bounded LocalContextDecoder)
- Exact train/inference causal conditioning alignment across all levels (verified by unit tests!)
- Exact PHOTON loss (Eq. 1): L_token + alpha * L_rec summing cosine distance across ALL levels l=1..L
- Both HierGen (bottom-up re-encoding) and RecGen (recursive bottleneck update; Theorem B.6 exactness)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PhotonConfig:
    vocab_size: int = 32000
    hidden_size: int = 512
    intermediate_size: int = 1536
    num_heads: int = 8
    num_kv_heads: int = 8
    chunk_lengths: Tuple[int, ...] = (4, 4)      # C_1, C_2, ..., C_L
    converter_lengths: Tuple[int, ...] = (2, 2)  # R_1, R_2, ..., R_L
    encoder_layers: Tuple[int, ...] = (2, 2)
    decoder_layers: Tuple[int, ...] = (2, 2)
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    max_seq_len: int = 2048
    yarn_scale: float = 1.0       # s > 1.0 enables frequency-dependent YaRN (Peng et al., ICLR 2024)
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0
    alpha_rec: float = 0.3

    @property
    def num_levels(self) -> int:
        return len(self.chunk_lengths)

    @property
    def meta_context_len(self) -> int:
        prod = 1
        for c in self.chunk_lengths:
            prod *= c
        return prod


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def _build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
    yarn_scale: float = 1.0,
    orig_max_len: int = 2048,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Build RoPE (cos, sin, mscale) with true frequency-dependent YaRN interpolation (Peng et al., 2024)."""
    dim_idx = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
    inv_freq_base = 1.0 / (theta ** (dim_idx / head_dim))

    if yarn_scale > 1.0:
        # YaRN NTK-by-parts frequency-dependent ramp gamma(r) in [0, 1]
        wavelengths = 2.0 * math.pi / inv_freq_base
        r = orig_max_len / wavelengths  # number of rotations within original context window
        # gamma = 0 -> full interpolation (low freq); gamma = 1 -> no interpolation (high freq)
        gamma = ((r - beta_slow) / max(1e-6, beta_fast - beta_slow)).clamp(0.0, 1.0)
        inv_freq = (1.0 - gamma) * (inv_freq_base / yarn_scale) + gamma * inv_freq_base
        # YaRN attention temperature factor: sqrt(1/t) = 0.1 * ln(s) + 1.0
        mscale = 0.1 * math.log(yarn_scale) + 1.0
    else:
        inv_freq = inv_freq_base
        mscale = 1.0

    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return (emb.cos() * mscale).to(dtype), (emb.sin() * mscale).to(dtype), mscale


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos.unsqueeze(0).unsqueeze(0) + rot * sin.unsqueeze(0).unsqueeze(0)


class KVCache:
    """Per-layer streaming KV cache for a single causal Transformer stack."""

    def __init__(self, num_layers: int) -> None:
        self.keys: List[Optional[torch.Tensor]] = [None] * num_layers
        self.values: List[Optional[torch.Tensor]] = [None] * num_layers

    @property
    def seq_len(self) -> int:
        return 0 if self.keys[0] is None else int(self.keys[0].shape[2])

    def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.keys[layer_idx] is None:
            self.keys[layer_idx] = k
            self.values[layer_idx] = v
        else:
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], k], dim=2)
            self.values[layer_idx] = torch.cat([self.values[layer_idx], v], dim=2)
        return self.keys[layer_idx], self.values[layer_idx]

    def memory_bytes(self) -> int:
        total = 0
        for k, v in zip(self.keys, self.values):
            if k is not None:
                total += k.numel() * k.element_size() + v.numel() * v.element_size()
        return total


class LlamaBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        num_kv_heads: int,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        assert hidden_size % num_heads == 0
        assert num_heads % num_kv_heads == 0
        self.n_rep = num_heads // num_kv_heads

        self.attn_norm = RMSNorm(hidden_size, rms_norm_eps)
        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=False)

        self.ffn_norm = RMSNorm(hidden_size, rms_norm_eps)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        B, T, D = x.shape
        h = self.attn_norm(x)
        q = self.q_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if kv_cache is not None and hasattr(kv_cache, "append_and_attend"):
            # Native Google TurboQuant / Bit-Packed Triton KV cache path!
            if getattr(kv_cache, "supports_native_gqa", False):
                attn_out = kv_cache.append_and_attend(layer_idx, q, k, v, is_causal=(T > 1))
            else:
                k_attn = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
                v_attn = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v
                attn_out = kv_cache.append_and_attend(layer_idx, q, k_attn, v_attn, is_causal=(T > 1))
        else:
            if kv_cache is not None:
                k, v = kv_cache.update(layer_idx, k, v)

            if self.n_rep > 1:
                k_attn = k.repeat_interleave(self.n_rep, dim=1)
                v_attn = v.repeat_interleave(self.n_rep, dim=1)
            else:
                k_attn, v_attn = k, v

            is_causal = kv_cache is None or T > 1
            if kv_cache is not None and T > 1 and k_attn.shape[2] > T:
                past = k_attn.shape[2] - T
                mask = torch.ones((T, k_attn.shape[2]), device=x.device, dtype=torch.bool).tril(diagonal=past)
                attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=mask)
            else:
                attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=is_causal)

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o_proj(attn_out)

        h2 = self.ffn_norm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class CausalTransformerStack(nn.Module):
    """Reusable LLaMA-style causal Transformer stack for ContextEncoder and LocalContextDecoder."""

    def __init__(
        self,
        num_layers: int,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        num_kv_heads: int,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        yarn_scale: float = 1.0,
        orig_max_len: int = 2048,
        yarn_beta_fast: float = 32.0,
        yarn_beta_slow: float = 1.0,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                LlamaBlock(hidden_size, intermediate_size, num_heads, num_kv_heads, rms_norm_eps)
                for _ in range(num_layers)
            ]
        )
        self.norm = RMSNorm(hidden_size, rms_norm_eps)
        self.head_dim = hidden_size // num_heads
        self.rope_theta = rope_theta
        self.yarn_scale = yarn_scale
        self.orig_max_len = orig_max_len
        self.yarn_beta_fast = yarn_beta_fast
        self.yarn_beta_slow = yarn_beta_slow

    def forward(self, x: torch.Tensor, kv_cache: Optional[KVCache] = None) -> torch.Tensor:
        past_len = kv_cache.seq_len if kv_cache is not None else 0
        T = x.shape[1]
        cos_all, sin_all, _ = _build_rope_cache(
            past_len + T,
            self.head_dim,
            self.rope_theta,
            x.device,
            x.dtype,
            yarn_scale=self.yarn_scale,
            orig_max_len=self.orig_max_len,
            beta_fast=self.yarn_beta_fast,
            beta_slow=self.yarn_beta_slow,
        )
        cos = cos_all[past_len : past_len + T]
        sin = sin_all[past_len : past_len + T]

        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, kv_cache=kv_cache, layer_idx=i)
        return self.norm(x)


class ContextChunker(nn.Module):
    """C_theta^(l): compresses C_l adjacent level-(l-1) states into 1 level-l chunk vector."""

    def __init__(self, chunk_len: int, in_dim: int, out_dim: int, use_linear: bool = True) -> None:
        super().__init__()
        self.chunk_len = chunk_len
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.use_linear = use_linear
        if use_linear:
            self.proj = nn.Linear(chunk_len * in_dim, out_dim, bias=False)
        else:
            assert chunk_len * in_dim == out_dim, "Pure concatenation requires chunk_len * in_dim == out_dim"
            self.proj = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, M, D = x.shape
        assert M % self.chunk_len == 0, f"Length {M} not divisible by chunk_len {self.chunk_len}"
        grouped = x.reshape(B, M // self.chunk_len, self.chunk_len * D)
        return self.proj(grouped) if self.proj is not None else grouped


class ContextConverter(nn.Module):
    """U_theta^(l): expands a single level-l latent into R_l conditioning vectors for level-(l-1)."""

    def __init__(self, in_dim: int, out_dim: int, num_cond: int) -> None:
        super().__init__()
        self.num_cond = num_cond
        self.out_dim = out_dim
        self.conv = nn.Conv1d(in_dim, num_cond * out_dim, kernel_size=1, bias=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B, M, D = z.shape
        out = self.conv(z.transpose(1, 2)).transpose(1, 2)
        return out.reshape(B, M, self.num_cond, self.out_dim)


class PhotonLM(nn.Module):
    """Complete L-level PHOTON Language Model (Fujitsu ACL 2026) with exact train/gen conditioning alignment.

    Causal alignment rule (eliminates any train/inference parent-chunk mismatch):
      - Only the TOP level (l = L) right-shifts the encoder stream by 1 meta-context using `start_latent_top`
        so meta-context g attends strictly to encoder state X^(L)_{g-1} (strictly prior tokens < J_g!).
      - Every top-down decoder level D^(l) predicts the C_l states belonging to chunk g directly from its
        parent latent (for l=L, that is shifted X^(L)_{g-1}; for l<L, that is the ALREADY causally predicted
        child latent X_hat^(l)_j!). Because X_hat^(L-1)_{g, j} is generated strictly from X^(L)_{g-1} and
        earlier intra-meta-context states, passing it directly into D^(l-1) is 100% strictly causal AND
        matches autoregressive generation in `_decode_one_meta_context` BIT-FOR-BIT!
    """

    def __init__(self, cfg: PhotonConfig) -> None:
        super().__init__()
        self.cfg = cfg
        D = cfg.hidden_size
        C1 = cfg.chunk_lengths[0]
        assert D % C1 == 0, "hidden_size must be divisible by C_1 for level-1 concat chunking"

        self.enc_embed = nn.Embedding(cfg.vocab_size, D // C1)
        self.dec_embed = nn.Embedding(cfg.vocab_size, D)
        # Projects D -> D/C1 for L=1 RecGen bottleneck compatibility & level-0 Eq. 1 reconstruction alignment
        self.l0_rec_proj = nn.Linear(D, D // C1, bias=False)

        self.chunkers = nn.ModuleList()
        self.encoders = nn.ModuleList()
        cum_c = 1
        for l in range(cfg.num_levels):
            c_l = cfg.chunk_lengths[l]
            cum_c *= c_l
            if l == 0:
                self.chunkers.append(ContextChunker(c_l, D // C1, D, use_linear=False))
            else:
                self.chunkers.append(ContextChunker(c_l, D, D, use_linear=True))
            self.encoders.append(
                CausalTransformerStack(
                    num_layers=cfg.encoder_layers[l],
                    hidden_size=D,
                    intermediate_size=cfg.intermediate_size,
                    num_heads=cfg.num_heads,
                    num_kv_heads=cfg.num_kv_heads,
                    rms_norm_eps=cfg.rms_norm_eps,
                    rope_theta=cfg.rope_theta,
                    yarn_scale=cfg.yarn_scale,
                    orig_max_len=max(1, cfg.max_seq_len // cum_c),
                    yarn_beta_fast=cfg.yarn_beta_fast,
                    yarn_beta_slow=cfg.yarn_beta_slow,
                )
            )

        # Learned starting top-level latent X^(L)_0 (Paper Sec 2.1.2)
        self.start_latent_top = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.converters = nn.ModuleList(
            [ContextConverter(D, D, cfg.converter_lengths[l]) for l in range(cfg.num_levels)]
        )
        self.decoders = nn.ModuleList(
            [
                CausalTransformerStack(
                    num_layers=cfg.decoder_layers[l],
                    hidden_size=D,
                    intermediate_size=cfg.intermediate_size,
                    num_heads=cfg.num_heads,
                    num_kv_heads=cfg.num_kv_heads,
                    rms_norm_eps=cfg.rms_norm_eps,
                    rope_theta=cfg.rope_theta,
                    yarn_scale=1.0,  # Local decoder span is strictly bounded by R_l + C_l
                )
                for l in range(cfg.num_levels)
            ]
        )
        self.lm_head = nn.Linear(D, cfg.vocab_size, bias=False)

    def encode_hierarchy(
        self,
        input_ids: torch.Tensor,
        enc_caches: Optional[List[KVCache]] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Run bottom-up encoder hierarchy: returns (X_levels[0..L], A_levels[1..L])."""
        X_levels: List[torch.Tensor] = [self.enc_embed(input_ids)]  # X^(0): [B, T, D/C1]
        A_levels: List[torch.Tensor] = []
        for l in range(self.cfg.num_levels):
            A_l = self.chunkers[l](X_levels[-1])
            cache_l = enc_caches[l] if enc_caches is not None else None
            X_l = self.encoders[l](A_l, kv_cache=cache_l)
            A_levels.append(A_l)
            X_levels.append(X_l)
        return X_levels, A_levels

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Exact causal forward pass matching autoregressive generation bit-for-bit on ground-truth tokens!

        Computes logits, L_token, and full multi-level Eq. 1 recursive loss L_rec (including l=1..L).
        """
        B, T = input_ids.shape
        B_meta = self.cfg.meta_context_len
        L = self.cfg.num_levels
        assert T % B_meta == 0, f"Training seq_len {T} must be divisible by C_<=L = {B_meta}"

        X_levels, _ = self.encode_hierarchy(input_ids)
        dec_tok_emb = self.dec_embed(input_ids)  # [B, T, D]

        # Shift ONLY top-level stream X^(L) right by 1 meta-context so meta-context g sees X^(L)_{g-1}
        X_top = X_levels[L]  # [B, M_L, D]
        start_top = self.start_latent_top.expand(B, 1, -1).to(X_top.dtype)
        parent_stream = torch.cat([start_top, X_top[:, :-1, :]], dim=1)  # [B, M_L, D]

        rec_losses: List[torch.Tensor] = []
        for l in reversed(range(L)):
            c_l = self.cfg.chunk_lengths[l]
            r_l = self.cfg.converter_lengths[l]
            M_l = parent_stream.shape[1]

            U_l = self.converters[l](parent_stream)  # [B, M_l, R_l, D]

            if l == 0:
                # Base level: teacher-force previous tokens inside each chunk (exact match to sampling!)
                lower_chunks = dec_tok_emb.reshape(B, M_l, c_l, self.cfg.hidden_size)
                if c_l > 1:
                    local_in = torch.cat([U_l, lower_chunks[:, :, :-1, :]], dim=2)
                else:
                    local_in = U_l
                flat_out = self.decoders[0](local_in.reshape(B * M_l, r_l + c_l - 1, self.cfg.hidden_size))
                pred_chunks = flat_out[:, r_l - 1 :, :].reshape(B, M_l * c_l, self.cfg.hidden_size)

                # Eq. 1 level-1 reconstruction term: D(proj(X_hat^(0)), X^(0)) = 1 - cos
                x0_hat = self.l0_rec_proj(pred_chunks)
                cos_dist_0 = 1.0 - F.cosine_similarity(x0_hat.float(), X_levels[0].float(), dim=-1)
                rec_losses.append(cos_dist_0.mean())
            else:
                # Intermediate latent level: run c_l autoregressive local steps directly (tiny c_l=4, parallel
                # across all B*M_l chunks!) so intermediate inputs match generation 100% with ZERO exposure gap!
                local_cache = KVCache(len(self.decoders[l].layers))
                u_flat = U_l.reshape(B * M_l, r_l, self.cfg.hidden_size)
                h = self.decoders[l](u_flat, kv_cache=local_cache)
                cur = h[:, -1:, :]  # [B*M_l, 1, D]
                steps_out = [cur]
                for _ in range(c_l - 1):
                    cur = self.decoders[l](cur, kv_cache=local_cache)
                    steps_out.append(cur)
                pred_chunks = torch.cat(steps_out, dim=1).reshape(B, M_l * c_l, self.cfg.hidden_size)

                # Eq. 1 intermediate level reconstruction term: D(X_hat^(l), X^(l)) = 1 - cos
                cos_dist_l = 1.0 - F.cosine_similarity(pred_chunks.float(), X_levels[l].float(), dim=-1)
                rec_losses.append(cos_dist_l.mean())

            parent_stream = pred_chunks

        logits = self.lm_head(parent_stream)  # [B, T, V]
        l_rec = torch.stack(rec_losses).sum()

        out: Dict[str, torch.Tensor] = {"logits": logits, "loss_rec": l_rec}
        if labels is not None:
            l_token = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
            out["loss_token"] = l_token
            out["loss"] = l_token + self.cfg.alpha_rec * l_rec
        return out

    @torch.no_grad()
    def _decode_one_meta_context(
        self,
        top_latent: torch.Tensor,  # [B, 1, D]
        temperature: float = 0.0,
        forced_tokens: Optional[torch.Tensor] = None,  # [B, C_<=L] for exact teacher-forced verification
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Recursively decode one meta-context (C_<=L tokens) top-down from top_latent.

        Returns:
            tokens: [B, C_<=L] generated token IDs
            bottleneck_recon: [B, C_L, D_bot] decoder-side X_hat^(L-1) for RecGen
            all_logits: [B, C_<=L, V] step logits (for exact train/inference parity checks)
        """
        L = self.cfg.num_levels
        tok_cursor = [0]

        def decode_level(level_idx: int, parent_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            c_l = self.cfg.chunk_lengths[level_idx]
            u_prefix = self.converters[level_idx](parent_vec).squeeze(1)  # [B, R_l, D]
            local_cache = KVCache(len(self.decoders[level_idx].layers))

            h = self.decoders[level_idx](u_prefix, kv_cache=local_cache)
            pred_state = h[:, -1:, :]  # [B, 1, D]

            if level_idx == 0:
                gen_tokens: List[torch.Tensor] = []
                gen_states: List[torch.Tensor] = []
                gen_logits: List[torch.Tensor] = []
                for j in range(c_l):
                    gen_states.append(pred_state)
                    logits = self.lm_head(pred_state.squeeze(1))  # [B, V]
                    gen_logits.append(logits)
                    if forced_tokens is not None:
                        tok = forced_tokens[:, tok_cursor[0]]
                    elif temperature <= 0.0:
                        tok = logits.argmax(dim=-1)
                    else:
                        probs = F.softmax(logits / temperature, dim=-1)
                        tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
                    tok_cursor[0] += 1
                    gen_tokens.append(tok)
                    if j + 1 < c_l:
                        tok_emb = self.dec_embed(tok).unsqueeze(1)
                        pred_state = self.decoders[0](tok_emb, kv_cache=local_cache)
                states_cat = torch.cat(gen_states, dim=1)
                # For L=1, bottleneck is level 0 of width D/C1; project via l0_rec_proj
                bot = self.l0_rec_proj(states_cat) if L == 1 else states_cat
                return torch.stack(gen_tokens, dim=1), bot, torch.stack(gen_logits, dim=1)
            else:
                child_states: List[torch.Tensor] = []
                child_tokens: List[torch.Tensor] = []
                child_logits: List[torch.Tensor] = []
                for j in range(c_l):
                    child_states.append(pred_state)
                    toks_j, _, logs_j = decode_level(level_idx - 1, pred_state)
                    child_tokens.append(toks_j)
                    child_logits.append(logs_j)
                    if j + 1 < c_l:
                        pred_state = self.decoders[level_idx](pred_state, kv_cache=local_cache)
                return (
                    torch.cat(child_tokens, dim=1),
                    torch.cat(child_states, dim=1),
                    torch.cat(child_logits, dim=1),
                )

        return decode_level(L - 1, top_latent)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        num_meta_contexts: int = 4,
        mode: str = "recgen",
        temperature: float = 0.0,
        forced_continuation: Optional[torch.Tensor] = None,
        exact_bottleneck_override: Optional[torch.Tensor] = None,
        turbo_k_spec=None,
        turbo_v_spec=None,
        triton_turbo_mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        """Generate continuations via 'hiergen' or 'recgen', optionally with TurboQuant or Bit-Packed Triton KV cache."""
        assert mode in ("hiergen", "recgen")
        B, T = prompt_ids.shape
        B_meta = self.cfg.meta_context_len
        assert T % B_meta == 0, f"Prompt length {T} must be divisible by meta_context_len {B_meta}"
        L = self.cfg.num_levels

        if triton_turbo_mode is not None:
            from .triton_turboquant import TritonPackedKVCache
            head_dim = self.cfg.hidden_size // self.cfg.num_heads
            enc_caches = [
                TritonPackedKVCache(len(self.encoders[l].layers), head_dim, mode=triton_turbo_mode, device=prompt_ids.device, seed=1000 + l * 100)
                for l in range(L)
            ]
        elif turbo_k_spec is not None and turbo_v_spec is not None:
            from .turboquant import TurboQuantKVCache
            head_dim = self.cfg.hidden_size // self.cfg.num_heads
            enc_caches = [
                TurboQuantKVCache(len(self.encoders[l].layers), head_dim, turbo_k_spec, turbo_v_spec, prompt_ids.device)
                for l in range(L)
            ]
        else:
            enc_caches = [KVCache(len(self.encoders[l].layers)) for l in range(L)]

        X_levels, _ = self.encode_hierarchy(prompt_ids, enc_caches=enc_caches)
        top_state = X_levels[L][:, -1:, :]  # X^(L)_g: [B, 1, D]

        if mode == "recgen":
            top_cache = enc_caches[L - 1]
            enc_caches = [None] * (L - 1) + [top_cache]  # type: ignore[list-item]

        generated_chunks: List[torch.Tensor] = []
        logits_chunks: List[torch.Tensor] = []
        for step_m in range(num_meta_contexts):
            f_slice = (
                forced_continuation[:, step_m * B_meta : (step_m + 1) * B_meta]
                if forced_continuation is not None
                else None
            )
            tok_chunk, bottleneck_recon, step_logits = self._decode_one_meta_context(
                top_state, temperature=temperature, forced_tokens=f_slice
            )
            generated_chunks.append(tok_chunk)
            logits_chunks.append(step_logits)

            if mode == "recgen":
                if exact_bottleneck_override is not None:
                    bot = exact_bottleneck_override[:, step_m * self.cfg.chunk_lengths[L - 1] : (step_m + 1) * self.cfg.chunk_lengths[L - 1]]
                else:
                    bot = bottleneck_recon
                a_top = self.chunkers[L - 1](bot)
                top_state = self.encoders[L - 1](a_top, kv_cache=enc_caches[L - 1])
            else:
                X_new, _ = self.encode_hierarchy(tok_chunk, enc_caches=enc_caches)
                top_state = X_new[L][:, -1:, :]

        kv_bytes = 0.0
        for c in enc_caches:
            if c is None:
                continue
            if hasattr(c, "theoretical_packed_bytes"):
                kv_bytes += c.theoretical_packed_bytes()
            else:
                kv_bytes += float(c.memory_bytes())
        return torch.cat(generated_chunks, dim=1), {
            "global_kv_bytes": kv_bytes,
            "logits": torch.cat(logits_chunks, dim=1),
        }
