"""Fast GPU token embedding loader directly from base GGUF files (supports Q8_0, F16, BF16, F32, etc.)."""

from __future__ import annotations

import os
import sys
from typing import Optional

import numpy as np
import torch

_GGUF_PY = r"C:\Users\adyba\llama.cpp\gguf-py"
if os.path.isdir(_GGUF_PY) and _GGUF_PY not in sys.path:
    sys.path.insert(0, _GGUF_PY)

import gguf  # noqa: E402


class GGUFTokenEmbeddings:
    """Keeps base GGUF token_embd.weight compact on GPU (Q8_0 = 492 MB for Inkling-2-Mini)
    and dequantizes looked-up token IDs on the fly in < 0.5 ms for 64K tokens!
    """

    def __init__(
        self,
        gguf_path: str,
        device: str = "cuda",
        apply_embd_norm: bool = True,
    ) -> None:
        self.gguf_path = gguf_path
        self.device = torch.device(device)
        reader = gguf.GGUFReader(gguf_path)

        emb_tensor = None
        norm_tensor = None
        for t in reader.tensors:
            if t.name == "token_embd.weight":
                emb_tensor = t
            elif t.name == "token_embd_norm.weight":
                norm_tensor = t

        if emb_tensor is None:
            raise RuntimeError(f"token_embd.weight not found in {gguf_path}")

        # GGUF shape is [n_embd, n_vocab] (column-major ne[0]=n_embd, ne[1]=n_vocab)
        self.n_embd = int(emb_tensor.shape[0])
        self.n_vocab = int(emb_tensor.shape[1])
        self.qtype = emb_tensor.tensor_type

        if self.qtype == gguf.GGMLQuantizationType.Q8_0:
            # Q8_0 layout: each block of 32 values = 2 bytes fp16 scale + 32 int8 quants = 34 bytes
            assert self.n_embd % 32 == 0
            n_blocks_per_row = self.n_embd // 32
            raw = np.asarray(emb_tensor.data, dtype=np.uint8).reshape(self.n_vocab, n_blocks_per_row, 34)
            scales_u8 = np.ascontiguousarray(raw[:, :, :2])
            scales_f16 = scales_u8.view(np.float16).reshape(self.n_vocab, n_blocks_per_row)
            quants_i8 = np.ascontiguousarray(raw[:, :, 2:]).view(np.int8)

            self._mode = "q8_0"
            self.scales = torch.from_numpy(scales_f16).to(self.device)  # [V, D/32] fp16
            self.quants = torch.from_numpy(quants_i8).to(self.device)   # [V, D/32, 32] int8
            self.weight_f16 = None
        elif self.qtype == gguf.GGMLQuantizationType.BF16:
            # Exact BF16 load (e.g. ISTA-DASLab IQ3_S keeps exact BF16 token_embd)
            raw_u16 = np.array(np.asarray(emb_tensor.data).view(np.uint16).reshape(self.n_vocab, self.n_embd), copy=True)
            self._mode = "bf16"
            self.weight_f16 = torch.from_numpy(raw_u16).view(torch.bfloat16).to(self.device)
            self.scales = None
            self.quants = None
        else:
            # General fallback for F16 / F32 / Q4_K / Q6_K using gguf.quants.dequantize
            arr = gguf.quants.dequantize(emb_tensor.data, self.qtype)
            arr = arr.reshape(self.n_vocab, self.n_embd).astype(np.float16)
            self._mode = "f16"
            self.weight_f16 = torch.from_numpy(arr).to(self.device)
            self.scales = None
            self.quants = None

        self.embd_norm: Optional[torch.Tensor] = None
        if apply_embd_norm and norm_tensor is not None:
            w = gguf.quants.dequantize(norm_tensor.data, norm_tensor.tensor_type).astype(np.float32)
            self.embd_norm = torch.from_numpy(w).to(self.device)

    @property
    def vram_bytes(self) -> int:
        total = 0
        if self.scales is not None:
            total += self.scales.numel() * self.scales.element_size()
        if self.quants is not None:
            total += self.quants.numel() * self.quants.element_size()
        if self.weight_f16 is not None:
            total += self.weight_f16.numel() * self.weight_f16.element_size()
        if self.embd_norm is not None:
            total += self.embd_norm.numel() * self.embd_norm.element_size()
        return total

    @torch.no_grad()
    def lookup(self, token_ids: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """Fast GPU lookup: token_ids [...] -> [..., n_embd] in requested dtype."""
        orig_shape = token_ids.shape
        flat_ids = token_ids.reshape(-1).clamp(0, self.n_vocab - 1)

        if self._mode == "q8_0":
            # [N, D/32, 1] * [N, D/32, 32] -> [N, D]
            s = self.scales.index_select(0, flat_ids).unsqueeze(-1)  # fp16
            q = self.quants.index_select(0, flat_ids).to(torch.float16)
            out = (q * s).reshape(-1, self.n_embd)
        else:
            out = self.weight_f16.index_select(0, flat_ids)

        if self.embd_norm is not None:
            # RMSNorm with base model's token_embd_norm weight
            out_f32 = out.float()
            inv_rms = out_f32.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
            out = (out_f32 * inv_rms * self.embd_norm).to(dtype)
        else:
            out = out.to(dtype)

        return out.reshape(*orig_shape, self.n_embd)
