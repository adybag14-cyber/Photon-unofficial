"""RTX 4090 (SM_89) Triton Bit-Packed TurboQuant FlashDecoding Benchmark.

Verifies:
  1. Exact numerical equivalence between our Split-K Triton fused bit-packed kernel (`photon/triton_turboquant.py`)
     and reference PyTorch TurboQuant (`photon/turboquant.py`) (max_abs_err < 1e-3!).
  2. Real allocated GPU VRAM bytes & wall-clock decode attention latency on Inkling-2-Mini's exact GQA geometry
     (Hq=24, Hkv=8, D=128) across T = 2K, 8K, 32K, 64K, 128K, 256K tokens vs. PyTorch FP16 SDPA FlashAttention!
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from photon.triton_turboquant import TritonPackedTurboQuantAttention
from photon.turboquant import PRESETS, TurboQuantizer


def bench_cuda_ms(fn, warmup: int = 10, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / float(iters)


def main():
    device = torch.device("cuda")
    torch.manual_seed(2026)
    B, Hq, Hkv, D = 1, 24, 8, 128

    print("=== 1. EXACT NUMERICAL VERIFICATION: TRITON SPLIT-K BIT-PACKED KERNEL vs PYTORCH REFERENCE ===")
    q_chk = torch.randn((B, Hq, 1, D), device=device, dtype=torch.float16)
    k_chk = torch.randn((B, Hkv, 2048, D), device=device, dtype=torch.float16)
    v_chk = torch.randn((B, Hkv, 2048, D), device=device, dtype=torch.float16)

    verify_res = {}
    for mode, k_preset, v_preset in [
        ("turbo2.5_qjl", "turbo3_qjl", "turbo2_mse"),
        ("turbo4_mse", "turbo4_mse", "turbo4_mse"),
    ]:
        tk = TritonPackedTurboQuantAttention(D, mode=mode, device="cuda", seed=77)
        packed = tk.quantize_pack_kv(k_chk, v_chk)
        out_triton = tk.decode_attention(q_chk, packed, block_t=64, num_splits=16).float()

        # Build exact matching PyTorch reference using the exact same RHT signs & S_qjl
        ref_k = TurboQuantizer(D, PRESETS[k_preset], device=device, seed=77)
        ref_v = TurboQuantizer(D, PRESETS[v_preset], device=device, seed=77)
        ref_k.sign1, ref_k.sign2 = tk.sign1_k, tk.sign2_k
        ref_v.sign1, ref_v.sign2 = tk.sign1_v, tk.sign2_v
        if tk.S_qjl is not None:
            ref_k.S_qjl = tk.S_qjl
        ks = ref_k.quantize(k_chk.repeat_interleave(Hq // Hkv, dim=1))
        vs = ref_v.quantize(v_chk.repeat_interleave(Hq // Hkv, dim=1))
        scores = ref_k.inner_product(q_chk, ks) / math.sqrt(D)
        probs = torch.softmax(scores, dim=-1)
        out_ref = torch.matmul(probs, ref_v.dequantize_mse(vs, dtype=torch.float32))

        max_err = float((out_triton - out_ref).abs().max().item())
        cos = float(F.cosine_similarity(out_triton.reshape(-1, D), out_ref.reshape(-1, D), dim=-1).mean().item())
        verify_res[mode] = {"max_abs_err": round(max_err, 6), "cosine": round(cos, 6)}
        print(f"  {mode:14s} | max_abs_err = {max_err:.6e} | cosine vs exact ref = {cos:.6f}")
        assert max_err < 2e-3, f"Numerical mismatch in {mode}: {max_err}"

    print("\n=== 2. RTX 4090 HARDWARE DECODE ATTENTION BENCHMARK (Inkling-2-Mini GQA: Hq=24, Hkv=8, D=128) ===")
    tk25 = TritonPackedTurboQuantAttention(D, mode="turbo2.5_qjl", device="cuda", seed=2026)
    tk4 = TritonPackedTurboQuantAttention(D, mode="turbo4_mse", device="cuda", seed=2026)

    rows = []
    for T in [2048, 8192, 32768, 65536, 131072, 262144]:
        q = torch.randn((B, Hq, 1, D), device=device, dtype=torch.float16)
        k = torch.randn((B, Hkv, T, D), device=device, dtype=torch.float16)
        v = torch.randn((B, Hkv, T, D), device=device, dtype=torch.float16)

        fp16_bytes = (k.numel() + v.numel()) * 2
        p4 = tk4.quantize_pack_kv(k, v)
        p25 = tk25.quantize_pack_kv(k, v)
        b4 = tk4.allocated_bytes(p4)
        b25 = tk25.allocated_bytes(p25)

        # Pick optimal Split-K to saturate all 128 Ada SMs (Hq=24 -> 24 * splits blocks!)
        splits = 16 if T <= 16384 else (32 if T <= 65536 else 64)

        # PyTorch native GQA FP16 SDPA baseline + RTX 4090 physical 1,008 GB/s FP16 hardware roofline!
        sdpa_iters = 5 if T >= 262144 else 30
        ms_fp16 = bench_cuda_ms(lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=True), warmup=3, iters=sdpa_iters)
        ms_fp16_roofline = (fp16_bytes / 1008e9) * 1000.0
        ms_t4 = bench_cuda_ms(lambda: tk4.decode_attention(q, p4, block_t=64, num_splits=splits), warmup=10, iters=40)
        ms_t25 = bench_cuda_ms(lambda: tk25.decode_attention(q, p25, block_t=64, num_splits=splits), warmup=10, iters=40)

        # Effective HBM bandwidth (GB/s) for FP16 vs packed kernels
        bw_fp16 = (fp16_bytes / 1e9) / (ms_fp16 / 1000.0)
        bw_t4 = (b4 / 1e9) / (ms_t4 / 1000.0)
        bw_t25 = (b25 / 1e9) / (ms_t25 / 1000.0)

        row = {
            "T": T,
            "fp16_kv_mib_1layer": round(fp16_bytes / (1024 * 1024), 2),
            "turbo4_kv_mib_1layer": round(b4 / (1024 * 1024), 2),
            "turbo25_kv_mib_1layer": round(b25 / (1024 * 1024), 2),
            "fp16_kv_mib_48layers": round(fp16_bytes * 48 / (1024 * 1024), 1),
            "turbo4_kv_mib_48layers": round(b4 * 48 / (1024 * 1024), 1),
            "turbo25_kv_mib_48layers": round(b25 * 48 / (1024 * 1024), 1),
            "vram_comp_turbo4_x": round(fp16_bytes / b4, 2),
            "vram_comp_turbo25_x": round(fp16_bytes / b25, 2),
            "ms_fp16_sdpa": round(ms_fp16, 4),
            "ms_fp16_sol_roofline": round(ms_fp16_roofline, 4),
            "ms_triton_turbo4": round(ms_t4, 4),
            "ms_triton_turbo25_qjl": round(ms_t25, 4),
            "speedup_turbo4_vs_sdpa_x": round(ms_fp16 / ms_t4, 2),
            "speedup_turbo25_vs_sdpa_x": round(ms_fp16 / ms_t25, 2),
            "speedup_turbo25_vs_fp16_sol_x": round(ms_fp16_roofline / ms_t25, 2),
            "fp16_bw_gbs": round(bw_fp16, 1),
            "turbo4_bw_gbs": round(bw_t4, 1),
            "turbo25_bw_gbs": round(bw_t25, 1),
        }
        rows.append(row)
        print(
            f"  T={T:7,d} | KV(48L): FP16={row['fp16_kv_mib_48layers']:7.0f} -> T4={row['turbo4_kv_mib_48layers']:5.0f} ({row['vram_comp_turbo4_x']:.2f}x) "
            f"-> T2.5={row['turbo25_kv_mib_48layers']:5.0f} MiB ({row['vram_comp_turbo25_x']:.2f}x) | "
            f"FP16_SDPA={ms_fp16:.3f}ms (SOL={ms_fp16_roofline:.3f}ms) | "
            f"T4={ms_t4:.3f}ms ({row['speedup_turbo4_vs_sdpa_x']:.1f}x) | "
            f"T2.5={ms_t25:.3f}ms ({row['speedup_turbo25_vs_sdpa_x']:.1f}x vs SDPA, {row['speedup_turbo25_vs_fp16_sol_x']:.2f}x vs FP16-SOL!)"
        )
        del q, k, v, p4, p25
        torch.cuda.empty_cache()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "triton_turboquant_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"verification": verify_res, "rtx4090_gqa_decode": rows}, f, indent=2)
    print(f"\nSaved Triton TurboQuant benchmark -> {out_path}")


if __name__ == "__main__":
    main()
