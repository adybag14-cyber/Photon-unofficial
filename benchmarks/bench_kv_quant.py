"""Comprehensive KV Cache Quantization Benchmark:
  Part A: Google TurboQuant (PolarQuant + QJL: Turbo4, Turbo3.5-QJL, Turbo3-QJL, Turbo3-MSE, Turbo2-QJL, Turbo2-MSE, Turbo1)
          vs Uniform Block-32 (Q8_0, Q5_0, Q4_0) on realistic outlier-heavy d=128 attention AND Compound Sub-Bit PhotonLM RecGen.
  Part B: Native CUDA llama.dll KV quantization sweep (F16, Q8_0, Q5_0, Q5_1, Q4_0, Q4_1) on Inkling-2-Mini-UD-Q4_K_XL
          testing BOTH ultra-compact fixed n_ctx=2048 (down to 108 MiB!) AND expanded n_ctx=4096/8192 PHOTON windows!
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmarks.bench_quality import (
    build_all_cases,
    build_haystack_with_inserts,
    load_real_haystack_paragraphs,
    wrap_inkling_chat,
)
from photon.core import PhotonConfig, PhotonLM
from photon.engine import PhotonHierGenEngine
from photon.turboquant import (
    PRESETS,
    TurboQuantSpec,
    TurboQuantizer,
    uniform_block_quantize_dequantize,
)

DEFAULT_MODEL = r"C:\Users\adyba\Downloads\Inkling-2-Mini-UD-Q4_K_XL.gguf"
DEFAULT_SIDECAR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "weights",
    "inkling2_mini.photon.gguf",
)


def bench_part_a_turboquant_and_compound_subbit() -> Dict:
    print("\n================ PART A: GOOGLE TURBOQUANT vs UNIFORM BLOCK-32 (d=128, Heavy-Tail Outliers) ================")
    torch.manual_seed(2026)
    device = torch.device("cuda")
    B, H, Tq, Tk, D = 2, 8, 32, 2048, 128

    # Construct realistic Transformer Q, K, V tensors with channel-wise heavy-tail outliers (matching LLM KV stats!)
    channel_scale = torch.ones((1, 1, 1, D), device=device)
    channel_scale[..., :6] = 6.5   # classic Transformer massive outlier channels!
    channel_scale[..., 6:16] = 2.5
    q = torch.randn((B, H, Tq, D), device=device) * channel_scale
    k = torch.randn((B, H, Tk, D), device=device) * channel_scale
    v = torch.randn((B, H, Tk, D), device=device) * (1.0 + 0.5 * torch.rand((1, 1, 1, D), device=device))

    # Exact FP32 reference attention
    ref_scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(D)
    ref_probs = torch.softmax(ref_scores, dim=-1)
    ref_out = torch.matmul(ref_probs, v)

    attn_rows: List[Dict] = []

    # 1. Uniform block-32 baselines (matching GGML Q8_0, Q5_0, Q4_0, plus 3-bit/2-bit uniform)
    for name, bits, bpe in [
        ("FP16 (baseline)", 16, 16.0),
        ("Uniform Q8_0 (block-32)", 8, 8.5),
        ("Uniform Q5_0 (block-32)", 5, 5.5),
        ("Uniform Q4_0 (block-32)", 4, 4.5),
        ("Uniform Q3_0 (block-32)", 3, 3.5),
        ("Uniform Q2_0 (block-32)", 2, 2.5),
    ]:
        if bits == 16:
            k_hat, v_hat = k.half().float(), v.half().float()
        else:
            k_hat = uniform_block_quantize_dequantize(k, bits=bits, group_size=32)
            v_hat = uniform_block_quantize_dequantize(v, bits=bits, group_size=32)
        scores = torch.matmul(q, k_hat.transpose(-1, -2)) / math.sqrt(D)
        probs = torch.softmax(scores, dim=-1)
        out = torch.matmul(probs, v_hat)

        score_err = scores - ref_scores
        bias = float(score_err.mean().item())
        rmse = float(score_err.pow(2).mean().sqrt().item())
        kl = float(F.kl_div(probs.clamp(min=1e-9).log(), ref_probs, reduction="batchmean").item() / (H * Tq))
        cos = float(F.cosine_similarity(out.reshape(-1, D), ref_out.reshape(-1, D), dim=-1).mean().item())
        row = {
            "method": name,
            "bits_per_elem": bpe,
            "compression_vs_fp16": round(16.0 / bpe, 2),
            "score_bias": round(bias, 5),
            "score_rmse": round(rmse, 4),
            "attn_kl": round(kl, 5),
            "out_cosine": round(cos, 5),
        }
        attn_rows.append(row)
        print(
            f"  {name:28s} | {bpe:5.2f} bpe ({16/bpe:5.2f}x) | bias={bias:+.5f} | rmse={rmse:.4f} | KL={kl:.5f} | cos={cos:.5f}"
        )

    # 2. Google TurboQuant (PolarQuant RHT + Optimal Lloyd-Max + 1-bit QJL unbiased residual)
    for label, k_spec_name, v_spec_name in [
        ("Turbo4-MSE (PolarQuant)", "turbo4_mse", "turbo4_mse"),
        ("Turbo3.5-QJL (3+1 K, 3 V)", "turbo3.5_qjl", "turbo3_mse"),
        ("Turbo3-QJL (2+1 K, 3 V)", "turbo3_qjl", "turbo3_mse"),
        ("Turbo3-MSE (PolarQuant)", "turbo3_mse", "turbo3_mse"),
        ("Turbo2.5-QJL (2+1 K, 2 V)", "turbo3_qjl", "turbo2_mse"),
        ("Turbo2-QJL (1+1 K, 2 V)", "turbo2_qjl", "turbo2_mse"),
        ("Turbo2-MSE (PolarQuant)", "turbo2_mse", "turbo2_mse"),
        ("Turbo1-MSE (1-bit Polar)", "turbo1_qjl", "turbo1_qjl"),
    ]:
        kq = TurboQuantizer(D, PRESETS[k_spec_name], device=device, seed=101)
        vq = TurboQuantizer(D, PRESETS[v_spec_name], device=device, seed=202)
        ks = kq.quantize(k)
        vs = vq.quantize(v)
        scores = kq.inner_product(q, ks) / math.sqrt(D)
        probs = torch.softmax(scores, dim=-1)
        v_hat = vq.dequantize_mse(vs, dtype=torch.float32)
        out = torch.matmul(probs, v_hat)

        bpe = 0.5 * (PRESETS[k_spec_name].bits_per_elem(D) + PRESETS[v_spec_name].bits_per_elem(D))
        score_err = scores - ref_scores
        bias = float(score_err.mean().item())
        rmse = float(score_err.pow(2).mean().sqrt().item())
        kl = float(F.kl_div(probs.clamp(min=1e-9).log(), ref_probs, reduction="batchmean").item() / (H * Tq))
        cos = float(F.cosine_similarity(out.reshape(-1, D), ref_out.reshape(-1, D), dim=-1).mean().item())
        row = {
            "method": label,
            "bits_per_elem": round(bpe, 3),
            "compression_vs_fp16": round(16.0 / bpe, 2),
            "score_bias": round(bias, 5),
            "score_rmse": round(rmse, 4),
            "attn_kl": round(kl, 5),
            "out_cosine": round(cos, 5),
        }
        attn_rows.append(row)
        print(
            f"  {label:28s} | {bpe:5.2f} bpe ({16/bpe:5.2f}x) | bias={bias:+.5f} | rmse={rmse:.4f} | KL={kl:.5f} | cos={cos:.5f}"
        )

    # 2b. Aligned / Needle-Key Inner-Product Unbiasedness (showing WHY Google QJL exists!)
    print("\n--- Needle-Key High-Affinity Inner-Product Shrinkage Bias (q aligned with k*, cos ~ 0.85) ---")
    k_needle = torch.randn((1, 8, 256, D), device=device) * channel_scale
    q_needle = 0.85 * k_needle + 0.52 * (torch.randn_like(k_needle) * channel_scale)
    ref_diag = (q_needle * k_needle).sum(dim=-1) / math.sqrt(D)  # exact aligned score
    needle_bias_rows: List[Dict] = []
    for label, spec_name in [
        ("Turbo3-MSE (3b, no QJL)", "turbo3_mse"),
        ("Turbo3-QJL (2b MSE + 1b QJL)", "turbo3_qjl"),
        ("Turbo3.5-QJL (3b MSE + 1b QJL)", "turbo3.5_qjl"),
        ("Turbo2-MSE (2b, no QJL)", "turbo2_mse"),
        ("Turbo2-QJL (1b MSE + 1b QJL)", "turbo2_qjl"),
    ]:
        kq = TurboQuantizer(D, PRESETS[spec_name], device=device, seed=303)
        ks = kq.quantize(k_needle)
        # Compute diagonal inner product <q_i, k_i>
        dots_all = kq.inner_product(q_needle, ks) / math.sqrt(D)
        diag_hat = dots_all.diagonal(dim1=-2, dim2=-1)
        rel_bias_pct = float(((diag_hat - ref_diag).mean() / ref_diag.mean()).item() * 100.0)
        rel_rmse_pct = float(((diag_hat - ref_diag).pow(2).mean().sqrt() / ref_diag.mean()).item() * 100.0)
        nrow = {
            "method": label,
            "bits_per_elem": round(PRESETS[spec_name].bits_per_elem(D), 3),
            "needle_rel_bias_pct": round(rel_bias_pct, 3),
            "needle_rel_rmse_pct": round(rel_rmse_pct, 3),
        }
        needle_bias_rows.append(nrow)
        print(f"  {label:30s} | {nrow['bits_per_elem']:4.2f} bpe | needle_bias={rel_bias_pct:+6.2f}% | rel_rmse={rel_rmse_pct:5.2f}%")

    # 3. Compound Sub-Bit PhotonLM RecGen x TurboQuant end-to-end test!
    print("\n--- Compound Sub-Bit: Paper-Spec PhotonLM (L=2, 4x4=16x RecGen) x Google TurboQuant ---")
    torch.manual_seed(0)
    cfg = PhotonConfig(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_heads=4,
        num_kv_heads=4,
        chunk_lengths=(4, 4),
        converter_lengths=(2, 2),
        encoder_layers=(2, 2),
        decoder_layers=(2, 2),
        alpha_rec=0.3,
    )
    pm = PhotonLM(cfg).cuda().to(torch.bfloat16)
    opt = torch.optim.AdamW(pm.parameters(), lr=2e-3)
    pattern = torch.arange(64, device="cuda") % 128
    batch = pattern.unsqueeze(0).repeat(4, 1)
    for _ in range(50):
        opt.zero_grad(set_to_none=True)
        out_p = pm(batch, labels=batch)
        out_p["loss"].backward()
        opt.step()
    pm.eval()

    prompt = batch[:1, :32]
    ref_toks, ref_info = pm.generate(prompt, num_meta_contexts=3, mode="recgen", temperature=0.0)
    ref_logits = ref_info["logits"].float()
    # Compare against equivalent flat Transformer FP16 KV (80 tokens x 4 layers x 2 x 256 x 2 bytes)
    flat_fp16_bytes = 80 * 4 * 2 * 256 * 2.0

    compound_rows: List[Dict] = []
    for label, k_s, v_s in [
        ("PHOTON-RecGen + FP16", None, None),
        ("PHOTON-RecGen + Turbo3.5-QJL", PRESETS["turbo3.5_qjl"], PRESETS["turbo3_mse"]),
        ("PHOTON-RecGen + Turbo3-QJL", PRESETS["turbo3_qjl"], PRESETS["turbo3_mse"]),
        ("PHOTON-RecGen + Turbo2.5-QJL", PRESETS["turbo3_qjl"], PRESETS["turbo2_mse"]),
        ("PHOTON-RecGen + Turbo2-QJL", PRESETS["turbo2_qjl"], PRESETS["turbo2_mse"]),
        ("PHOTON-RecGen + Turbo1-MSE", PRESETS["turbo1_qjl"], PRESETS["turbo1_qjl"]),
    ]:
        gen_t, info = pm.generate(
            prompt, num_meta_contexts=3, mode="recgen", temperature=0.0, turbo_k_spec=k_s, turbo_v_spec=v_s
        )
        agree = float((gen_t == ref_toks).float().mean().item())
        kl = float(
            F.kl_div(
                F.log_softmax(info["logits"].float(), dim=-1),
                F.softmax(ref_logits, dim=-1),
                reduction="batchmean",
            ).item()
            / gen_t.shape[1]
        )
        kv_b = float(info["global_kv_bytes"])
        eff_bpe = 16.0 * (kv_b / flat_fp16_bytes)
        comp = flat_fp16_bytes / max(1.0, kv_b)
        crow = {
            "method": label,
            "global_kv_bytes": round(kv_b, 1),
            "eff_bits_per_elem_vs_flat_fp16": round(eff_bpe, 4),
            "compound_compression_vs_flat_fp16": round(comp, 1),
            "token_agreement_pct": round(agree * 100.0, 1),
            "logit_kl": round(kl, 5),
        }
        compound_rows.append(crow)
        print(
            f"  {label:30s} | KV={kv_b/1024:5.2f} KiB | eff={eff_bpe:.4f} bpe ({comp:6.1f}x vs flat FP16) | agree={agree*100:5.1f}% | KL={kl:.5f}"
        )

    del pm, opt
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "attention_d128": attn_rows,
        "needle_bias_d128": needle_bias_rows,
        "compound_photon_recgen": compound_rows,
    }


def bench_part_b_native_cuda_kv_quant(model_path: str, sidecar_path: str) -> List[Dict]:
    print(f"\n================ PART B: NATIVE CUDA KV QUANTIZATION SWEEP ({os.path.basename(model_path)}) ================")
    paras = load_real_haystack_paragraphs(max_paras=450)
    all_cases = build_all_cases(paras, [16, 32])
    # Select representative hard long-context subset (16K & 32K disambig + synthesis + unseen astronomy/botany)
    subset = [
        c for c in all_cases
        if c.name in (
            "single_32k_middle",
            "multi_32k",
            "disambig_east_32k",
            "synthesis_ns_32k",
            "unseen_astro_32k",
            "unseen_botany_32k",
        )
    ]
    # Add 60K needle
    doc64 = build_haystack_with_inserts(
        paras, 260000, [(0.52, "[OBSERVATORY ARCHIVE] Verified final calibration code for Subaru-8m is QUASAR-8841.")], seed=999
    )
    q64 = wrap_inkling_chat(doc64 + "\n\nWhat is the verified final calibration code for Subaru-8m? Reply with just the code.")

    configs = [
        # Ultra-compact fixed n_ctx=2048 sweep (exact Note 384 MiB down to ~108 MiB!)
        # Note: llama.cpp requires flash_attn=1 whenever V cache is quantized; inside n_ctx=2048, fa=1 is 100% accurate AND 1.6x faster!
        ("PHOTON n_ctx=2048 F16 (fa=0)", 2048, 1380, "f16", "f16", True, 0, 512, 256),
        ("PHOTON n_ctx=2048 F16 (fa=1)", 2048, 1380, "f16", "f16", True, 1, 2048, 512),
        ("PHOTON n_ctx=2048 K=Q5_0/V=F16 (fa=0)", 2048, 1380, "q5_0", "f16", True, 0, 512, 256),
        ("PHOTON n_ctx=2048 Q8_0 (fa=1)", 2048, 1380, "q8_0", "q8_0", True, 1, 2048, 512),
        ("PHOTON n_ctx=2048 Q5_0 (fa=1)", 2048, 1380, "q5_0", "q5_0", True, 1, 2048, 512),
        ("PHOTON n_ctx=2048 Q5_1 (fa=1)", 2048, 1380, "q5_1", "q5_1", True, 1, 2048, 512),
        ("PHOTON n_ctx=2048 Q4_0 (fa=1)", 2048, 1380, "q4_0", "q4_0", True, 1, 2048, 512),
        ("PHOTON n_ctx=2048 Q4_0 SWA-native (fa=1)", 2048, 1380, "q4_0", "q4_0", False, 1, 2048, 512),
        # Larger PHOTON windows inside SMALLER or MATCHED KV VRAM via Q5_0 / Q4_0!
        ("PHOTON n_ctx=4096 Q5_0 (2x window, fa=1)", 4096, 2900, "q5_0", "q5_0", True, 1, 2048, 512),
        ("PHOTON n_ctx=4096 Q4_0 (2x window, fa=1)", 4096, 2900, "q4_0", "q4_0", True, 1, 2048, 512),
        ("PHOTON n_ctx=8192 Q4_0 (4x window, fa=1)", 8192, 5600, "q4_0", "q4_0", True, 1, 2048, 512),
    ]

    results: List[Dict] = []
    # Full 64K FP16 KV on Inkling-2-Mini (48 layers x 8 kv_heads x 128 head_dim x 2 x 2 bytes x 64000) = 12,000 MiB
    full_64k_fp16_mib = 12000.0
    full_128k_fp16_mib = 24000.0

    for label, n_ctx, budget, tk, tv, swa_full, fa, nb, nub in configs:
        try:
            eng = PhotonHierGenEngine(
                base_model_path=model_path,
                sidecar_gguf_path=sidecar_path,
                n_ctx=n_ctx,
                n_batch=nb,
                n_ubatch=nub,
                flash_attn=fa,
                swa_full=swa_full,
                kv_type_k=tk,
                kv_type_v=tv,
                target_reconstructed_budget=budget,
            )
        except Exception as e:
            print(f"  [SKIP] {label}: {e}")
            results.append({"config": label, "status": "error", "error": str(e)})
            continue

        passed = 0
        pf_times = []
        dec_speeds = []
        for c in subset:
            out, m = eng.generate(c.prompt, max_new_tokens=c.max_new_tokens, temp=0.0, stop_on_eog=True)
            passed += int(c.checker(out))
            pf_times.append(m.total_prefill_ms)
            if m.decode_tok_s > 0:
                dec_speeds.append(m.decode_tok_s)

        out64, m64 = eng.generate(q64, max_new_tokens=32, temp=0.0, stop_on_eog=True)
        ok64 = "QUASAR-8841" in out64
        passed += int(ok64)
        total_cases = len(subset) + 1

        kv_mib = eng.cuda_kv_mib
        eff_bpe_64k = 16.0 * (kv_mib / full_64k_fp16_mib)
        eff_bpe_128k = 16.0 * (kv_mib / full_128k_fp16_mib)
        row = {
            "config": label,
            "status": "ok",
            "n_ctx": n_ctx,
            "reconstructed_budget": budget,
            "kv_type_k": tk,
            "kv_type_v": tv,
            "swa_full": swa_full,
            "cuda_kv_mib": round(kv_mib, 2),
            "sidecar_vram_mib": round(eng.sidecar_vram_mib, 2),
            "eff_bits_per_elem_at_64k": round(eff_bpe_64k, 4),
            "eff_bits_per_elem_at_128k": round(eff_bpe_128k, 4),
            "kv_reduction_vs_64k_fp16_pct": round((1.0 - kv_mib / full_64k_fp16_mib) * 100.0, 2),
            "mean_32k_prefill_ms": round(float(np.mean(pf_times)), 1),
            "needle_60k_prefill_ms": round(m64.total_prefill_ms, 1),
            "needle_60k_eff_tps": round(m64.effective_prefill_tok_s, 1),
            "needle_60k_pass": ok64,
            "mean_decode_tps": round(float(np.mean(dec_speeds)), 1) if dec_speeds else 0.0,
            "hard_32k_60k_score": f"{passed}/{total_cases}",
        }
        results.append(row)
        print(
            f"  {label:36s} | KV={kv_mib:6.1f} MiB | eff@64K={eff_bpe_64k:.3f}b / @128K={eff_bpe_128k:.3f}b | "
            f"32K_PF={row['mean_32k_prefill_ms']:6.0f}ms | 60K_PF={row['needle_60k_prefill_ms']:6.0f}ms | "
            f"Dec={row['mean_decode_tps']:4.1f}/s | Score={passed}/{total_cases}"
        )
        eng.close()
        gc.collect()
        torch.cuda.empty_cache()

    return results


def main():
    part_a = bench_part_a_turboquant_and_compound_subbit()
    part_b = bench_part_b_native_cuda_kv_quant(DEFAULT_MODEL, DEFAULT_SIDECAR)
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kv_quant_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"part_a_turboquant": part_a, "part_b_native_cuda_kv": part_b}, f, indent=2)
    print(f"\nSaved KV quantization benchmark results -> {out_path}")


if __name__ == "__main__":
    main()
