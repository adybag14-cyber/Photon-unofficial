"""Apples-to-apples Speed & KV Cache Benchmark: Full-Context Transformer (llama.cpp) vs Unofficial PHOTON.

Follows kiyo_shin's Note Part 1 & Part 2 measurement protocol:
  - Same base GGUF model (Inkling-2-Mini-UD-Q4_K_XL.gguf)
  - Zero KV/prompt cache reuse between runs (ctx.clear_kv() every trial)
  - Fixed identical 128-token output sequence for pure prefill/decode timing fairness
  - Warmup + N trials reporting mean & p95 effective prefill tok/s, decode tok/s, TTFT, total latency,
    and exact CUDA KV cache allocation (MiB) parsed from llama.cpp's allocation log.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from photon.bridge import LlamaModel
from photon.engine import PhotonHierGenEngine

DEFAULT_MODEL = r"C:\Users\adyba\Downloads\Inkling-2-Mini-UD-Q4_K_XL.gguf"
DEFAULT_SIDECAR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "weights",
    "inkling2_mini.photon.gguf",
)


def make_prompt_tokens(model: LlamaModel, target_len: int) -> List[int]:
    """Build a realistic Inkling-2 chat prompt of exact token length `target_len`."""
    head = (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>Archive briefing log. Remember the archive access label: MAPLE-SEVEN.\n\n"
    )
    tail = (
        "\n\nQuestion: What is the archive access label mentioned at the start? Reply with just the label."
        "<|end_message|><|message_model|><|content_text|>"
    )
    filler_para = (
        "Operational telemetry entry: ambient pressure nominal across relay corridors, "
        "routine diagnostic heartbeat completed without thermal anomalies, routing tables "
        "synchronized across regional optical switches, and standby storage verification passed.\n"
    )
    t_head = model.tokenize(head, add_special=True, parse_special=True)
    t_tail = model.tokenize(tail, add_special=False, parse_special=True)
    t_fill = model.tokenize(filler_para, add_special=False, parse_special=False)

    need = max(0, target_len - len(t_head) - len(t_tail))
    body: List[int] = []
    while len(body) < need:
        body.extend(t_fill)
    body = body[:need]
    toks = t_head + body + t_tail
    assert len(toks) == target_len or target_len < len(t_head) + len(t_tail)
    return toks


def bench_transformer_baseline(
    model_path: str,
    lengths: List[int],
    n_gen: int = 128,
    trials: int = 3,
    swa_full: bool = True,
) -> Dict[int, Dict]:
    print(f"\n=== Baseline Transformer (llama.cpp full-context, swa_full={swa_full}) ===")
    model = LlamaModel(model_path, n_gpu_layers=-1)
    forced_text = (
        "The archive access label recorded in the opening briefing log is MAPLE-SEVEN. "
        "All operational telemetry entries confirmed nominal relay corridor diagnostics, "
        "balanced thermal profiles, synchronized optical routing tables, and verified storage integrity "
        "across every sector during the full inspection interval without exceptions or warnings."
    )
    forced_toks = model.tokenize(forced_text, add_special=False, parse_special=False)
    while len(forced_toks) < n_gen:
        forced_toks.extend(forced_toks)
    forced_toks = forced_toks[:n_gen]

    results: Dict[int, Dict] = {}
    for L in lengths:
        prompt = make_prompt_tokens(model, L)
        req_ctx = ((L + n_gen + 255) // 256) * 256
        try:
            ctx = model.create_context(
                n_ctx=req_ctx,
                n_batch=512,
                n_ubatch=256,
                flash_attn=0,
                swa_full=swa_full,
            )
        except Exception as e:
            print(f"  L={L:6d} | OOM / failed to allocate n_ctx={req_ctx}: {e}")
            results[L] = {"status": "oom", "n_ctx_requested": req_ctx}
            continue

        # 1 warmup run (not counted)
        try:
            ctx.clear_kv()
            ctx.prefill_tokens(prompt, pos_start=0, need_last_logits=True)
            ctx.decode_loop(pos_start=len(prompt), max_new_tokens=n_gen, forced_tokens=forced_toks, stop_on_eog=False)
        except Exception as e:
            print(f"  L={L:6d} | Warmup failed: {e}")
            ctx.close()
            results[L] = {"status": "failed", "error": str(e)}
            continue

        pf_ms_list, dec_ms_list, tot_ms_list = [], [], []
        for _ in range(trials):
            ctx.clear_kv()
            pf_ms = ctx.prefill_tokens(prompt, pos_start=0, need_last_logits=True)
            gen, dec_ms = ctx.decode_loop(
                pos_start=len(prompt), max_new_tokens=n_gen, forced_tokens=forced_toks, stop_on_eog=False
            )
            pf_ms_list.append(pf_ms)
            dec_ms_list.append(dec_ms)
            tot_ms_list.append(pf_ms + dec_ms)

        pf_tps = [L / (m / 1000.0) for m in pf_ms_list]
        dec_tps = [(n_gen - 1) / (m / 1000.0) for m in dec_ms_list]
        res = {
            "status": "ok",
            "n_ctx": ctx.n_ctx,
            "cuda_kv_mib": ctx.cuda_kv_mib,
            "prefill_ms_mean": float(np.mean(pf_ms_list)),
            "prefill_tps_mean": float(np.mean(pf_tps)),
            "prefill_tps_p95": float(np.percentile(pf_tps, 95)),
            "decode_ms_mean": float(np.mean(dec_ms_list)),
            "decode_tps_mean": float(np.mean(dec_tps)),
            "decode_tps_p95": float(np.percentile(dec_tps, 95)),
            "total_ms_mean": float(np.mean(tot_ms_list)),
        }
        results[L] = res
        print(
            f"  L={L:6d} | KV={res['cuda_kv_mib']:7.1f} MiB | Prefill={res['prefill_ms_mean']:8.1f} ms "
            f"({res['prefill_tps_mean']:8.0f} tok/s) | Decode={res['decode_tps_mean']:6.1f} tok/s | "
            f"Total={res['total_ms_mean']/1000:6.3f} s"
        )
        ctx.close()

    model.close()
    gc.collect()
    torch.cuda.empty_cache()
    return results


def bench_photon(
    model_path: str,
    sidecar_path: str,
    lengths: List[int],
    n_gen: int = 128,
    trials: int = 4,
    swa_full: bool = True,
    use_latent_prefix: bool = False,
) -> Dict[int, Dict]:
    print(f"\n=== Unofficial PHOTON HierGen Engine (fixed n_ctx=2048, swa_full={swa_full}, latent_prefix={use_latent_prefix}) ===")
    eng = PhotonHierGenEngine(
        base_model_path=model_path,
        sidecar_gguf_path=sidecar_path,
        n_ctx=2048,
        n_batch=512,
        n_ubatch=256,
        flash_attn=0,
        swa_full=swa_full,
        target_reconstructed_budget=1380,
        use_latent_prefix=use_latent_prefix,
    )
    forced_text = (
        "The archive access label recorded in the opening briefing log is MAPLE-SEVEN. "
        "All operational telemetry entries confirmed nominal relay corridor diagnostics, "
        "balanced thermal profiles, synchronized optical routing tables, and verified storage integrity "
        "across every sector during the full inspection interval without exceptions or warnings."
    )
    forced_toks = eng.model.tokenize(forced_text, add_special=False, parse_special=False)
    while len(forced_toks) < n_gen:
        forced_toks.extend(forced_toks)
    forced_toks = forced_toks[:n_gen]

    results: Dict[int, Dict] = {}
    for L in lengths:
        prompt = make_prompt_tokens(eng.model, L)
        # Warmup
        eng.run_tokens(prompt, max_new_tokens=n_gen, forced_tokens=forced_toks, stop_on_eog=False)

        ms_list = []
        for _ in range(trials):
            _, m = eng.run_tokens(prompt, max_new_tokens=n_gen, forced_tokens=forced_toks, stop_on_eog=False)
            ms_list.append(m)

        pf_ms = [m.total_prefill_ms for m in ms_list]
        pf_tps = [m.effective_prefill_tok_s for m in ms_list]
        dec_tps = [m.decode_tok_s for m in ms_list]
        tot_ms = [m.total_ms for m in ms_list]
        res = {
            "status": "ok",
            "n_ctx": eng.n_ctx,
            "cuda_kv_mib": eng.cuda_kv_mib,
            "sidecar_vram_mib": eng.sidecar_vram_mib,
            "reconstructed_tokens": ms_list[0].reconstructed_tokens,
            "compress_ms_mean": float(np.mean([m.compress_ms for m in ms_list])),
            "select_ms_mean": float(np.mean([m.select_ms for m in ms_list])),
            "base_prefill_ms_mean": float(np.mean([m.base_prefill_ms for m in ms_list])),
            "prefill_ms_mean": float(np.mean(pf_ms)),
            "prefill_tps_mean": float(np.mean(pf_tps)),
            "prefill_tps_p95": float(np.percentile(pf_tps, 95)),
            "decode_ms_mean": float(np.mean([m.decode_ms for m in ms_list])),
            "decode_tps_mean": float(np.mean(dec_tps)),
            "decode_tps_p95": float(np.percentile(dec_tps, 95)),
            "total_ms_mean": float(np.mean(tot_ms)),
        }
        results[L] = res
        print(
            f"  L={L:6d} (rec={res['reconstructed_tokens']:4d}) | KV={res['cuda_kv_mib']:6.1f} MiB | "
            f"Prefill={res['prefill_ms_mean']:6.1f} ms [enc={res['compress_ms_mean']:.1f}+sel={res['select_ms_mean']:.1f}+base={res['base_prefill_ms_mean']:.1f}] "
            f"({res['prefill_tps_mean']:9.0f} tok/s) | Decode={res['decode_tps_mean']:6.1f} tok/s | "
            f"Total={res['total_ms_mean']/1000:5.3f} s"
        )

    eng.close()
    gc.collect()
    torch.cuda.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--sidecar", default=DEFAULT_SIDECAR)
    parser.add_argument("--lengths", default="998,3998,15998,20352,31998,63998")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--swa-full", action="store_true", default=True)
    parser.add_argument("--no-swa-full", dest="swa_full", action="store_false")
    parser.add_argument("--out", default=r"C:\Users\adyba\.gemini\antigravity\scratch\unofficial-photon\benchmarks\speed_results.json")
    args = parser.parse_args()

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    base_res = bench_transformer_baseline(args.model, lengths, n_gen=128, trials=args.trials, swa_full=args.swa_full)
    phot_res = bench_photon(args.model, args.sidecar, lengths, n_gen=128, trials=args.trials, swa_full=args.swa_full)

    print("\n================ SPEED & KV COMPARISON SUMMARY ================")
    print(f"{'Input':>7} | {'Base PF':>10} | {'PHOTON PF':>11} | {'PF Gain':>8} | {'Base Dec':>8} | {'PHOT Dec':>8} | {'Dec Gain':>8} | {'Base KV':>9} | {'PHOT KV':>8} | {'KV Red':>7}")
    print("-" * 112)
    for L in lengths:
        b = base_res.get(L, {})
        p = phot_res.get(L, {})
        if b.get("status") == "ok" and p.get("status") == "ok":
            pf_gain = p["prefill_tps_mean"] / max(1e-6, b["prefill_tps_mean"])
            dec_gain = p["decode_tps_mean"] / max(1e-6, b["decode_tps_mean"])
            kv_red = (1.0 - p["cuda_kv_mib"] / max(1e-6, b["cuda_kv_mib"])) * 100.0
            print(
                f"{L:7d} | {b['prefill_tps_mean']:8.0f}/s | {p['prefill_tps_mean']:9.0f}/s | {pf_gain:7.2f}x | "
                f"{b['decode_tps_mean']:6.1f}/s | {p['decode_tps_mean']:6.1f}/s | {dec_gain:7.2f}x | "
                f"{b['cuda_kv_mib']:7.1f}M | {p['cuda_kv_mib']:6.1f}M | {kv_red:+6.1f}%"
            )
        elif p.get("status") == "ok":
            b_lbl = "OOM" if b.get("status") == "oom" else "ERR"
            print(
                f"{L:7d} | {b_lbl:>10} | {p['prefill_tps_mean']:9.0f}/s | {'N/A':>8} | "
                f"{b_lbl:>8} | {p['decode_tps_mean']:6.1f}/s | {'N/A':>8} | "
                f"{b_lbl:>9} | {p['cuda_kv_mib']:6.1f}M | {'N/A':>7}"
            )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"swa_full": args.swa_full, "baseline": base_res, "photon": phot_res}, f, indent=2)
    print(f"\nSaved speed results -> {args.out}")


if __name__ == "__main__":
    main()
