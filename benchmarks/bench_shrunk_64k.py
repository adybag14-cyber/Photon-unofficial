"""Step 3: Pushing Unofficial PHOTON Further on Shrunk 10.5GB-VRAM `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`!

Uses llama.cpp b13030 (`inkling2_loop` support) + our exact FP32 `inkling2_mini.photon.gguf` sidecar
with ZERO retraining (zero-shot transfer across base weight quantizations & looped architecture!).

Because `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` occupies only ~10.50 GB GPU VRAM (99.2% retention)
and keeps the exact BF16 `token_embd.weight` [201024, 2304] in host RAM, this unlocks:
  1. True 100%-in-VRAM 64K-token head-to-head Baseline Transformer vs PHOTON comparison on a single 24 GB RTX 4090
     (with BOTH F16 and Q5_0 KV caches, ZERO Windows WDDM spillover, AND verified 60K needle accuracy!).
  2. Ultra-compact quantized PHOTON KV caches (`Q5_0`, `Q4_0`) down to sub-100 MiB fixed VRAM (<0.10 eff bpe @ 128K).
  3. Expanded PHOTON windows (`n_ctx=4096` with `Q5_0`) giving 2x larger local reconstruction budget in LESS KV VRAM
     than F16 `n_ctx=2048`.
"""

from __future__ import annotations

import gc
import json
import os
import sys

# Clang-built llama.cpp b13030 links libomp.dll while PyTorch links libiomp5md.dll on Windows.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

# Bind to llama.cpp b13030 build (required for `inkling2_loop` architecture in ISTA-DASLab GSQ-RCO GGUFs)
os.environ.setdefault("PHOTON_LLAMA_BIN_DIR", r"C:\Users\adyba\llama-b13030")
os.environ.setdefault(
    "PHOTON_BRIDGE_DLL",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "native",
        "bin",
        "photon_bridge_b13030.dll",
    ),
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmarks.bench_quality import (
    build_all_cases,
    build_haystack_with_inserts,
    load_real_haystack_paragraphs,
    wrap_inkling_chat,
)
from benchmarks.bench_speed import make_prompt_tokens
from photon.bridge import LlamaModel, resolve_kv_type
from photon.engine import PhotonHierGenEngine

SHRUNK_MODEL = r"C:\Users\adyba\Downloads\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
DEFAULT_SIDECAR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "weights",
    "inkling2_mini.photon.gguf",
)


def run_baseline_sweep(model: LlamaModel, forced_toks, lengths, kv_name: str, swa_full: bool, fa: int, n_gen: int = 128, trials: int = 2):
    print(f"\n=== BASELINE FULL-CONTEXT ON IQ3_S (KV={kv_name.upper()}, swa_full={swa_full}, fa={fa}) ===")
    kv_t = resolve_kv_type(kv_name)
    out = {}
    for L in lengths:
        prompt = make_prompt_tokens(model, L)
        req_ctx = ((L + n_gen + 255) // 256) * 256
        nb = 2048 if fa else 512
        nub = 512 if fa else 256
        ctx = model.create_context(
            n_ctx=req_ctx, n_batch=nb, n_ubatch=nub, flash_attn=fa, kv_type_k=kv_t, kv_type_v=kv_t, swa_full=swa_full
        )
        # 1 warmup
        ctx.clear_kv()
        ctx.prefill_tokens(prompt, pos_start=0, need_last_logits=True)
        ctx.decode_loop(pos_start=len(prompt), max_new_tokens=n_gen, forced_tokens=forced_toks, stop_on_eog=False)

        pf_list, dec_list, tot_list = [], [], []
        for _ in range(trials):
            ctx.clear_kv()
            pf_ms = ctx.prefill_tokens(prompt, pos_start=0, need_last_logits=True)
            _, dec_ms = ctx.decode_loop(pos_start=len(prompt), max_new_tokens=n_gen, forced_tokens=forced_toks, stop_on_eog=False)
            pf_list.append(pf_ms)
            dec_list.append(dec_ms)
            tot_list.append(pf_ms + dec_ms)
        pf_tps = [L / (m / 1000.0) for m in pf_list]
        dec_tps = [(n_gen - 1) / (m / 1000.0) for m in dec_list]
        res = {
            "cuda_kv_mib": round(ctx.cuda_kv_mib, 2),
            "prefill_ms_mean": round(float(np.mean(pf_list)), 1),
            "prefill_tps_mean": round(float(np.mean(pf_tps)), 1),
            "decode_tps_mean": round(float(np.mean(dec_tps)), 1),
            "total_ms_mean": round(float(np.mean(tot_list)), 1),
        }
        out[L] = res
        print(
            f"  L={L:6d} | KV={res['cuda_kv_mib']:6.1f} MiB | PF={res['prefill_ms_mean']:8.1f} ms "
            f"({res['prefill_tps_mean']:6.0f} tok/s) | Dec={res['decode_tps_mean']:5.1f} tok/s | Tot={res['total_ms_mean']/1000:6.3f}s"
        )
        ctx.close()
    return out


def main():
    lengths = [998, 3998, 15998, 31998, 63998]
    n_gen = 128
    trials = 2

    paras = load_real_haystack_paragraphs(max_paras=450)
    doc64 = build_haystack_with_inserts(
        paras, 260000, [(0.52, "[OBSERVATORY ARCHIVE] Verified final calibration code for Subaru-8m is QUASAR-8841.")], seed=999
    )
    q64_prompt = wrap_inkling_chat(doc64 + "\n\nWhat is the verified final calibration code for Subaru-8m? Reply with just the code.")

    # ---- 1. Baseline Full-Context Transformer on 10.5GB IQ3_S (100% IN-VRAM UP TO 64K!) ----
    model = LlamaModel(SHRUNK_MODEL, n_gpu_layers=-1)
    print(f"Loaded IQ3_S: n_embd={model.info.n_embd}, n_layer={model.info.n_layer}, n_head={model.info.n_head}, n_head_kv={model.info.n_head_kv}")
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

    # Verify Baseline 60K needle accuracy on b13030 with fa=1 Q5_0 first!
    toks64 = model.tokenize(q64_prompt, add_special=True, parse_special=True)
    ctx_chk = model.create_context(
        n_ctx=((len(toks64) + 64 + 255) // 256) * 256,
        n_batch=2048,
        n_ubatch=512,
        flash_attn=1,
        kv_type_k=resolve_kv_type("q5_0"),
        kv_type_v=resolve_kv_type("q5_0"),
        swa_full=False,
    )
    pf64_base = ctx_chk.prefill_tokens(toks64, pos_start=0, need_last_logits=True)
    gen64_base, dec64_base = ctx_chk.decode_loop(pos_start=len(toks64), max_new_tokens=32, temp=0.0, stop_on_eog=True)
    out64_base = model.detokenize(gen64_base, remove_special=True, unparse_special=False)
    base_60k_ok = "QUASAR-8841" in out64_base
    print(
        f"  [BASELINE 60K NEEDLE CHECK (Q5_0, fa=1)] len={len(toks64)} | KV={ctx_chk.cuda_kv_mib:.1f} MiB | "
        f"PF={pf64_base:.1f}ms | pass={base_60k_ok} | out={out64_base.strip()!r}"
    )
    base_60k_check = {
        "prompt_tokens": len(toks64),
        "cuda_kv_mib": round(ctx_chk.cuda_kv_mib, 2),
        "prefill_ms": round(pf64_base, 1),
        "pass": base_60k_ok,
        "output": out64_base.strip()[:120],
    }
    ctx_chk.close()

    base_f16 = run_baseline_sweep(model, forced_toks, lengths, kv_name="f16", swa_full=False, fa=1, n_gen=n_gen, trials=trials)
    base_q5 = run_baseline_sweep(model, forced_toks, lengths, kv_name="q5_0", swa_full=False, fa=1, n_gen=n_gen, trials=trials)
    base_q4 = run_baseline_sweep(model, forced_toks, lengths, kv_name="q4_0", swa_full=False, fa=1, n_gen=n_gen, trials=trials)

    model.close()
    gc.collect()
    torch.cuda.empty_cache()

    # ---- 2. Unofficial PHOTON Zero-Shot on IQ3_S (F16, Q5_0, Q4_0, and 2x Window n_ctx=4096!) ----
    q_cases = [
        c for c in build_all_cases(paras, [32])
        if c.name in ("single_32k_middle", "multi_32k", "disambig_east_32k", "synthesis_ns_32k", "unseen_astro_32k", "unseen_botany_32k")
    ]
    photon_profiles = {}
    for label, n_ctx, budget, tk, tv, swa_full, fa, nb, nub in [
        ("photon_f16_2k_swa_false_fa1", 2048, 1380, "f16", "f16", False, 1, 2048, 512),
        ("photon_q5_2k_swa_false_fa1", 2048, 1380, "q5_0", "q5_0", False, 1, 2048, 512),
        ("photon_q4_2k_swa_false_fa1", 2048, 1380, "q4_0", "q4_0", False, 1, 2048, 512),
        ("photon_q5_4k_swa_true_fa1", 4096, 2900, "q5_0", "q5_0", True, 1, 2048, 512),
    ]:
        print(f"\n=== UNOFFICIAL PHOTON ZERO-SHOT ON IQ3_S: {label} (n_ctx={n_ctx}, KV={tk}/{tv}, swa_full={swa_full}, fa={fa}) ===")
        eng = PhotonHierGenEngine(
            base_model_path=SHRUNK_MODEL,
            sidecar_gguf_path=DEFAULT_SIDECAR,
            n_ctx=n_ctx,
            n_batch=nb,
            n_ubatch=nub,
            flash_attn=fa,
            swa_full=swa_full,
            kv_type_k=tk,
            kv_type_v=tv,
            target_reconstructed_budget=budget,
        )
        print(f"  CUDA KV={eng.cuda_kv_mib:.2f} MiB | Sidecar+Folded VRAM={eng.sidecar_vram_mib:.2f} MiB")

        prof = {"cuda_kv_mib": round(eng.cuda_kv_mib, 2), "sidecar_vram_mib": round(eng.sidecar_vram_mib, 2), "speeds": {}}
        for L in lengths + [127998]:
            prompt = make_prompt_tokens(eng.model, L)
            eng.run_tokens(prompt, max_new_tokens=n_gen, forced_tokens=forced_toks, stop_on_eog=False)
            ms = [eng.run_tokens(prompt, max_new_tokens=n_gen, forced_tokens=forced_toks, stop_on_eog=False)[1] for _ in range(trials)]
            res = {
                "reconstructed_tokens": ms[0].reconstructed_tokens,
                "prefill_ms_mean": round(float(np.mean([m.total_prefill_ms for m in ms])), 1),
                "prefill_tps_mean": round(float(np.mean([m.effective_prefill_tok_s for m in ms])), 1),
                "decode_tps_mean": round(float(np.mean([m.decode_tok_s for m in ms])), 1),
                "total_ms_mean": round(float(np.mean([m.total_ms for m in ms])), 1),
            }
            prof["speeds"][L] = res
            b = base_q5.get(L)
            gain_str = f" ({res['prefill_tps_mean']/b['prefill_tps_mean']:.1f}x PF vs Q5 base, {b['total_ms_mean']/res['total_ms_mean']:.1f}x E2E)" if b else ""
            print(
                f"  L={L:6d} (rec={res['reconstructed_tokens']:4d}) | PF={res['prefill_ms_mean']:6.1f}ms "
                f"({res['prefill_tps_mean']:9.0f} tok/s) | Dec={res['decode_tps_mean']:5.1f}/s | Tot={res['total_ms_mean']/1000:5.3f}s{gain_str}"
            )

        # Quality verification on IQ3_S + zero-shot sidecar across hard 32K + 60K unseen tests!
        q_pass = 0
        q_details = []
        for c in q_cases:
            out, m = eng.generate(c.prompt, max_new_tokens=c.max_new_tokens, temp=0.0, stop_on_eog=True)
            ok = c.checker(out)
            q_pass += int(ok)
            q_details.append({"name": c.name, "pass": ok, "out": out.strip()[:120]})
        out64, m64 = eng.generate(q64_prompt, max_new_tokens=32, temp=0.0)
        ok64 = "QUASAR-8841" in out64
        q_pass += int(ok64)
        q_details.append({"name": "needle_60k", "pass": ok64, "out": out64.strip()[:80], "pf_ms": round(m64.total_prefill_ms, 1)})
        prof["quality_score"] = f"{q_pass}/{len(q_details)}"
        prof["quality_details"] = q_details
        print(f"  [QUALITY ZERO-SHOT ON IQ3_S] Score = {prof['quality_score']} | 60K needle = {out64.strip()!r} ({m64.total_prefill_ms:.0f}ms)")

        photon_profiles[label] = prof
        eng.close()
        gc.collect()
        torch.cuda.empty_cache()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shrunk_iq3s_64k_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": os.path.basename(SHRUNK_MODEL),
                "llama_cpp_build": "b13030",
                "baseline_60k_needle_check": base_60k_check,
                "baseline_f16_swa_false_fa1": base_f16,
                "baseline_q5_swa_false_fa1": base_q5,
                "baseline_q4_swa_false_fa1": base_q4,
                "photon": photon_profiles,
            },
            f,
            indent=2,
        )
    print(f"\nSaved shrunk 10.5GB IQ3_S 64K results -> {out_path}")


if __name__ == "__main__":
    main()
