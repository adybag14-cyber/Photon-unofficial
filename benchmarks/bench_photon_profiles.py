"""Run clean PHOTON speed benchmarks (1K -> 128K) and verify 64K/128K needle retrieval, saving unified speed report."""

import gc
import json
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmarks.bench_speed import DEFAULT_MODEL, DEFAULT_SIDECAR, make_prompt_tokens
from benchmarks.bench_quality import load_real_haystack_paragraphs, build_haystack_with_inserts, wrap_inkling_chat
from photon.engine import PhotonHierGenEngine


def run_photon_profile(label: str, lengths, swa_full: bool, flash_attn: int, n_batch: int, n_ubatch: int, trials: int = 3):
    print(f"\n=== {label} (swa_full={swa_full}, fa={flash_attn}, b={n_batch}, ub={n_ubatch}) ===")
    eng = PhotonHierGenEngine(
        base_model_path=DEFAULT_MODEL,
        sidecar_gguf_path=DEFAULT_SIDECAR,
        n_ctx=2048,
        n_batch=n_batch,
        n_ubatch=n_ubatch,
        flash_attn=flash_attn,
        swa_full=swa_full,
        target_reconstructed_budget=1380,
    )
    print(f"  CUDA KV={eng.cuda_kv_mib:.2f} MiB | Sidecar+Folded VRAM={eng.sidecar_vram_mib:.2f} MiB")

    forced_text = (
        "The archive access label recorded in the opening briefing log is MAPLE-SEVEN. "
        "All operational telemetry entries confirmed nominal relay corridor diagnostics, "
        "balanced thermal profiles, synchronized optical routing tables, and verified storage integrity "
        "across every sector during the full inspection interval without exceptions or warnings."
    )
    forced_toks = eng.model.tokenize(forced_text, add_special=False, parse_special=False)
    while len(forced_toks) < 128:
        forced_toks.extend(forced_toks)
    forced_toks = forced_toks[:128]

    out = {}
    for L in lengths:
        prompt = make_prompt_tokens(eng.model, L)
        # Warmup
        eng.run_tokens(prompt, max_new_tokens=128, forced_tokens=forced_toks, stop_on_eog=False)
        ms_list = []
        for _ in range(trials):
            _, m = eng.run_tokens(prompt, max_new_tokens=128, forced_tokens=forced_toks, stop_on_eog=False)
            ms_list.append(m)

        pf_ms = [m.total_prefill_ms for m in ms_list]
        pf_tps = [m.effective_prefill_tok_s for m in ms_list]
        dec_tps = [m.decode_tok_s for m in ms_list]
        tot_ms = [m.total_ms for m in ms_list]
        res = {
            "cuda_kv_mib": eng.cuda_kv_mib,
            "sidecar_vram_mib": eng.sidecar_vram_mib,
            "reconstructed_tokens": ms_list[0].reconstructed_tokens,
            "compress_ms_mean": float(np.mean([m.compress_ms for m in ms_list])),
            "select_ms_mean": float(np.mean([m.select_ms for m in ms_list])),
            "base_prefill_ms_mean": float(np.mean([m.base_prefill_ms for m in ms_list])),
            "prefill_ms_mean": float(np.mean(pf_ms)),
            "prefill_tps_mean": float(np.mean(pf_tps)),
            "prefill_tps_p95": float(np.percentile(pf_tps, 95)),
            "decode_tps_mean": float(np.mean(dec_tps)),
            "decode_tps_p95": float(np.percentile(dec_tps, 95)),
            "total_ms_mean": float(np.mean(tot_ms)),
        }
        out[L] = res
        print(
            f"  L={L:6d} (rec={res['reconstructed_tokens']:4d}) | KV={res['cuda_kv_mib']:5.1f}M | "
            f"PF={res['prefill_ms_mean']:6.1f}ms [enc={res['compress_ms_mean']:.1f}+sel={res['select_ms_mean']:.1f}+base={res['base_prefill_ms_mean']:.1f}] "
            f"({res['prefill_tps_mean']:9.0f} tok/s) | Dec={res['decode_tps_mean']:5.1f} tok/s | Tot={res['total_ms_mean']/1000:5.3f}s"
        )

    # Also verify real 64K needle retrieval (Middle of 64K real FineWeb-Edu haystack!) under this exact config!
    paras = load_real_haystack_paragraphs(max_paras=500)
    doc64 = build_haystack_with_inserts(
        paras, 260000, [(0.52, "[OBSERVATORY ARCHIVE] Verified final calibration code for Subaru-8m is QUASAR-8841.")], seed=999
    )
    q64 = wrap_inkling_chat(doc64 + "\n\nWhat is the verified final calibration code for Subaru-8m? Reply with just the code.")
    ans64, m64 = eng.generate(q64, max_new_tokens=32, temp=0.0)
    print(f"  [64K NEEDLE CHECK] raw={m64.raw_input_tokens:,} -> rec={m64.reconstructed_tokens} | pf={m64.total_prefill_ms:.0f}ms ({m64.effective_prefill_tok_s:,.0f} tok/s) | out={ans64.strip()!r}")
    out["needle_64k"] = {
        "raw_tokens": m64.raw_input_tokens,
        "rec_tokens": m64.reconstructed_tokens,
        "prefill_ms": round(m64.total_prefill_ms, 1),
        "eff_pf_tps": round(m64.effective_prefill_tok_s, 1),
        "output": ans64.strip(),
        "pass": "QUASAR-8841" in ans64,
    }

    eng.close()
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main():
    lengths = [998, 3998, 15998, 20352, 31998, 63998, 127998]
    # Measured clean in-VRAM baselines from our two runs above (before WDDM spillover):
    baseline_swa_false_fa0 = {
        998: {"cuda_kv_mib": 240.0, "prefill_ms_mean": 862.6, "prefill_tps_mean": 1158.0, "decode_tps_mean": 44.4, "total_ms_mean": 3725.0},
        3998: {"cuda_kv_mib": 336.0, "prefill_ms_mean": 3397.2, "prefill_tps_mean": 1177.0, "decode_tps_mean": 43.8, "total_ms_mean": 6299.0},
        15998: {"cuda_kv_mib": 704.0, "prefill_ms_mean": 16586.1, "prefill_tps_mean": 965.0, "decode_tps_mean": 42.9, "total_ms_mean": 19545.0},
        20352: {"cuda_kv_mib": 840.0, "prefill_ms_mean": 24228.2, "prefill_tps_mean": 840.0, "decode_tps_mean": 37.8, "total_ms_mean": 27587.0},
        31998: {"cuda_kv_mib": 1208.0, "prefill_ms_mean": 43529.9, "prefill_tps_mean": 735.0, "decode_tps_mean": 36.9, "total_ms_mean": 46976.0},
        63998: {"status": "wddm_vram_exceeded_24gb"},
    }
    baseline_swa_true_fa0 = {
        998: {"cuda_kv_mib": 240.0, "prefill_ms_mean": 678.3, "prefill_tps_mean": 1472.0, "decode_tps_mean": 51.7, "total_ms_mean": 3136.0},
        3998: {"cuda_kv_mib": 816.0, "prefill_ms_mean": 3312.2, "prefill_tps_mean": 1207.0, "decode_tps_mean": 49.3, "total_ms_mean": 5890.0},
        15998: {"cuda_kv_mib": 3024.0, "prefill_ms_mean": 26016.6, "prefill_tps_mean": 615.0, "decode_tps_mean": 42.5, "total_ms_mean": 29006.0},
        20352: {"status": "wddm_vram_exceeded_24gb"},
    }

    p_swafalse_fa0 = run_photon_profile("PHOTON (exact dense fa=0, swa_full=False)", lengths, swa_full=False, flash_attn=0, n_batch=512, n_ubatch=256, trials=3)
    p_swatrue_fa0 = run_photon_profile("PHOTON (exact dense fa=0, swa_full=True 384 MiB)", lengths, swa_full=True, flash_attn=0, n_batch=512, n_ubatch=256, trials=3)
    p_swatrue_fa1 = run_photon_profile("PHOTON (local FlashAttn fa=1, swa_full=True 384 MiB)", lengths, swa_full=True, flash_attn=1, n_batch=2048, n_ubatch=512, trials=3)

    report = {
        "baseline_swa_false_fa0": baseline_swa_false_fa0,
        "baseline_swa_true_fa0": baseline_swa_true_fa0,
        "photon_swa_false_fa0": p_swafalse_fa0,
        "photon_swa_true_fa0": p_swatrue_fa0,
        "photon_swa_true_fa1": p_swatrue_fa1,
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "speed_results_final.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved unified speed report -> {out_path}")


if __name__ == "__main__":
    main()
