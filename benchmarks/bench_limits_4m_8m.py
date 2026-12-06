"""Finding the Physical Limits on a Single RTX 4090:
  Part 1: 4,000,000 (4M) and 8,000,000 (8M) Tokens LIVE (4x–8x BEYOND Inkling-2-Mini's native 1M limit!)
          measuring exact compression ms, scan ms, TTFT, effective tok/s, peak PyTorch VRAM, and needle accuracy!
  Part 2: Ultra-Compact < 9.5 GB Total VRAM Speed Ceiling:
          Q2_K_XL (8.86 GB, 98.0% ret) & IQ2_S (8.05 GB, 94.3% ret) with Q8_0 KV (161.5 MiB) + DSpark-Q8_0 n=5!
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmarks.bench_1m_and_multihop import build_fast_long_tokens
from benchmarks.bench_300tps_push import build_verified_64k_suite
from benchmarks.bench_extreme_decode import DSPARK, IQ2_S, IQ3_S, Q2_K_XL, SIDECAR
from benchmarks.bench_quality import load_real_haystack_paragraphs, wrap_inkling_chat
from photon.speculative import PhotonSpeculativeEngine


def main():
    paras = load_real_haystack_paragraphs(max_paras=450)

    # =========================================================================
    # PART 1: 4,000,000 (4M) & 8,000,000 (8M) TOKENS LIVE ON ONE RTX 4090!
    # =========================================================================
    print("\n================ PART 1: LIVE 4,000,000 (4M) & 8,000,000 (8M) TOKEN STRESS TEST ================")
    eng = PhotonSpeculativeEngine(
        base_model_path=IQ3_S,
        sidecar_gguf_path=SIDECAR,
        draft_model_path=DSPARK,
        spec_type="draft-dspark",
        spec_draft_n_max=5,
        n_ctx=2048,
        flash_attn=True,
        swa_full=False,
        kv_type_k="q4_0",
        kv_type_v="q4_0",
        table_dtype="fp8",
        sidecar_half=True,
        macro_segment_tokens=65536,
    )
    eng.generate(wrap_inkling_chat("Say OK."), max_new_tokens=8, temp=0.0)
    tile_tokens = eng.tokenize("\n\n".join(paras[:140]), add_special=False, parse_special=False)
    user_open = eng.tokenize(
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>[ARCHIVE LOG START]\n",
        add_special=True, parse_special=True,
    )
    model_tail = "<|end_message|><|message_model|><|content_text|>"
    mib_per_1k_fp16 = 187.5

    extreme_scale = []
    for target_len, code, site in [
        (4000000, "SUPERCLUSTER-4M", "Square-Kilometre-Array"),
        (8000000, "COSMOS-8000K", "Thirty-Meter-Telescope"),
    ]:
        q_str = f"\n\nWhat is the verified optical calibration ID for {site}? Reply with just the ID."
        suf_t = eng.tokenize(q_str + model_tail, add_special=False, parse_special=True)
        needle_t = eng.tokenize(
            f"\n\n[OBSERVATORY DISPATCH] Verified optical calibration ID for {site} is {code}.\n\n",
            add_special=False, parse_special=False,
        )
        inserts = [(0.52, needle_t)]
        if target_len == 8000000:
            n_t2 = eng.tokenize(
                "\n\n[DEEP-SPACE TELEMETRY] Confirmed cryo-mirror operating temperature for TMT-Primary is 38.4 Kelvin.\n\n",
                add_special=False, parse_special=False,
            )
            inserts.append((0.83, n_t2))

        full_toks = build_fast_long_tokens(tile_tokens, user_open, suf_t, target_len, inserts)
        raw_len = len(full_toks)
        torch.cuda.reset_peak_memory_stats()
        t_p = time.perf_counter()
        p_t, b_t, s_t, q_t = eng.partition_prompt(full_toks)
        part_ms = (time.perf_counter() - t_p) * 1000.0

        cache = eng.build_hierarchy_cache(p_t, b_t)
        rec, _, scan_ms = eng.scan_hierarchy(cache, s_t, q_t)
        peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)

        out_txt, resp = eng._complete_tokens(rec, max_new_tokens=32, temp=0.0, stop=["<|end_message|>", "<|end_of_text|>", "<eos>"])
        tim = resp.get("timings", {}) or {}
        prompt_ms = float(tim.get("prompt_ms", 0.0))
        ttft = cache.compress_ms + part_ms + scan_ms + prompt_ms
        eff_tps = raw_len / max(1e-6, ttft / 1000.0)
        dense_fp16_mib = (raw_len / 1024.0) * mib_per_1k_fp16
        eff_bpe = 16.0 * (eng.cuda_kv_mib / dense_fp16_mib)
        kv_comp = dense_fp16_mib / max(1.0, eng.cuda_kv_mib)
        ok = code in out_txt

        row = {
            "raw_tokens": raw_len,
            "compress_ms": round(cache.compress_ms, 1),
            "scan_ms": round(scan_ms, 1),
            "base_prefill_ms": round(prompt_ms, 1),
            "ttft_ms": round(ttft, 1),
            "effective_prefill_tok_s": round(eff_tps, 1),
            "cuda_kv_mib": round(eng.cuda_kv_mib, 2),
            "dense_fp16_kv_gib": round(dense_fp16_mib / 1024.0, 1),
            "eff_bits_per_elem": round(eff_bpe, 6),
            "kv_compression_x": round(kv_comp, 1),
            "peak_pytorch_vram_mib": round(peak_mib, 1),
            "output": out_txt.strip()[:80],
            "pass": ok,
        }
        extreme_scale.append(row)
        print(
            f"  L={raw_len:10,d} | comp={row['compress_ms']:6.1f}ms scan={row['scan_ms']:5.1f}ms pf={row['base_prefill_ms']:5.1f}ms | "
            f"TTFT={row['ttft_ms']:7.1f}ms ({row['effective_prefill_tok_s']:11,.0f} tok/s!) | "
            f"eff={eff_bpe:.5f} bpe ({kv_comp:8.1f}x KV vs {row['dense_fp16_kv_gib']:.0f} GiB!) | peak_torch={peak_mib:5.0f} MiB | pass={ok} ({row['output']!r})"
        )

        # Cached Turn 2 at 8,000,000 tokens!
        if target_len == 8000000:
            q2_str = "What is the confirmed cryo-mirror operating temperature for TMT-Primary? Reply with the exact value."
            s2_t = eng.tokenize("\n\n" + q2_str + model_tail, add_special=False, parse_special=True)
            q2_t = eng.tokenize(q2_str, add_special=False, parse_special=False)
            rec2, _, sc2_ms = eng.scan_hierarchy(cache, s2_t, q2_t)
            out2, r2 = eng._complete_tokens(rec2, max_new_tokens=32, temp=0.0, stop=["<|end_message|>", "<|end_of_text|>", "<eos>"])
            pf2 = float((r2.get("timings") or {}).get("prompt_ms", 0.0))
            ttft2 = sc2_ms + pf2
            eff2 = raw_len / max(1e-6, ttft2 / 1000.0)
            ok2 = "38.4" in out2
            row["cached_turn2_8m"] = {
                "scan_ms": round(sc2_ms, 1),
                "base_prefill_ms": round(pf2, 1),
                "ttft_ms": round(ttft2, 1),
                "effective_prefill_tok_s": round(eff2, 1),
                "output": out2.strip()[:80],
                "pass": ok2,
            }
            print(
                f"  [8M CACHED TURN 2 (83% depth)] comp=0.0ms scan={sc2_ms:5.1f}ms pf={pf2:5.1f}ms | "
                f"TTFT={ttft2:6.1f}ms ({eff2:11,.0f} tok/s!) | pass={ok2} ({out2.strip()!r})"
            )

        del cache, full_toks
        gc.collect()
        torch.cuda.empty_cache()

    eng.close()
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: SUB-9.5 GB VRAM SPEED CEILING (Q2_K_XL & IQ2_S + Q8_0 KV + DSpark n=5)
    # =========================================================================
    print("\n================ PART 2: SUB-9.5 GB TOTAL VRAM SPEED CEILING (Q8_0 KV + DSpark n=5) ================")
    suite = build_verified_64k_suite(paras)
    compact_rows = []
    for label, mpath, base_gb in [
        ("Q2_K_XL (8.86GB GPU, 98.0% ret) + DSpark-Q8 n=5 (Q8_0 KV)", Q2_K_XL, 8.86),
        ("IQ2_S (8.05GB GPU, 94.3% ret) + DSpark-Q8 n=5 (Q8_0 KV)", IQ2_S, 8.05),
    ]:
        print(f"\n--- {label} ---")
        e2 = PhotonSpeculativeEngine(
            base_model_path=mpath,
            sidecar_gguf_path=SIDECAR,
            draft_model_path=DSPARK,
            spec_type="draft-dspark",
            spec_draft_n_max=5,
            n_ctx=2048,
            flash_attn=True,
            swa_full=False,
            kv_type_k="q8_0",
            kv_type_v="q8_0",
            table_dtype="fp8",
            sidecar_half=True,
        )
        e2.generate(wrap_inkling_chat("Say OK."), max_new_tokens=8, temp=0.0)
        decs, accs, passes = [], [], 0
        w_out = {}
        for name, cfg in suite.items():
            txt, m = e2.generate(cfg["prompt"], max_new_tokens=cfg["max_tok"], temp=0.0)
            ok = bool(cfg["check"](txt))
            passes += int(ok)
            decs.append(m.decode_tok_s)
            if m.draft_n > 0:
                accs.append(m.acceptance_rate * 100.0)
            w_out[name] = {
                "prefill_ms": round(m.total_prefill_ms, 1),
                "decode_tps": round(m.decode_tok_s, 1),
                "accept_pct": round(m.acceptance_rate * 100.0, 1),
                "pass": ok,
            }
            print(f"  [{name:18s}] PF={m.total_prefill_ms:5.0f}ms | Dec={m.decode_tok_s:6.1f} tok/s (acc={m.acceptance_rate*100:4.1f}%) | pass={ok}")
        tot_vram_gb = base_gb + 0.40 + (e2.cuda_kv_mib + e2.sidecar_vram_mib) / 1024.0
        crow = {
            "profile": label,
            "total_gpu_vram_est_gb": round(tot_vram_gb, 2),
            "cuda_kv_mib": round(e2.cuda_kv_mib, 2),
            "sidecar_vram_mib": round(e2.sidecar_vram_mib, 2),
            "mean_decode_tps": round(float(np.mean(decs)), 1),
            "peak_decode_tps": round(float(np.max(decs)), 1),
            "mean_accept_pct": round(float(np.mean(accs)), 1),
            "suite_score": f"{passes}/{len(suite)}",
            "workloads": w_out,
        }
        compact_rows.append(crow)
        print(
            f"  ==> Est Total VRAM={tot_vram_gb:.2f} GB | Mean Dec={crow['mean_decode_tps']:.1f} tok/s | "
            f"PEAK={crow['peak_decode_tps']:.1f} tok/s | Pass={crow['suite_score']}"
        )
        e2.close()
        gc.collect()
        torch.cuda.empty_cache()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extreme_limits_4m_8m_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"scale_4m_8m": extreme_scale, "compact_sub95gb_q8kv": compact_rows}, f, indent=2)
    print(f"\nSaved 4M/8M & compact ceiling results -> {out_path}")


if __name__ == "__main__":
    main()
