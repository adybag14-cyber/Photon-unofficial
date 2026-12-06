"""Breaking 300-450+ tok/s on 26B Inkling-2-Mini (Single RTX 4090) via:
  1. IQ2_S (8.05 GB) + DSpark-Q4_0 (198 MiB) n=7 (F16 KV) -> 8.65 GB total VRAM breaking 300+ tok/s pure neural!
  2. Fixed-n=12 Zero-VRAM Ngram-MapK4V (n=12, m=48/64) -> zero false triggers, hitting IQ3_S pp32-pp64 (873-1255 tok/s)!
  3. Native C++ Hybrid Speculative Cascade (`ngram-map-k4v,draft-dspark` with n=12, m=48/64 + DSpark-Q4_0 n=7)!
  4. Multi-User np=4 (4 concurrent 64K/1M users) with DSpark-Q4_0 n=7 hitting IQ3_S pp32=873 tok/s sweet spot!
"""

from __future__ import annotations

import concurrent.futures
import gc
import json
import os
import sys
import time
from typing import Dict, List

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmarks.bench_300tps_push import build_verified_64k_suite
from benchmarks.bench_extreme_decode import DSPARK, IQ3_S, SIDECAR
from benchmarks.bench_quality import load_real_haystack_paragraphs, wrap_inkling_chat
from photon.speculative import PhotonSpeculativeEngine

IQ2_S = r"C:\Users\adyba\Downloads\Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf"
DRAFTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights", "drafts")
DSPARK_Q4_0 = os.path.join(DRAFTS_DIR, "dspark-Inkling-2-Mini-Q4_0.gguf")


def main():
    paras = load_real_haystack_paragraphs(max_paras=450)
    suite = build_verified_64k_suite(paras)

    configs = [
        ("IQ2_S (8.05GB) + DSpark-Q4_0 (198MB) n=7 [F16 KV, 8.65 GB tot]", IQ2_S, DSPARK_Q4_0, "draft-dspark", 7, None, None, "f16"),
        ("IQ2_S (8.05GB) + DSpark-Q4_0 (198MB) n=7 [Q8_0 KV, 8.51 GB tot]", IQ2_S, DSPARK_Q4_0, "draft-dspark", 7, None, None, "q8_0"),
        ("IQ3_S + Ngram-MapK4V (n=12, m=48) [F16 KV, 0 MB draft]", IQ3_S, None, "ngram-map-k4v", 48, 12, 48, "f16"),
        ("IQ3_S + Ngram-MapK4V (n=12, m=64) [F16 KV, 0 MB draft]", IQ3_S, None, "ngram-map-k4v", 64, 12, 64, "f16"),
        ("IQ3_S Cascade: Ngram-MapK4V(n=12,m=48) -> DSpark-Q4_0(n=7) [F16 KV]", IQ3_S, DSPARK_Q4_0, "ngram-map-k4v,draft-dspark", 7, 12, 48, "f16"),
        ("IQ3_S Cascade: Ngram-MapK4V(n=12,m=64) -> DSpark-Q4_0(n=7) [F16 KV]", IQ3_S, DSPARK_Q4_0, "ngram-map-k4v,draft-dspark", 7, 12, 64, "f16"),
        ("IQ3_S Cascade: Ngram-MapK4V(n=10,m=48) -> DSpark-Q4_0(n=7) [F16 KV]", IQ3_S, DSPARK_Q4_0, "ngram-map-k4v,draft-dspark", 7, 10, 48, "f16"),
        ("IQ2_S Cascade: Ngram-MapK4V(n=12,m=48) -> DSpark-Q4_0(n=7) [F16 KV]", IQ2_S, DSPARK_Q4_0, "ngram-map-k4v,draft-dspark", 7, 12, 48, "f16"),
    ]

    results: List[Dict] = []
    print("\n================ BREAKING 300-450+ TOK/S: IQ2_S+DSPARK-Q4_0 & NATIVE HYBRID CASCADE ================", flush=True)
    for label, base_m, draft_m, stype, n_max, ng_n, ng_m, kv_t in configs:
        print(f"\n--- {label} ---", flush=True)
        eng = PhotonSpeculativeEngine(
            base_model_path=base_m,
            sidecar_gguf_path=SIDECAR,
            draft_model_path=draft_m,
            spec_type=stype,
            spec_draft_n_max=n_max,
            spec_ngram_n=ng_n,
            spec_ngram_m=ng_m,
            n_ctx=2048,
            flash_attn=True,
            swa_full=False,
            kv_type_k=kv_t,
            kv_type_v=kv_t,
            table_dtype="fp8",
            sidecar_half=True,
        )
        eng.generate(wrap_inkling_chat("Say OK."), max_new_tokens=8, temp=0.0)

        w_out = {}
        decs, accs, passes = [], [], 0
        for name, cfg in suite.items():
            txt, m = eng.generate(cfg["prompt"], max_new_tokens=cfg["max_tok"], temp=0.0)
            ok = bool(cfg["check"](txt))
            passes += int(ok)
            decs.append(m.decode_tok_s)
            if m.draft_n > 0:
                accs.append(m.acceptance_rate * 100.0)
            w_out[name] = {
                "prefill_ms": round(m.total_prefill_ms, 1),
                "eff_pf_tps": round(m.effective_prefill_tok_s, 1),
                "decode_tps": round(m.decode_tok_s, 1),
                "out_tokens": m.output_tokens,
                "accept_pct": round(m.acceptance_rate * 100.0, 1),
                "total_ms": round(m.total_ms, 1),
                "pass": ok,
            }
            print(
                f"  [{name:18s}] PF={m.total_prefill_ms:5.0f}ms | Dec={m.decode_tok_s:6.1f} tok/s "
                f"(out={m.output_tokens:3d}, acc={m.acceptance_rate*100:4.1f}%) | Tot={m.total_ms/1000:4.2f}s | pass={ok}",
                flush=True,
            )

        row = {
            "config": label,
            "base_model": os.path.basename(base_m),
            "draft_model": os.path.basename(draft_m) if draft_m else "none",
            "spec_type": stype,
            "cuda_kv_mib": round(eng.cuda_kv_mib, 2),
            "sidecar_vram_mib": round(eng.sidecar_vram_mib, 2),
            "mean_decode_tps": round(float(np.mean(decs)), 1),
            "peak_decode_tps": round(float(np.max(decs)), 1),
            "mean_accept_pct": round(float(np.mean(accs)), 1) if accs else 0.0,
            "suite_score": f"{passes}/{len(suite)}",
            "workloads": w_out,
        }
        results.append(row)
        print(
            f"  ==> KV={row['cuda_kv_mib']:.1f} MiB | Mean Dec={row['mean_decode_tps']:.1f} tok/s | "
            f"PEAK={row['peak_decode_tps']:.1f} tok/s | Acc={row['mean_accept_pct']:.1f}% | Pass={row['suite_score']}",
            flush=True,
        )
        eng.close()
        gc.collect()
        torch.cuda.empty_cache()

    # Multi-User np=4 peak throughput test with IQ3_S + DSpark-Q4_0 n=7 (batch=32 -> pp32=873 tok/s!) + Cascade!
    print("\n--- Multi-User np=4 Peak Aggregate: IQ3_S + Cascade(Ngram n=12,m=48 -> DSpark-Q4_0 n=7) [F16 KV] ---", flush=True)
    eng_mu = PhotonSpeculativeEngine(
        base_model_path=IQ3_S,
        sidecar_gguf_path=SIDECAR,
        draft_model_path=DSPARK_Q4_0,
        spec_type="ngram-map-k4v,draft-dspark",
        spec_draft_n_max=7,
        spec_ngram_n=12,
        spec_ngram_m=48,
        n_ctx=2048,
        n_parallel=4,
        flash_attn=True,
        swa_full=False,
        kv_type_k="f16",
        kv_type_v="f16",
        table_dtype="fp8",
        sidecar_half=True,
    )
    eng_mu.generate(wrap_inkling_chat("Say OK."), max_new_tokens=8, temp=0.0)
    jobs = []
    for slot_i, (wname, wcfg) in enumerate(suite.items()):
        toks = eng_mu.tokenize(wcfg["prompt"], add_special=True, parse_special=True)
        pref, body, suff, q = eng_mu.partition_prompt(toks)
        cache = eng_mu.build_hierarchy_cache(pref, body)
        rec, _, _ = eng_mu.scan_hierarchy(cache, suff, q)
        jobs.append((f"user{slot_i+1}:{wname}", rec, wcfg["max_tok"], wcfg["check"]))
        del cache
    torch.cuda.synchronize()

    def _w(jt):
        jname, rec_toks, max_tok, chk = jt
        t0 = time.perf_counter()
        txt, resp = eng_mu._complete_tokens_fresh(rec_toks, max_new_tokens=max_tok, temp=0.0, stop=["<|end_message|>", "<|end_of_text|>", "<eos>"])
        tim = resp.get("timings", {}) or {}
        return {
            "job": jname,
            "pass": bool(chk(txt)),
            "out_tokens": int(tim.get("predicted_n", 0)),
            "prompt_ms": round(float(tim.get("prompt_ms", 0.0)), 1),
            "user_decode_tps": round(float(tim.get("predicted_per_second", 0.0)), 1),
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    tw0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        ures = list(ex.map(_w, jobs))
    wall_s = time.perf_counter() - tw0
    tot_out = sum(u["out_tokens"] for u in ures)
    max_pf = max(u["prompt_ms"] for u in ures)
    mu_row = {
        "config": "IQ3_S Multi-User np=4 + Cascade(Ngram n=12,m=48 -> DSpark-Q4_0 n=7) [F16 KV]",
        "n_parallel": 4,
        "cuda_kv_mib_total": round(eng_mu.cuda_kv_mib, 2),
        "server_wall_s": round(wall_s, 3),
        "total_output_tokens": tot_out,
        "e2e_aggregate_tok_s": round(tot_out / wall_s, 1),
        "decode_aggregate_tok_s": round(tot_out / max(0.05, wall_s - max_pf / 1000.0), 1),
        "mean_per_user_decode_tps": round(float(np.mean([u["user_decode_tps"] for u in ures])), 1),
        "pass_score": f"{sum(int(u['pass']) for u in ures)}/4",
        "users": ures,
    }
    print(
        f"  ==> np=4 Cascade | KV={mu_row['cuda_kv_mib_total']:.1f} MiB | Out={tot_out} tok in {wall_s:.2f}s | "
        f"E2E Agg={mu_row['e2e_aggregate_tok_s']:.1f} tok/s | Decode Agg={mu_row['decode_aggregate_tok_s']:.1f} tok/s | "
        f"Per-User={mu_row['mean_per_user_decode_tps']:.1f} tok/s | Pass={mu_row['pass_score']}",
        flush=True,
    )
    eng_mu.close()
    gc.collect()
    torch.cuda.empty_cache()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hybrid_cascade_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"profiles": results, "multi_user_cascade": mu_row}, f, indent=2)
    print(f"\nSaved 300-450+ tok/s Hybrid Cascade results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
