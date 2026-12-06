"""Final 300+ tok/s Single-Stream Sprint: IQ2_S + DSpark-Q8_0 & Ngram-Mod/MapK4V(n=12) -> DSpark Cascade!"""

from __future__ import annotations

import gc
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmarks.bench_300tps_knockout import build_ide_module_edit_64k
from benchmarks.bench_300tps_push import build_verified_64k_suite
from benchmarks.bench_extreme_decode import DSPARK, IQ3_S, SIDECAR
from benchmarks.bench_quality import load_real_haystack_paragraphs, wrap_inkling_chat
from photon.speculative import PhotonSpeculativeEngine

IQ2_S = r"C:\Users\adyba\Downloads\Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf"
DSPARK_Q4_0 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights", "drafts", "dspark-Inkling-2-Mini-Q4_0.gguf")


def main():
    paras = load_real_haystack_paragraphs(max_paras=450)
    suite = build_verified_64k_suite(paras)
    ide_task = build_ide_module_edit_64k(paras)

    configs = [
        ("IQ2_S + DSpark-Q8_0(n=7) [F16 KV, pure neural]", IQ2_S, DSPARK, "draft-dspark", 7, None, None, "f16"),
        ("IQ2_S Cascade: Ngram-MapK4V(n=12,m=48) -> DSpark-Q8_0(n=7) [F16 KV]", IQ2_S, DSPARK, "ngram-map-k4v,draft-dspark", 7, 12, 48, "f16"),
        ("IQ2_S Cascade: Ngram-Mod(match=16,m=48) -> DSpark-Q8_0(n=7) [F16 KV]", IQ2_S, DSPARK, "ngram-mod,draft-dspark", 7, 16, 48, "f16"),
        ("IQ3_S Cascade: Ngram-Mod(match=16,m=48) -> DSpark-Q4_0(n=7) [F16 KV]", IQ3_S, DSPARK_Q4_0, "ngram-mod,draft-dspark", 7, 16, 48, "f16"),
    ]

    results = []
    print("\n================ 300+ TOK/S FINALE: IQ2_S + NGRAM-MOD/MAPK4V(12) -> DSPARK ================", flush=True)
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
        decs_4, passes_4 = [], 0
        for name, cfg in list(suite.items()) + [("ide_module_edit_64k", ide_task)]:
            txt, m = eng.generate(cfg["prompt"], max_new_tokens=cfg["max_tok"], temp=0.0)
            ok = bool(cfg["check"](txt))
            if name != "ide_module_edit_64k":
                passes_4 += int(ok)
                decs_4.append(m.decode_tok_s)
            w_out[name] = {
                "prefill_ms": round(m.total_prefill_ms, 1),
                "decode_tps": round(m.decode_tok_s, 1),
                "out_tokens": m.output_tokens,
                "accept_pct": round(m.acceptance_rate * 100.0, 1),
                "total_ms": round(m.total_ms, 1),
                "pass": ok,
            }
            print(
                f"  [{name:20s}] PF={m.total_prefill_ms:5.0f}ms | Dec={m.decode_tok_s:6.1f} tok/s "
                f"(out={m.output_tokens:3d}, acc={m.acceptance_rate*100:4.1f}%) | Tot={m.total_ms/1000:4.2f}s | pass={ok}",
                flush=True,
            )

        all_decs = [v["decode_tps"] for v in w_out.values()]
        all_pass = sum(int(v["pass"]) for v in w_out.values())
        row = {
            "config": label,
            "cuda_kv_mib": round(eng.cuda_kv_mib, 2),
            "sidecar_vram_mib": round(eng.sidecar_vram_mib, 2),
            "mean_4task_tps": round(float(np.mean(decs_4)), 1),
            "peak_4task_tps": round(float(np.max(decs_4)), 1),
            "mean_5task_tps": round(float(np.mean(all_decs)), 1),
            "peak_5task_tps": round(float(np.max(all_decs)), 1),
            "score_4task": f"{passes_4}/4",
            "score_5task": f"{all_pass}/5",
            "workloads": w_out,
        }
        results.append(row)
        print(
            f"  ==> 4-Task Mean={row['mean_4task_tps']:.1f} (Peak={row['peak_4task_tps']:.1f}, {row['score_4task']}) | "
            f"5-Task Mean={row['mean_5task_tps']:.1f} | OVERALL PEAK={row['peak_5task_tps']:.1f} tok/s ({row['score_5task']})",
            flush=True,
        )
        eng.close()
        gc.collect()
        torch.cuda.empty_cache()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "finale_300tps_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"profiles": results}, f, indent=2)
    print(f"\nSaved 300+ tok/s finale -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
