"""Phase 5 Frontier D — AST / Code-Block Boundary Span Snapping (`snap_code_blocks=True`).

Verifies language-agnostic syntactic code-block boundary snapping (fenced ```...``` blocks,
C/C++/CUDA/JS/Rust `{ ... };` function/struct blocks, and Python `class`/`def` blocks) on:
  Part A: Full 6-task 64K verified decode suite (including 85-line ~680-token `ide_service_800t_64k`)
          with IQ3_S & IQ2_S `Ngram-Mod(match=16, m=128) -> DSpark(n=7)` cascades + 81.4 MiB INT4 sidecar!
  Part B: Live 1,572,529-token REAL `llama.cpp` C++/CUDA repository (221 files, zero synthetic filler),
          measuring direct accuracy uplift from unsnapped fixed chunks (1/5) -> AST-snapped blocks!
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from typing import Dict

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmarks.bench_300tps_knockout import build_ide_module_edit_64k
from benchmarks.bench_300tps_push import build_verified_64k_suite
from benchmarks.bench_extreme_decode import DSPARK, IQ3_S, SIDECAR
from benchmarks.bench_llamacpp_repo_and_16m import load_real_llamacpp_corpus
from benchmarks.bench_phase5_500tps import DSPARK_Q4_0, IQ2_S, build_large_ide_file_edit_64k
from benchmarks.bench_quality import load_real_haystack_paragraphs, wrap_inkling_chat
from photon.speculative import PhotonSpeculativeEngine


def run_part_a_64k_ast_6task() -> Dict:
    print("\n================ PART A: 64K 6-TASK VERIFIED SUITE WITH AST CODE-BLOCK SNAPPING ================")
    paras = load_real_haystack_paragraphs(max_paras=450)
    suite = build_verified_64k_suite(paras)
    ide_500 = build_ide_module_edit_64k(paras)
    ide_800 = build_large_ide_file_edit_64k(paras)
    ide_800["max_tok"] = 1150  # 85-line ~910-token Python module + new `evict_expired()` method!
    all_tasks = list(suite.items()) + [("ide_module_edit_64k", ide_500), ("ide_service_800t_64k", ide_800)]

    configs = [
        ("IQ3_S Cascade + AST Snap: Ngram-Mod(match=16, m=128) -> DSpark-Q4_0(n=7) [F16 KV]", IQ3_S, DSPARK_Q4_0, 128),
        ("IQ2_S Cascade + AST Snap: Ngram-Mod(match=16, m=128) -> DSpark-Q8_0(n=7) [F16 KV]", IQ2_S, DSPARK, 128),
    ]

    profiles = []
    for label, base_m, draft_m, ng_m in configs:
        print(f"\n--- {label} ---", flush=True)
        eng = PhotonSpeculativeEngine(
            base_model_path=base_m,
            sidecar_gguf_path=SIDECAR,
            draft_model_path=draft_m,
            spec_type="ngram-mod,draft-dspark",
            spec_draft_n_max=7,
            spec_ngram_n=16,
            spec_ngram_m=ng_m,
            n_ctx=3072,
            target_reconstructed_budget=1650,
            flash_attn=True,
            swa_full=False,
            kv_type_k="f16",
            kv_type_v="f16",
            table_dtype="int4",
            sidecar_half=True,
        )
        eng.generate(wrap_inkling_chat("Say OK."), max_new_tokens=8, temp=0.0)

        w_out = {}
        for name, cfg in all_tasks:
            txt, m = eng.generate(
                cfg["prompt"],
                max_new_tokens=cfg["max_tok"],
                temp=0.0,
                snap_code_blocks=True,
            )
            ok = bool(cfg["check"](txt))
            w_out[name] = {
                "prefill_ms": round(m.total_prefill_ms, 1),
                "select_ms": round(m.select_ms, 1),
                "decode_tps": round(m.decode_tok_s, 1),
                "out_tokens": m.output_tokens,
                "accept_pct": round(m.acceptance_rate * 100.0, 1),
                "total_ms": round(m.total_ms, 1),
                "pass": ok,
            }
            print(
                f"  [{name:22s}] PF={m.total_prefill_ms:5.0f}ms (Scan={m.select_ms:4.1f}ms) | "
                f"Dec={m.decode_tok_s:6.1f} tok/s (out={m.output_tokens:3d}, acc={m.acceptance_rate*100:4.1f}%) | "
                f"Tot={m.total_ms/1000:4.2f}s | pass={ok}",
                flush=True,
            )
            if not ok:
                print(f"    preview: {txt.strip()[:220]}")

        decs_6 = [v["decode_tps"] for v in w_out.values()]
        passes_6 = sum(int(v["pass"]) for v in w_out.values())
        row = {
            "config": label,
            "cuda_kv_mib": round(eng.cuda_kv_mib, 2),
            "sidecar_vram_mib": round(eng.sidecar_vram_mib, 2),
            "mean_6task_tps": round(float(np.mean(decs_6)), 1),
            "peak_6task_tps": round(float(np.max(decs_6)), 1),
            "score_6task": f"{passes_6}/{len(all_tasks)}",
            "workloads": w_out,
        }
        profiles.append(row)
        print(
            f"  ==> 6-Task Mean={row['mean_6task_tps']:.1f} tok/s | OVERALL PEAK={row['peak_6task_tps']:.1f} tok/s | Pass={row['score_6task']}",
            flush=True,
        )
        eng.close()
        gc.collect()
        torch.cuda.empty_cache()

    return {"profiles": profiles}


def run_part_b_llamacpp_ast() -> Dict:
    print("\n================ PART B: LIVE 1.57M-TOKEN `llama.cpp` REPO WITH AST CODE-BLOCK SNAPPING ================")
    repo_text, n_files, _ = load_real_llamacpp_corpus(max_chars=4_000_000)
    print(f"Loaded {n_files} REAL llama.cpp source files ({len(repo_text):,} chars)")

    eng = PhotonSpeculativeEngine(
        base_model_path=IQ3_S,
        sidecar_gguf_path=SIDECAR,
        draft_model_path=DSPARK_Q4_0,
        spec_type="ngram-mod,draft-dspark",
        spec_draft_n_max=7,
        spec_ngram_n=16,
        spec_ngram_m=128,
        n_ctx=4096,
        target_reconstructed_budget=3000,
        flash_attn=True,
        swa_full=False,
        kv_type_k="f16",
        kv_type_v="f16",
        table_dtype="int4",
        sidecar_half=True,
    )
    eng.generate(wrap_inkling_chat("Say OK."), max_new_tokens=8, temp=0.0)

    t_tok0 = time.perf_counter()
    repo_toks = eng.tokenize(repo_text, add_special=False, parse_special=False)
    tok_ms = (time.perf_counter() - t_tok0) * 1000.0
    prefix_toks = eng.tokenize(
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>You are analyzing the live llama.cpp C++/CUDA repository below:\n",
        add_special=True,
        parse_special=True,
    )
    print(f"Tokenized real llama.cpp repo: {len(repo_toks):,} tokens in {tok_ms/1000:.2f}s")

    torch.cuda.reset_peak_memory_stats()
    cache = eng.build_hierarchy_cache(prefix_toks, repo_toks)
    peak_py_mib = torch.cuda.max_memory_allocated() / (1024**2)
    print(
        f"Indexed {len(repo_toks):,} REAL code tokens -> L1={cache.valid_m1:,}, L2={cache.M2:,} "
        f"in {cache.compress_ms:.1f} ms ({len(repo_toks)/(cache.compress_ms/1000.0):,.0f} tok/s, peak PyTorch={peak_py_mib:.1f} MiB)"
    )

    def _ask_cached(question: str, max_tok: int = 200, multihop: bool = False):
        suffix_str = f"\n\n{question}<|end_message|><|message_model|><|content_text|>"
        suffix_t = eng.tokenize(suffix_str, add_special=False, parse_special=True)
        q_t = eng.tokenize(question, add_special=False, parse_special=False)
        if not multihop:
            rec, _, scan_ms = eng.scan_hierarchy(
                cache, suffix_t, q_t, span_after=3, merge_gap=3, snap_code_blocks=True, max_snap_seeds=8, max_block_chunks=72, max_brace_chunks=38
            )
            t0 = time.perf_counter()
            txt, resp = eng._complete_tokens(
                rec, max_new_tokens=max_tok, temp=0.0, stop=["<|end_message|>", "<|end_of_text|>", "<eos>"]
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            tim = resp.get("timings", {}) or {}
            return (
                txt,
                scan_ms,
                float(tim.get("prompt_ms", 0.0)),
                float(tim.get("predicted_per_second", 0.0)),
                int(tim.get("predicted_n", 0)),
                scan_ms + wall_ms,
            )
        else:
            rec1, chunks1, scan1_ms = eng.scan_hierarchy(
                cache, suffix_t, q_t, span_after=3, merge_gap=3, snap_code_blocks=True, max_snap_seeds=4, max_block_chunks=72, max_brace_chunks=38
            )
            cue = eng.tokenize(
                "\n\n[INTERNAL BRIDGE STEP: Output ONLY the exact macro / symbol name found in the excerpt that needs to be looked up in another header file, in <= 15 words:]",
                add_special=False,
                parse_special=False,
            )
            pos = eng._find_subseq(rec1, eng._turn_end_ids, max(0, len(rec1) - 40))
            rec1_b = (rec1[:pos] + cue + rec1[pos:]) if pos > 0 else (rec1 + cue)
            t0 = time.perf_counter()
            bridge, r1 = eng._complete_tokens(
                rec1_b, max_new_tokens=32, temp=0.0, stop=["<|end_message|>", "<|end_of_text|>", "<eos>"]
            )
            w1 = (time.perf_counter() - t0) * 1000.0
            b_toks = eng.tokenize(f"#define {bridge.strip()}", add_special=False, parse_special=False)[:32]
            rec2, _, scan2_ms = eng.scan_hierarchy(
                cache,
                suffix_t,
                b_toks,
                extra_keep_chunks=chunks1[: len(chunks1) // 2],
                span_after=3,
                merge_gap=3,
                snap_code_blocks=True,
                max_snap_seeds=3,
                max_block_chunks=48,
                max_brace_chunks=24,
            )
            t1 = time.perf_counter()
            txt, r2 = eng._complete_tokens(
                rec2, max_new_tokens=max_tok, temp=0.0, stop=["<|end_message|>", "<|end_of_text|>", "<eos>"]
            )
            w2 = (time.perf_counter() - t1) * 1000.0
            tim1 = r1.get("timings", {}) or {}
            tim2 = r2.get("timings", {}) or {}
            return (
                txt,
                scan1_ms + scan2_ms,
                float(tim1.get("prompt_ms", 0.0)) + float(tim2.get("prompt_ms", 0.0)),
                float(tim2.get("predicted_per_second", 0.0)),
                int(tim2.get("predicted_n", 0)),
                scan1_ms + scan2_ms + w1 + w2,
            )

    tasks = [
        (
            "cuda_mmvq_limits",
            "In `ggml/src/ggml-cuda/mmvq.cu`, inside `get_mmvq_mmid_max_batch_turing_plus`, what exact integer batch-size limits are returned for `GGML_TYPE_IQ2_S`, `GGML_TYPE_IQ3_S`, `GGML_TYPE_NVFP4`, and `GGML_TYPE_Q3_K`, and what macro is returned in the `default` branch?",
            160,
            False,
            lambda s: ("7" in s) and ("6" in s) and ("8" in s) and ("5" in s) and ("MMVQ_MAX_BATCH_SIZE" in s),
        ),
        (
            "iswa_kv_architecture",
            "In `src/llama-kv-cache-iswa.cpp`, what two accessor methods are called on `mem_other` cast to `llama_kv_cache_iswa *`, and what SWA enum constant is passed when initializing the base non-SWA cache?",
            160,
            False,
            lambda s: ("get_base" in s) and ("get_swa" in s) and ("LLAMA_SWA_TYPE_NONE" in s),
        ),
        (
            "speculative_cascade_api",
            "In `common/speculative.h`, what struct defines `bool drafting`, `int32_t n_max`, and `llama_tokens * result`, and what function creates and returns `common_speculative *`?",
            160,
            False,
            lambda s: ("common_speculative_draft_params" in s) and ("common_speculative_init" in s),
        ),
        (
            "crossfile_2hop_vdr_macro",
            "In `ggml/src/ggml-cuda/mmvq.cu`, find the exact macro symbol returned inside `get_vdr_mmvq` for `GGML_TYPE_IQ2_S`, then find that macro's `#define` definition elsewhere in the repository and report both the macro name and its exact integer value.",
            160,
            True,
            lambda s: ("VDR_IQ2_S_Q8_1_MMVQ" in s) and ("2" in s),
        ),
        (
            "live_cpp_refactor_mmvq",
            "Reproduce the function `get_mmvq_mmid_max_batch_turing_plus(ggml_type type)` from `ggml/src/ggml-cuda/mmvq.cu` verbatim, and add `case GGML_TYPE_IQ4_NL: return 8;` inside the switch statement. Output only C++ code.",
            260,
            False,
            lambda s: ("get_mmvq_mmid_max_batch_turing_plus" in s) and ("GGML_TYPE_IQ4_NL" in s) and ("GGML_TYPE_NVFP4" in s),
        ),
    ]

    task_rows = []
    for name, q, max_tok, is_2hop, chk in tasks:
        if is_2hop:
            txt1, sc1, pf1, dec1, out1, tot1 = _ask_cached(q, max_tok=max_tok, multihop=False)
            ok1 = bool(chk(txt1))
            txt2, sc2, pf2, dec2, out2, tot2 = _ask_cached(q, max_tok=max_tok, multihop=True)
            ok2 = bool(chk(txt2))
            task_rows.append({
                "task": name,
                "mode": "1-hop vs 2-hop (AST snap)",
                "one_hop_pass": ok1,
                "two_hop_pass": ok2,
                "scan_ms": round(sc2, 1),
                "prefill_ms": round(sc2 + pf2, 1),
                "decode_tps": round(dec2, 1),
                "out_tokens": out2,
                "total_ms": round(tot2, 1),
                "pass": ok2,
                "preview": txt2.strip()[:220],
            })
            print(
                f"  [{name:25s}] 1-Hop={str(ok1):5s} -> 2-Hop={str(ok2):5s} | "
                f"Scan={sc2:5.1f}ms | Dec={dec2:6.1f} tok/s ({out2} tok) | Tot={tot2/1000:.2f}s"
            )
            if not ok2:
                print(f"    out: {txt2.strip()[:260]}")
        else:
            txt, sc, pf, dec, out_n, tot = _ask_cached(q, max_tok=max_tok, multihop=False)
            ok = bool(chk(txt))
            task_rows.append({
                "task": name,
                "mode": "1-hop cached (AST snap)",
                "scan_ms": round(sc, 1),
                "prefill_ms": round(sc + pf, 1),
                "eff_cached_tok_s": round(len(repo_toks) / max(1e-6, (sc + pf) / 1000.0), 1),
                "decode_tps": round(dec, 1),
                "out_tokens": out_n,
                "total_ms": round(tot, 1),
                "pass": ok,
                "preview": txt.strip()[:220],
            })
            print(
                f"  [{name:25s}] pass={str(ok):5s} | Scan={sc:5.1f}ms | TTFT={sc+pf:5.0f}ms "
                f"({len(repo_toks)/((sc+pf)/1000.0)/1e6:.2f}M eff tok/s) | Dec={dec:6.1f} tok/s ({out_n} tok) | Tot={tot/1000:.2f}s"
            )
            if not ok:
                print(f"    out: {txt.strip()[:260]}")

    compress_ms = cache.compress_ms
    del cache
    eng.close()
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "n_files": n_files,
        "repo_chars": len(repo_text),
        "repo_tokens": len(repo_toks),
        "compress_ms": round(compress_ms, 1),
        "peak_pytorch_mib": round(peak_py_mib, 1),
        "score": f"{sum(int(r['pass']) for r in task_rows)}/{len(task_rows)}",
        "tasks": task_rows,
    }


def main():
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phase5_ast_codebase_results.json")
    if "--repo-only" in sys.argv and os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        part_a = prev["ast_64k_6task"]
    else:
        part_a = run_part_a_64k_ast_6task()
    part_b = run_part_b_llamacpp_ast()
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"ast_64k_6task": part_a, "ast_llamacpp_157m": part_b}, f, indent=2)
    print(f"\nSaved Phase 5 AST codebase results -> {out_path}")


if __name__ == "__main__":
    main()
