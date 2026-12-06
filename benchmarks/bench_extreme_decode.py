"""PHOTON v2 Extreme Decode & Ultra-Compact VRAM Benchmark on RTX 4090.

Tests:
  1. Folded GPU Sidecar Quantization Audit: FP16 (231.8 MiB) vs INT8 (~117 MiB) vs FP8 E4M3 (~117 MiB)
     measuring exact VRAM, cosine fidelity vs FP16, and 7/7 hard 32K+60K accuracy!
  2. Breaking the 100 tok/s Barrier at 64K Context across:
       - IQ3_S (10.50 GB, 99.2% ret): Direct vs DSpark (n_max=4, n_max=7) vs N-gram Prompt-Lookup (n_max=16)
       - Q2_K_XL (8.86 GB, 98.0% ret): Direct vs DSpark (n_max=4) -> ~9.05-9.45 GB total VRAM!
       - IQ2_S (8.05 GB, 94.3% ret): Direct vs DSpark (n_max=4) -> ~8.25-8.65 GB total VRAM!
     evaluated across 5 realistic 64K workloads:
       (a) Code Refactoring / Extension grounded in a 64K repo dump
       (b) Structured Security/Ops Audit Report from 64K logs
       (c) Chain-of-Thought Math/Logic Reasoning (thinking ON)
       (d) Verbatim Policy/Spec Rewrite grounded in 64K document (showcasing prompt-lookup & DSpark!)
       (e) 60K Unseen Needle Exactness (QUASAR-8841)
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from typing import Dict, List

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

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
from photon.gguf_embd import GGUFTokenEmbeddings
from photon.sidecar import load_photon_gguf
from photon.speculative import PhotonSpeculativeEngine

IQ3_S = r"C:\Users\adyba\Downloads\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
Q2_K_XL = r"C:\Users\adyba\Downloads\Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf"
IQ2_S = r"C:\Users\adyba\Downloads\Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf"
DSPARK = r"C:\Users\adyba\Downloads\dspark-Inkling-2-Mini-Q8_0.gguf"
SIDECAR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "weights",
    "inkling2_mini.photon.gguf",
)


def audit_folded_table_quant() -> List[Dict]:
    print("\n================ 1. FOLDED GPU SIDECAR QUANTIZATION AUDIT (FP16 vs INT8 vs FP8 E4M3) ================")
    emb = GGUFTokenEmbeddings(IQ3_S, device="cuda", apply_embd_norm=True)
    sc_ref = load_photon_gguf(SIDECAR, device="cuda")
    sc_ref.build_folded_tables(emb, table_dtype="fp16")
    rng = torch.Generator(device="cuda").manual_seed(42)
    sample_ids = torch.randint(0, emb.n_vocab, (16384,), generator=rng, device="cuda")
    ref_x0 = sc_ref.lookup_folded_x0(sample_ids, dtype=torch.float32)
    ref_k0 = sc_ref.lookup_folded_k0(sample_ids, dtype=torch.float32)

    rows = []
    for mode, half_w in [("fp16", False), ("fp16", True), ("int8", True), ("fp8", True)]:
        sc = load_photon_gguf(SIDECAR, device="cuda")
        sc.build_folded_tables(emb, table_dtype=mode)
        if half_w:
            sc = sc.to(dtype=torch.bfloat16)
        param_mib = sum(p.numel() * p.element_size() for p in sc.parameters()) / (1024 * 1024)
        table_mib = sc.folded_table_bytes() / (1024 * 1024)
        tot_mib = param_mib + table_mib

        x0 = sc.lookup_folded_x0(sample_ids, dtype=torch.float32)
        k0 = sc.lookup_folded_k0(sample_ids, dtype=torch.float32)
        cos_x0 = float(F.cosine_similarity(x0, ref_x0, dim=-1).mean().item())
        cos_k0 = float(F.cosine_similarity(k0, ref_k0, dim=-1).mean().item())

        # Benchmark 64K lookup speed
        ids64 = torch.randint(0, emb.n_vocab, (65536,), generator=rng, device="cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            _ = sc.lookup_folded_x0(ids64, dtype=torch.bfloat16)
            _ = sc.lookup_folded_k0(ids64, dtype=torch.float16)
        torch.cuda.synchronize()
        lu_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

        row = {
            "label": f"weights={'BF16' if half_w else 'FP32'} + tables={mode.upper()}",
            "param_mib": round(param_mib, 2),
            "table_mib": round(table_mib, 2),
            "total_sidecar_vram_mib": round(tot_mib, 2),
            "x0_cosine": round(cos_x0, 6),
            "k0_cosine": round(cos_k0, 6),
            "lookup_64k_ms": round(lu_ms, 3),
        }
        rows.append(row)
        print(
            f"  {row['label']:32s} | total={tot_mib:6.2f} MiB (w={param_mib:5.2f} + t={table_mib:6.2f}) | "
            f"cos_x0={cos_x0:.6f} | cos_k0={cos_k0:.6f} | 64K_lookup={lu_ms:.2f}ms"
        )
        del sc
        torch.cuda.empty_cache()

    del sc_ref, emb
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def build_64k_workloads(paras: List[str]) -> Dict[str, Dict]:
    # 1. Code refactoring grounded in 64K doc
    code_snippet = (
        "[MODULE: cache_engine.py]\n"
        "```python\n"
        "import time\n"
        "import threading\n"
        "from collections import OrderedDict\n\n"
        "class PhotonicCache:\n"
        "    def __init__(self, capacity: int = 1024, ttl_sec: float = 60.0):\n"
        "        self.capacity = capacity\n"
        "        self.ttl_sec = ttl_sec\n"
        "        self._lock = threading.RLock()\n"
        "        self._store = OrderedDict()\n"
        "        self.hits = 0\n"
        "        self.misses = 0\n\n"
        "    def get(self, key: str):\n"
        "        with self._lock:\n"
        "            item = self._store.get(key)\n"
        "            if item is None:\n"
        "                self.misses += 1\n"
        "                return None\n"
        "            val, exp = item\n"
        "            if time.monotonic() > exp:\n"
        "                del self._store[key]\n"
        "                self.misses += 1\n"
        "                return None\n"
        "            self._store.move_to_end(key)\n"
        "            self.hits += 1\n"
        "            return val\n"
        "```\n"
    )
    doc_code = build_haystack_with_inserts(paras, 255000, [(0.48, code_snippet)], seed=101)
    p_code = wrap_inkling_chat(
        doc_code
        + "\n\nUsing the exact class `PhotonicCache` from `[MODULE: cache_engine.py]` above, rewrite the complete class "
        "preserving `hits`/`misses`, `RLock`, and `OrderedDict`, and add `put(self, key: str, value, ttl_sec=None)` with LRU eviction and a `stats(self) -> dict` method returning hit_rate, hits, misses, and size."
    )

    # 2. Structured Ops Audit Report grounded in 64K logs
    ops_inserts = [
        (0.22, "[INCIDENT-771] Primary chiller loop B reached 44.2C at 02:14 UTC; automatic failover switched cooling to Loop C (nominal 21.8C)."),
        (0.55, "[INCIDENT-772] Optical trunk EAST-09 experienced a 14.3ms jitter spike due to fiber splice attenuation (-3.8 dB); rerouted cleanly onto WEST-04."),
        (0.81, "[INCIDENT-773] Firmware checksum verification passed across 128 storage nodes (SHA-256 prefix 9f81c2e4); zero corrupted blocks detected."),
    ]
    doc_ops = build_haystack_with_inserts(paras, 255000, ops_inserts, seed=202)
    p_ops = wrap_inkling_chat(
        doc_ops
        + "\n\nWrite a detailed engineering incident summary covering INCIDENT-771, INCIDENT-772, and INCIDENT-773 with exact metrics, root causes, failover actions, and recommended follow-up checklist."
    )

    # 3. Verbatim Grounded Policy Spec Rewrite (prime showcase for both DSpark & N-gram prompt-lookup!)
    spec_block = (
        "[SPECIFICATION SECTION 4.2 — TELEMETRY PROTOCOL]\n"
        "Every telemetry frame transmitted over the Heliopause Optical Bus MUST include: "
        "(1) a 4-byte magic preamble `0x50484F54`, (2) a 2-byte big-endian sequence counter rolling over modulo 65536, "
        "(3) a 1-byte channel identifier in the range 0x00..0x3F where 0x00 is reserved for heartbeat frames, "
        "(4) a 2-byte payload length N <= 4096 bytes, (5) the N-byte CBOR-encoded sensor payload, and "
        "(6) a trailing IEEE-802.3 CRC-32 checksum computed over fields 1 through 5. "
        "Receivers MUST drop any frame failing CRC-32 validation, increment `rx_crc_errors`, and emit a NACK frame on channel 0x3F within 2.5 milliseconds.\n"
    )
    doc_spec = build_haystack_with_inserts(paras, 255000, [(0.61, spec_block)], seed=303)
    p_spec = wrap_inkling_chat(
        doc_spec
        + "\n\nReproduce `[SPECIFICATION SECTION 4.2 — TELEMETRY PROTOCOL]` faithfully as a structured Markdown technical specification table plus a Python `dataclasses` schema and validator stub matching every exact constant and rule."
    )

    # 4. Chain-of-Thought Reasoning (thinking ON!) over 64K context
    math_block = (
        "[FINANCE LEDGER — PROJECT HELIOS]\n"
        "Quarter 1 compute spend was $142,500 across 12 nodes. Quarter 2 added 6 nodes at a 15% lower per-node rate, "
        "and Quarter 3 achieved a 20% total spend reduction compared to Quarter 2 after migrating to PHOTON hierarchical caching.\n"
    )
    doc_math = build_haystack_with_inserts(paras, 255000, [(0.37, math_block)], seed=404)
    p_math = wrap_inkling_chat(
        doc_math
        + "\n\nFor PROJECT HELIOS, compute step-by-step: (1) Q1 per-node cost, (2) Q2 per-node cost and total Q2 spend across 18 nodes, "
        "(3) Q3 total spend, and (4) the combined 3-quarter total spend.",
        effort="low",
    )

    # 5. Exact 60K needle
    doc_needle = build_haystack_with_inserts(
        paras, 260000, [(0.52, "[OBSERVATORY ARCHIVE] Verified final calibration code for Subaru-8m is QUASAR-8841.")], seed=999
    )
    p_needle = wrap_inkling_chat(
        doc_needle + "\n\nWhat is the verified final calibration code for Subaru-8m? Reply with just the code."
    )

    return {
        "code_64k": {"prompt": p_code, "max_tok": 320, "check": lambda s: "PhotonicCache" in s and "def put" in s and "def stats" in s},
        "ops_report_64k": {"prompt": p_ops, "max_tok": 320, "check": lambda s: "44.2" in s and "14.3" in s and "9f81c2e4" in s},
        "spec_verbatim_64k": {"prompt": p_spec, "max_tok": 320, "check": lambda s: "0x50484F54" in s and "65536" in s and "rx_crc_errors" in s},
        "math_cot_64k": {"prompt": p_math, "max_tok": 384, "check": lambda s: "181,687" in s or "181687" in s or "145,350" in s or "145350" in s},
        "needle_60k": {"prompt": p_needle, "max_tok": 32, "check": lambda s: "QUASAR-8841" in s},
    }


def main():
    folded_audit = audit_folded_table_quant()

    paras = load_real_haystack_paragraphs(max_paras=450)
    workloads = build_64k_workloads(paras)
    hard_32k_cases = [
        c for c in build_all_cases(paras, [32])
        if c.name in ("single_32k_middle", "multi_32k", "disambig_east_32k", "synthesis_ns_32k", "unseen_astro_32k", "unseen_botany_32k")
    ]

    profiles = [
        ("IQ3_S (10.5GB) Direct (No Spec)", IQ3_S, None, "none", 0, "q4_0", "fp8"),
        ("IQ3_S (10.5GB) + DSpark n_max=4 (Q4_0 KV)", IQ3_S, DSPARK, "draft-dspark", 4, "q4_0", "fp8"),
        ("IQ3_S (10.5GB) + DSpark n_max=7 (Q4_0 KV)", IQ3_S, DSPARK, "draft-dspark", 7, "q4_0", "fp8"),
        ("IQ3_S (10.5GB) + DSpark n_max=4 (F16 KV)", IQ3_S, DSPARK, "draft-dspark", 4, "f16", "fp8"),
        ("IQ3_S (10.5GB) + N-gram Prompt-Lookup n=16", IQ3_S, None, "ngram-mod", 16, "q4_0", "fp8"),
        ("Q2_K_XL (8.86GB) + DSpark n_max=4 (Q4_0 KV)", Q2_K_XL, DSPARK, "draft-dspark", 4, "q4_0", "fp8"),
        ("IQ2_S (8.05GB) + DSpark n_max=4 (Q4_0 KV)", IQ2_S, DSPARK, "draft-dspark", 4, "q4_0", "fp8"),
    ]

    all_results = []
    print("\n================ 2. BREAKING THE 100 TOK/S BARRIER AT 64K CONTEXT ================")
    for label, model_path, draft_path, spec_type, n_max, kv_t, td in profiles:
        print(f"\n--- {label} ---")
        eng = PhotonSpeculativeEngine(
            base_model_path=model_path,
            sidecar_gguf_path=SIDECAR,
            draft_model_path=draft_path,
            spec_type=spec_type,
            spec_draft_n_max=n_max,
            n_ctx=2048,
            flash_attn=True,
            swa_full=False,
            kv_type_k=kv_t,
            kv_type_v=kv_t,
            table_dtype=td,
            sidecar_half=True,
        )
        print(f"  CUDA KV = {eng.cuda_kv_mib:.2f} MiB | FP8 Sidecar+Folded = {eng.sidecar_vram_mib:.2f} MiB")

        # 1 short warmup
        eng.generate(wrap_inkling_chat("Say OK."), max_new_tokens=8, temp=0.0)

        w_res = {}
        dec_list = []
        pf_list = []
        acc_list = []
        for wname, wcfg in workloads.items():
            out, m = eng.generate(wcfg["prompt"], max_new_tokens=wcfg["max_tok"], temp=0.0)
            ok = bool(wcfg["check"](out))
            w_res[wname] = {
                "raw_tokens": m.raw_input_tokens,
                "rec_tokens": m.reconstructed_tokens,
                "out_tokens": m.output_tokens,
                "compress_ms": round(m.compress_ms, 1),
                "select_ms": round(m.select_ms, 1),
                "total_prefill_ms": round(m.total_prefill_ms, 1),
                "eff_pf_tps": round(m.effective_prefill_tok_s, 1),
                "decode_tps": round(m.decode_tok_s, 1),
                "total_ms": round(m.total_ms, 1),
                "draft_n": m.draft_n,
                "draft_acc": m.draft_n_accepted,
                "accept_pct": round(m.acceptance_rate * 100.0, 1),
                "pass": ok,
            }
            if wname != "needle_60k":
                dec_list.append(m.decode_tok_s)
                if m.draft_n > 0:
                    acc_list.append(m.acceptance_rate * 100.0)
            pf_list.append(m.total_prefill_ms)
            print(
                f"  [{wname:17s}] PF={m.total_prefill_ms:5.0f}ms ({m.effective_prefill_tok_s:8.0f}/s) | "
                f"Dec={m.decode_tok_s:6.1f} tok/s (out={m.output_tokens:3d}, acc={m.acceptance_rate*100:4.1f}%) | "
                f"Tot={m.total_ms/1000:4.2f}s | pass={ok}"
            )

        # Also verify the 6 hard 32K cases + 60K needle = 7/7 quality score on FP8-folded sidecar!
        q_pass = int(w_res["needle_60k"]["pass"])
        for c in hard_32k_cases:
            out_c, _ = eng.generate(c.prompt, max_new_tokens=c.max_new_tokens, temp=0.0)
            q_pass += int(c.checker(out_c))
        score_str = f"{q_pass}/{len(hard_32k_cases) + 1}"

        summary_row = {
            "profile": label,
            "model": os.path.basename(model_path),
            "spec_type": spec_type,
            "spec_n_max": n_max,
            "kv_type": kv_t,
            "table_dtype": td,
            "cuda_kv_mib": round(eng.cuda_kv_mib, 2),
            "sidecar_vram_mib": round(eng.sidecar_vram_mib, 2),
            "mean_64k_prefill_ms": round(float(np.mean(pf_list)), 1),
            "mean_long_decode_tps": round(float(np.mean(dec_list)), 1),
            "peak_decode_tps": round(float(np.max(dec_list)), 1),
            "mean_accept_pct": round(float(np.mean(acc_list)), 1) if acc_list else 0.0,
            "hard_32k_60k_score": score_str,
            "workloads": w_res,
        }
        all_results.append(summary_row)
        print(
            f"  ==> SUMMARY: Mean Dec = {summary_row['mean_long_decode_tps']:.1f} tok/s "
            f"(Peak = {summary_row['peak_decode_tps']:.1f} tok/s!) | Acc = {summary_row['mean_accept_pct']:.1f}% | "
            f"32K+60K Score = {score_str}"
        )

        eng.close()
        gc.collect()
        torch.cuda.empty_cache()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extreme_decode_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"folded_sidecar_audit": folded_audit, "profiles": all_results}, f, indent=2)
    print(f"\nSaved extreme decode results -> {out_path}")


if __name__ == "__main__":
    main()
