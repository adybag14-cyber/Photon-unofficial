"""Solving Holistic Summarization & Global Dispersed Aggregation via PHOTON Stratified L2 Map-Reduce!

Evaluates Head-to-Head (Vanilla 1-Hop Sparse PHOTON vs. Stratified L2 Map-Reduce PHOTON, both strictly inside
a fixed bounded n_ctx=2048 Q8_0 KV window = 161.5 MiB per slot!):
  1. Exact Original `summarize_shipment` Suite (4K, 16K, 32K) — cross-lingual Japanese query over scattered
     English CONFIRMED updates (medical supplies, bicycle, clinic) + cancelled DRAFT distractor (jewelry)!
     (v1 sparse = 0/3, v2 sparse = 2/3 -> Stratified L2 Map-Reduce aims for 3/3 = 100%!)
  2. 128K Dispersed Global 8-Depot Audit & Counting Benchmark — 8 distinct regional depots planted uniformly
     across 128,000 tokens (10%..91% depth), requiring complete extraction + exact sum of all 8 shipment
     counts (total = 1,248) and total cost ($624,000), where 1-hop sparse top-K misses distant depots!
"""

from __future__ import annotations

import gc
import json
import os
import sys
from typing import Dict, List

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmarks.bench_extreme_decode import DSPARK, IQ3_S, SIDECAR
from benchmarks.bench_quality import (
    build_haystack_with_inserts,
    load_real_haystack_paragraphs,
    wrap_inkling_chat,
)
from photon.speculative import PhotonSpeculativeEngine


def build_summarize_shipment_cases(paras: List[str]) -> List[Dict]:
    cases = []
    for scale_k in (4, 16, 32):
        target_chars = int(scale_k * 1000 * 4.1)
        doc_sum = build_haystack_with_inserts(
            paras,
            target_chars,
            [
                (0.15, "[SHIPMENT MEMO - DRAFT]\nStatus: DRAFT (cancelled)\nCargo: jewelry\nCourier: truck\nDestination: harbor"),
                (0.38, "[SHIPMENT UPDATE - CONFIRMED]\nStatus: CONFIRMED\nCargo: medical supplies"),
                (0.62, "[SHIPMENT UPDATE - CONFIRMED]\nStatus: CONFIRMED\nCourier: bicycle"),
                (0.84, "[SHIPMENT UPDATE - CONFIRMED]\nStatus: CONFIRMED\nDestination: clinic"),
            ],
            seed=400 + scale_k,
        )
        q_sum = (
            f"{doc_sum}\n\n"
            "下書きを無視して、確定した積荷・配送手段・届け先の3点だけを簡潔に箇条書きで要約してください。"
        )
        cases.append({
            "name": f"summarize_shipment_{scale_k}k",
            "scale_k": scale_k,
            "prompt": wrap_inkling_chat(q_sum),
            "n_strata": 4 if scale_k == 4 else (12 if scale_k == 16 else 12),
            "check": lambda out: (
                ("medical" in out.lower() or "医療" in out)
                and ("bicycle" in out.lower() or "自転車" in out)
                and ("clinic" in out.lower() or "診療所" in out or "クリニック" in out)
                and ("jewelry" not in out.lower() and "宝飾" not in out)
            ),
        })
    return cases


def build_global_128k_aggregation(paras: List[str]) -> Dict:
    depots = [
        (0.08, "DEPOT-NORTH-1", 110, 55000),
        (0.20, "DEPOT-EAST-2", 145, 72500),
        (0.32, "DEPOT-SOUTH-3", 180, 90000),
        (0.44, "DEPOT-WEST-4", 125, 62500),
        (0.56, "DEPOT-ALPINE-5", 160, 80000),
        (0.68, "DEPOT-COAST-6", 190, 95000),
        (0.80, "DEPOT-DELTA-7", 138, 69000),
        (0.92, "DEPOT-POLAR-8", 200, 100000),
    ]
    # Exact ground truth: sum(units) = 1248, sum(usd) = $624,000, count = 8 depots
    inserts = [
        (
            pos,
            f"[QUARTERLY DEPOT AUDIT — {name}]\n"
            f"Facility: {name}\nStatus: VERIFIED\nConfirmed Crates Shipped: {units}\nAudited Cost USD: ${cost:,}\n",
        )
        for pos, name, units, cost in depots
    ]
    # ~520,000 chars ~= 128K tokens
    doc = build_haystack_with_inserts(paras, 520000, inserts, seed=909)
    q = (
        f"{doc}\n\n"
        "Audit EVERY `[QUARTERLY DEPOT AUDIT]` record across the entire document. "
        "List each facility name with its Confirmed Crates Shipped and Audited Cost USD, then compute "
        "the exact total number of verified depots, the exact combined sum of Confirmed Crates Shipped, "
        "and the exact combined Audited Cost USD across all depots."
    )
    depot_names = [d[1] for d in depots]

    def _check(out: str):
        found_depots = sum(1 for dn in depot_names if dn in out)
        has_units = ("1,248" in out) or ("1248" in out)
        has_cost = ("624,000" in out) or ("624000" in out)
        return found_depots == 8 and has_units and has_cost, found_depots, has_units, has_cost

    return {
        "name": "global_8depot_sum_128k",
        "prompt": wrap_inkling_chat(q),
        "n_strata": 8,
        "check_detail": _check,
    }


def main():
    paras = load_real_haystack_paragraphs(max_paras=450)
    ship_cases = build_summarize_shipment_cases(paras)
    agg_case = build_global_128k_aggregation(paras)

    print("\n================ STRATIFIED L2 MAP-REDUCE vs VANILLA 1-HOP PHOTON ================")
    # Use n_parallel=4 so Map strata run 4x concurrently on our single RTX 4090!
    eng = PhotonSpeculativeEngine(
        base_model_path=IQ3_S,
        sidecar_gguf_path=SIDECAR,
        draft_model_path=DSPARK,
        spec_type="draft-dspark",
        spec_draft_n_max=5,
        n_ctx=2048,
        n_parallel=4,
        flash_attn=True,
        swa_full=False,
        kv_type_k="q8_0",
        kv_type_v="q8_0",
        table_dtype="fp8",
        sidecar_half=True,
    )
    eng.generate(wrap_inkling_chat("Say OK."), max_new_tokens=8, temp=0.0)

    ship_results = []
    for c in ship_cases:
        # 1-Hop Sparse baseline
        txt1, m1 = eng.generate(c["prompt"], max_new_tokens=192, temp=0.0)
        ok1 = bool(c["check"](txt1))
        # Stratified L2 Map-Reduce (parallel 4 slots!)
        txt_mr, m_mr = eng.generate_stratified_mapreduce(
            c["prompt"],
            n_strata=c["n_strata"],
            stratum_budget=1300,
            map_max_tokens=120,
            reduce_max_tokens=220,
            temp=0.0,
            thinking_effort=0.0,
        )
        ok_mr = bool(c["check"](txt_mr))
        row = {
            "name": c["name"],
            "raw_tokens": m_mr.raw_input_tokens,
            "sparse_1hop_pass": ok1,
            "sparse_1hop_ms": round(m1.total_ms, 1),
            "mapreduce_pass": ok_mr,
            "mapreduce_ms": round(m_mr.total_ms, 1),
            "mapreduce_strata": c["n_strata"],
            "mapreduce_out_preview": txt_mr.strip()[:260],
        }
        ship_results.append(row)
        print(
            f"  [{c['name']:24s}] Raw={m_mr.raw_input_tokens:6d} | "
            f"1-Hop={str(ok1):5s} ({m1.total_ms/1000:.2f}s) | "
            f"Stratified-MR={str(ok_mr):5s} ({m_mr.total_ms/1000:.2f}s)"
        )
        if not ok_mr:
            print(f"    MR output: {txt_mr.strip()[:300]}")

    # Now 128K Dispersed 8-Depot Global Aggregation & Counting!
    print("\n--- 128K Global 8-Depot Dispersed Audit & Summation ---")
    t1_agg, m1_agg = eng.generate(agg_case["prompt"], max_new_tokens=320, temp=0.0)
    ok1_a, d1_a, u1_a, c1_a = agg_case["check_detail"](t1_agg)

    tmr_agg, mmr_agg = eng.generate_stratified_mapreduce(
        agg_case["prompt"],
        n_strata=8,
        stratum_budget=1280,
        map_max_tokens=140,
        reduce_max_tokens=420,
        temp=0.0,
        thinking_effort=0.25,
    )
    okmr_a, dmr_a, umr_a, cmr_a = agg_case["check_detail"](tmr_agg)

    agg_result = {
        "name": agg_case["name"],
        "raw_tokens": mmr_agg.raw_input_tokens,
        "sparse_1hop": {
            "pass": ok1_a,
            "depots_found": d1_a,
            "sum_units_ok": u1_a,
            "sum_cost_ok": c1_a,
            "total_ms": round(m1_agg.total_ms, 1),
        },
        "stratified_mapreduce": {
            "pass": okmr_a,
            "depots_found": dmr_a,
            "sum_units_ok": umr_a,
            "sum_cost_ok": cmr_a,
            "total_ms": round(mmr_agg.total_ms, 1),
            "out_preview": tmr_agg.strip()[:400],
        },
    }
    print(
        f"  [128K 8-Depot Sum] Raw={mmr_agg.raw_input_tokens:,} | "
        f"1-Hop: depots={d1_a}/8 units={u1_a} cost={c1_a} pass={ok1_a} ({m1_agg.total_ms/1000:.2f}s) | "
        f"Stratified-MR: depots={dmr_a}/8 units={umr_a} cost={cmr_a} pass={okmr_a} ({mmr_agg.total_ms/1000:.2f}s)"
    )
    if not okmr_a:
        print(f"    MR output:\n{tmr_agg.strip()[:600]}")

    eng.close()
    gc.collect()
    torch.cuda.empty_cache()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "global_mapreduce_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "summarize_shipment": ship_results,
                "summarize_1hop_score": f"{sum(r['sparse_1hop_pass'] for r in ship_results)}/{len(ship_results)}",
                "summarize_mr_score": f"{sum(r['mapreduce_pass'] for r in ship_results)}/{len(ship_results)}",
                "global_128k_aggregation": agg_result,
            },
            f,
            indent=2,
        )
    print(f"\nSaved Stratified L2 Map-Reduce results -> {out_path}")


if __name__ == "__main__":
    main()
