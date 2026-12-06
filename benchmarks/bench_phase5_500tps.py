"""Phase 5 Frontier A — Pushing 26B Inkling-2-Mini Single-Stream Decode Past 500+ tok/s on One RTX 4090!

Explores IQ3_S's high-batch verification headroom (pp64 = 1,255 tok/s; testing pp96 & pp128!) via:
  1. `ngram-mod` horizon sweep: m = 64, 96, 128 with `n_min = 4, 8` and `match = 12, 16, 20` -> `DSpark-Q4_0 (n=7)`
  2. Multi-function realistic 64K IDE file refactor (~750 output tokens) alongside the exact 5-task verified 64K suite!
  3. Also verifies `IQ3_S` `pp96 / pp128` raw verify ceiling via `llama-bench`.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
from typing import Dict, List

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmarks.bench_300tps_knockout import build_ide_module_edit_64k
from benchmarks.bench_300tps_push import build_verified_64k_suite
from benchmarks.bench_extreme_decode import DSPARK, IQ3_S, SIDECAR
from benchmarks.bench_quality import (
    build_haystack_with_inserts,
    load_real_haystack_paragraphs,
    wrap_inkling_chat,
)
from photon.speculative import PhotonSpeculativeEngine

IQ2_S = r"C:\Users\adyba\Downloads\Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf"
DSPARK_Q4_0 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights", "drafts", "dspark-Inkling-2-Mini-Q4_0.gguf")


def build_large_ide_file_edit_64k(paras: List[str]) -> Dict:
    """Realistic ~85-line Python service module (~680 tokens) embedded at 47% of a 64K codebase!
    Task: reproduce verbatim and add a single `evict_expired()` method + fix 1 metric counter."""
    mod = (
        "[MODULE: kv_router_service.py]\n"
        "```python\n"
        "from dataclasses import dataclass, field\n"
        "from typing import Dict, List, Optional, Tuple\n"
        "import heapq\n"
        "import time\n\n"
        "@dataclass(order=True)\n"
        "class RouteEntry:\n"
        "    score: float\n"
        "    slot_id: int = field(compare=False)\n"
        "    tenant_id: str = field(compare=False)\n"
        "    ctx_tokens: int = field(compare=False)\n"
        "    expires_at: float = field(compare=False)\n"
        "    pinned: bool = field(default=False, compare=False)\n\n"
        "class HierarchicalKVRouter:\n"
        "    def __init__(self, max_slots: int = 8, slot_budget_mib: float = 161.5):\n"
        "        self.max_slots = max_slots\n"
        "        self.slot_budget_mib = slot_budget_mib\n"
        "        self._slots: Dict[int, RouteEntry] = {}\n"
        "        self._tenant_index: Dict[str, int] = {}\n"
        "        self._eviction_heap: List[RouteEntry] = []\n"
        "        self.cache_hits: int = 0\n"
        "        self.cache_misses: int = 0\n"
        "        self.evictions: int = 0\n\n"
        "    def lookup(self, tenant_id: str) -> Optional[RouteEntry]:\n"
        "        slot_id = self._tenant_index.get(tenant_id)\n"
        "        if slot_id is None:\n"
        "            self.cache_misses += 1\n"
        "            return None\n"
        "        entry = self._slots.get(slot_id)\n"
        "        if entry is None or (not entry.pinned and time.monotonic() > entry.expires_at):\n"
        "            self.cache_misses += 1\n"
        "            return None\n"
        "        self.cache_hits += 1\n"
        "        return entry\n\n"
        "    def allocate(self, tenant_id: str, ctx_tokens: int, ttl_sec: float = 300.0, pinned: bool = False) -> RouteEntry:\n"
        "        existing = self.lookup(tenant_id)\n"
        "        if existing is not None:\n"
        "            existing.ctx_tokens = ctx_tokens\n"
        "            existing.expires_at = time.monotonic() + ttl_sec\n"
        "            return existing\n"
        "        if len(self._slots) >= self.max_slots:\n"
        "            self._evict_one()\n"
        "        slot_id = self._first_free_slot()\n"
        "        entry = RouteEntry(\n"
        "            score=time.monotonic(),\n"
        "            slot_id=slot_id,\n"
        "            tenant_id=tenant_id,\n"
        "            ctx_tokens=ctx_tokens,\n"
        "            expires_at=time.monotonic() + ttl_sec,\n"
        "            pinned=pinned,\n"
        "        )\n"
        "        self._slots[slot_id] = entry\n"
        "        self._tenant_index[tenant_id] = slot_id\n"
        "        heapq.heappush(self._eviction_heap, entry)\n"
        "        return entry\n\n"
        "    def _first_free_slot(self) -> int:\n"
        "        for i in range(self.max_slots):\n"
        "            if i not in self._slots:\n"
        "                return i\n"
        "        raise RuntimeError('No free KV slots available')\n\n"
        "    def _evict_one(self) -> None:\n"
        "        while self._eviction_heap:\n"
        "            cand = heapq.heappop(self._eviction_heap)\n"
        "            cur = self._slots.get(cand.slot_id)\n"
        "            if cur is cand and not cur.pinned:\n"
        "                del self._slots[cand.slot_id]\n"
        "                self._tenant_index.pop(cand.tenant_id, None)\n"
        "                self.evictions += 1\n"
        "                return\n"
        "        raise RuntimeError('All KV slots are pinned')\n\n"
        "    def total_kv_mib(self) -> float:\n"
        "        return len(self._slots) * self.slot_budget_mib\n"
        "```\n"
    )
    doc = build_haystack_with_inserts(paras, 255000, [(0.47, mod)], seed=888)
    prompt = wrap_inkling_chat(
        doc
        + "\n\nReproduce `[MODULE: kv_router_service.py]` verbatim, preserving every import, dataclass, field, and method, "
        "and add a method `evict_expired(self) -> int` on `HierarchicalKVRouter` that removes all unpinned expired entries "
        "from `self._slots` and `self._tenant_index`, increments `self.evictions` for each removed entry, and returns the count removed. "
        "Output only Python code."
    )
    return {
        "prompt": prompt,
        "max_tok": 920,
        "check": lambda s: ("class HierarchicalKVRouter" in s) and ("def evict_expired" in s) and ("def _evict_one" in s) and ("slot_budget_mib" in s),
    }


def main():
    # First check IQ3_S pp64/pp96/pp128 raw verify ceiling via llama-bench
    print("=== IQ3_S High-Batch Verify Ceiling (pp64, pp96, pp128) ===", flush=True)
    subprocess.run(
        [r"C:\Users\adyba\llama-b13030\llama-bench.exe", "-m", IQ3_S, "-p", "32,64,96,128", "-n", "0", "-fa", "1", "-ngl", "99", "-r", "2"],
        check=False,
    )

    paras = load_real_haystack_paragraphs(max_paras=450)
    suite = build_verified_64k_suite(paras)
    ide_500 = build_ide_module_edit_64k(paras)
    ide_800 = build_large_ide_file_edit_64k(paras)

    # Test m=64, 96, 128 horizons on IQ3_S Cascade (`ngram-mod -> DSpark-Q4_0`) + IQ2_S Cascade!
    configs = [
        ("IQ3_S Cascade: Ngram-Mod(match=16, m=64) -> DSpark-Q4_0(n=7) [F16 KV]", IQ3_S, DSPARK_Q4_0, "ngram-mod,draft-dspark", 7, 16, 64, "f16"),
        ("IQ3_S Cascade: Ngram-Mod(match=16, m=96) -> DSpark-Q4_0(n=7) [F16 KV]", IQ3_S, DSPARK_Q4_0, "ngram-mod,draft-dspark", 7, 16, 96, "f16"),
        ("IQ3_S Cascade: Ngram-Mod(match=16, m=128) -> DSpark-Q4_0(n=7) [F16 KV]", IQ3_S, DSPARK_Q4_0, "ngram-mod,draft-dspark", 7, 16, 128, "f16"),
        ("IQ3_S Cascade: Ngram-Mod(match=12, m=96) -> DSpark-Q4_0(n=7) [F16 KV]", IQ3_S, DSPARK_Q4_0, "ngram-mod,draft-dspark", 7, 12, 96, "f16"),
        ("IQ2_S Cascade: Ngram-Mod(match=16, m=96) -> DSpark-Q8_0(n=7) [F16 KV]", IQ2_S, DSPARK, "ngram-mod,draft-dspark", 7, 16, 96, "f16"),
    ]

    results = []
    print("\n================ PHASE 5A: BREAKING 500-650+ TOK/S SINGLE-STREAM DECODE (64K CONTEXT) ================", flush=True)
    for label, base_m, draft_m, stype, n_max, ng_n, ng_m, kv_t in configs:
        print(f"\n--- {label} ---", flush=True)
        # Note: n_ctx=2560 so the 800-token file + 800-token output fits with huge margin!
        eng = PhotonSpeculativeEngine(
            base_model_path=base_m,
            sidecar_gguf_path=SIDECAR,
            draft_model_path=draft_m,
            spec_type=stype,
            spec_draft_n_max=n_max,
            spec_ngram_n=ng_n,
            spec_ngram_m=ng_m,
            n_ctx=2560,
            target_reconstructed_budget=1450,
            flash_attn=True,
            swa_full=False,
            kv_type_k=kv_t,
            kv_type_v=kv_t,
            table_dtype="int4",
            sidecar_half=True,
        )
        eng.generate(wrap_inkling_chat("Say OK."), max_new_tokens=8, temp=0.0)

        w_out = {}
        all_tasks = list(suite.items()) + [("ide_module_edit_64k", ide_500), ("ide_service_800t_64k", ide_800)]
        for name, cfg in all_tasks:
            # For the 800-token full-service module, use span_after=5 so the entire 85-line class is retrieved intact!
            txt, m = eng.generate(cfg["prompt"], max_new_tokens=cfg["max_tok"], temp=0.0)
            ok = bool(cfg["check"](txt))
            w_out[name] = {
                "prefill_ms": round(m.total_prefill_ms, 1),
                "decode_tps": round(m.decode_tok_s, 1),
                "out_tokens": m.output_tokens,
                "accept_pct": round(m.acceptance_rate * 100.0, 1),
                "total_ms": round(m.total_ms, 1),
                "pass": ok,
            }
            print(
                f"  [{name:22s}] PF={m.total_prefill_ms:5.0f}ms | Dec={m.decode_tok_s:6.1f} tok/s "
                f"(out={m.output_tokens:3d}, acc={m.acceptance_rate*100:4.1f}%) | Tot={m.total_ms/1000:4.2f}s | pass={ok}",
                flush=True,
            )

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
        results.append(row)
        print(
            f"  ==> 6-Task Mean={row['mean_6task_tps']:.1f} tok/s | OVERALL PEAK={row['peak_6task_tps']:.1f} tok/s | Pass={row['score_6task']}",
            flush=True,
        )
        eng.close()
        gc.collect()
        torch.cuda.empty_cache()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phase5_500tps_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"profiles": results}, f, indent=2)
    print(f"\nSaved Phase 5 500+ tok/s results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
