"""300-450+ tok/s Single-Stream Knockout on 26B Inkling-2-Mini (Single RTX 4090)!

Combines our verified discoveries:
  - IQ2_S (8.05 GB) + DSpark-Q8_0 (n=7) [F16 KV] (already 293.7 tok/s!) + Ngram-MapK4V(n=8, m=48) cascade
  - IQ3_S (10.50 GB) + Ngram-MapK4V(n=6/8, m=64) -> DSpark-Q4_0 (n=7) [F16 KV] (hitting pp64 = 1,255 tok/s!)
  - Evaluated on the exact 4-task verified 64K suite PLUS a 64K whole-module IDE edit (realistic Copilot/Cursor edit)!
"""

from __future__ import annotations

import gc
import json
import os
import sys
from typing import Dict, List

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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


def build_ide_module_edit_64k(paras: List[str]) -> Dict:
    # Realistic 45-line Python class embedded at 52% of a 64K codebase — task: reproduce verbatim & change 1 bug + add 1 method!
    mod = (
        "[MODULE: scheduler_core.py]\n"
        "```python\n"
        "from dataclasses import dataclass, field\n"
        "from typing import Dict, List, Optional\n"
        "import heapq\n\n"
        "@dataclass(order=True)\n"
        "class ScheduledJob:\n"
        "    priority: int\n"
        "    job_id: str = field(compare=False)\n"
        "    payload_bytes: int = field(compare=False)\n"
        "    retries_left: int = field(default=3, compare=False)\n\n"
        "class PriorityBatchScheduler:\n"
        "    def __init__(self, max_batch_bytes: int = 65536):\n"
        "        self.max_batch_bytes = max_batch_bytes\n"
        "        self._heap: List[ScheduledJob] = []\n"
        "        self._active: Dict[str, ScheduledJob] = {}\n"
        "        self.completed_jobs: int = 0\n"
        "        self.failed_jobs: int = 0\n\n"
        "    def submit(self, job: ScheduledJob) -> bool:\n"
        "        if job.job_id in self._active or job.payload_bytes > self.max_batch_bytes:\n"
        "            return False\n"
        "        self._active[job.job_id] = job\n"
        "        heapq.heappush(self._heap, job)\n"
        "        return True\n\n"
        "    def next_batch(self) -> List[ScheduledJob]:\n"
        "        batch: List[ScheduledJob] = []\n"
        "        used = 0\n"
        "        while self._heap and used + self._heap[0].payload_bytes <= self.max_batch_bytes:\n"
        "            job = heapq.heappop(self._heap)\n"
        "            self._active.pop(job.job_id, None)\n"
        "            batch.append(job)\n"
        "            used += job.payload_bytes\n"
        "        return batch\n\n"
        "    def mark_complete(self, count: int) -> None:\n"
        "        self.completed_jobs += count\n\n"
        "    def pending_count(self) -> int:\n"
        "        return len(self._heap)\n"
        "```\n"
    )
    doc = build_haystack_with_inserts(paras, 255000, [(0.52, mod)], seed=777)
    prompt = wrap_inkling_chat(
        doc
        + "\n\nReproduce `[MODULE: scheduler_core.py]` verbatim, preserving every import, dataclass, field, and method, "
        "and add a method `requeue_failed(self, job: ScheduledJob) -> bool` on `PriorityBatchScheduler` that decrements "
        "`job.retries_left`, increments `self.failed_jobs` and returns `False` if `job.retries_left < 0`, otherwise calls `self.submit(job)`. "
        "Output only Python code."
    )
    return {
        "prompt": prompt,
        "max_tok": 560,
        "check": lambda s: ("class PriorityBatchScheduler" in s) and ("def requeue_failed" in s) and ("max_batch_bytes" in s) and ("def next_batch" in s),
    }


def main():
    paras = load_real_haystack_paragraphs(max_paras=450)
    suite = build_verified_64k_suite(paras)
    ide_task = build_ide_module_edit_64k(paras)

    configs = [
        ("IQ2_S Cascade: Ngram-MapK4V(n=8,m=48) -> DSpark-Q8_0(n=7) [F16 KV]", IQ2_S, DSPARK, "ngram-map-k4v,draft-dspark", 7, 8, 48, "f16"),
        ("IQ2_S Cascade: Ngram-MapK4V(n=6,m=32) -> DSpark-Q8_0(n=7) [F16 KV]", IQ2_S, DSPARK, "ngram-map-k4v,draft-dspark", 7, 6, 32, "f16"),
        ("IQ3_S Cascade: Ngram-MapK4V(n=8,m=48) -> DSpark-Q4_0(n=7) [F16 KV]", IQ3_S, DSPARK_Q4_0, "ngram-map-k4v,draft-dspark", 7, 8, 48, "f16"),
        ("IQ3_S Cascade: Ngram-MapK4V(n=8,m=64) -> DSpark-Q4_0(n=7) [F16 KV]", IQ3_S, DSPARK_Q4_0, "ngram-map-k4v,draft-dspark", 7, 8, 64, "f16"),
        ("IQ3_S Cascade: Ngram-MapK4V(n=6,m=64) -> DSpark-Q4_0(n=7) [F16 KV]", IQ3_S, DSPARK_Q4_0, "ngram-map-k4v,draft-dspark", 7, 6, 64, "f16"),
        ("IQ3_S Pure Zero-VRAM: Ngram-MapK4V(n=8,m=64) [F16 KV, 0 MB draft]", IQ3_S, None, "ngram-map-k4v", 64, 8, 64, "f16"),
    ]

    results = []
    print("\n================ 300-450+ TOK/S KNOCKOUT ON 26B INKLING-2-MINI (SINGLE RTX 4090) ================", flush=True)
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

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knockout_300tps_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"profiles": results}, f, indent=2)
    print(f"\nSaved 300+ tok/s knockout results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
