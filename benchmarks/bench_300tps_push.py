"""Pushing RTX 4090 Decode Past 250-350+ tok/s on 26B Inkling-2-Mini at 64K Context!

Explores the full Pareto frontier of:
  - KV precision x DSpark acceptance coupling: F16 KV (304 MiB) vs Q8_0 KV (161.5 MiB) vs Q4_0 KV (85.5 MiB)
  - Draft precision: dspark-Q8_0 (400 MB) vs dspark-BF16 (750 MB)
  - Draft horizon: n_max = 4, 5, 6, 7
  - Prompt-Lookup Speculation (zero draft VRAM!): ngram-simple / ngram-map-k4v (n_max=16, 24) over PHOTON's
    gap-bridged 1,324-token reconstructed window on real 64K code refactoring & structured editing!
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
from benchmarks.bench_extreme_decode import IQ3_S, DSPARK, SIDECAR
from benchmarks.bench_quality import (
    build_haystack_with_inserts,
    load_real_haystack_paragraphs,
    wrap_inkling_chat,
)
from photon.speculative import PhotonSpeculativeEngine

DSPARK_BF16 = r"C:\Users\adyba\Downloads\dspark-Inkling-2-Mini-BF16.gguf"


def build_verified_64k_suite(paras: List[str]) -> Dict[str, Dict]:
    # 1. 64K Code Refactoring (add put + stats to an existing class from a 64K codebase!)
    code_mod = (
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
    doc_code = build_haystack_with_inserts(paras, 255000, [(0.48, code_mod)], seed=101)
    p_code = wrap_inkling_chat(
        doc_code
        + "\n\nRewrite the complete `PhotonicCache` class from `[MODULE: cache_engine.py]` verbatim, preserving every existing method and field, "
        "and add `put(self, key: str, value, ttl_sec=None)` with LRU eviction plus `stats(self) -> dict` returning hits, misses, and size. Output only Python code."
    )

    # 2. 64K Verbatim Code Bug-Fix Edit (prime real-world IDE edit workload -> tests both DSpark & N-gram!)
    edit_mod = (
        "[MODULE: ring_buffer.py]\n"
        "```python\n"
        "class TelemetryRingBuffer:\n"
        "    def __init__(self, max_frames: int = 512):\n"
        "        self.max_frames = max_frames\n"
        "        self._buf = [None] * max_frames\n"
        "        self._head = 0\n"
        "        self._count = 0\n"
        "        self.dropped_frames = 0\n\n"
        "    def push(self, frame: bytes) -> None:\n"
        "        idx = (self._head + self._count) % self.max_frames\n"
        "        if self._count == self.max_frames:\n"
        "            self._buf[self._head] = frame\n"
        "            self._head = (self._head + 1) % self.max_frames\n"
        "            self.dropped_frames += 1\n"
        "        else:\n"
        "            self._buf[idx] = frame\n"
        "            self._count += 1\n\n"
        "    def pop(self):\n"
        "        if self._count == 0:\n"
        "            return None\n"
        "        frame = self._buf[self._head]\n"
        "        self._buf[self._head] = None\n"
        "        self._head = (self._head + 1) % self.max_frames\n"
        "        self._count -= 1\n"
        "        return frame\n"
        "```\n"
    )
    doc_edit = build_haystack_with_inserts(paras, 255000, [(0.57, edit_mod)], seed=505)
    p_edit = wrap_inkling_chat(
        doc_edit
        + "\n\nReproduce `TelemetryRingBuffer` from `[MODULE: ring_buffer.py]` verbatim and add a `clear(self) -> int` method that resets `_buf`, `_head`, and `_count` and returns the number of cleared frames. Output only Python code."
    )

    # 3. 64K Financial Chain-of-Thought Reasoning
    math_block = (
        "[FINANCE LEDGER — PROJECT HELIOS]\n"
        "Quarter 1 compute spend was $142,500 across 12 nodes. Quarter 2 added 6 nodes at a 15% lower per-node rate, "
        "and Quarter 3 achieved a 20% total spend reduction compared to Quarter 2 after migrating to PHOTON hierarchical caching.\n"
    )
    doc_math = build_haystack_with_inserts(paras, 255000, [(0.37, math_block)], seed=404)
    p_math = wrap_inkling_chat(
        doc_math
        + "\n\nFor PROJECT HELIOS, compute step-by-step: (1) Q1 per-node cost, (2) Q2 per-node cost and total Q2 spend across 18 nodes, "
        "(3) Q3 total spend, and (4) the combined 3-quarter total spend."
    )

    # 4. 64K Technical Spec -> Structured Table + Validator
    spec_block = (
        "[SPECIFICATION SECTION 4.2 — TELEMETRY PROTOCOL]\n"
        "Every telemetry frame transmitted over the Heliopause Optical Bus MUST include: "
        "(1) a 4-byte magic preamble `0x50484F54`, (2) a 2-byte big-endian sequence counter rolling over modulo 65536, "
        "(3) a 1-byte channel identifier in 0x00..0x3F where 0x00 is reserved for heartbeats, "
        "(4) a 2-byte payload length N <= 4096 bytes, (5) the N-byte CBOR payload, and (6) trailing CRC-32. "
        "Receivers MUST drop invalid frames, increment `rx_crc_errors`, and send NACK on channel 0x3F within 2.5 ms.\n"
    )
    doc_spec = build_haystack_with_inserts(paras, 255000, [(0.61, spec_block)], seed=303)
    p_spec = wrap_inkling_chat(
        doc_spec
        + "\n\nSummarize `[SPECIFICATION SECTION 4.2 — TELEMETRY PROTOCOL]` as a compact Markdown table and a concise Python dataclass `TelemetryFrame`."
    )

    return {
        "code_refactor_64k": {
            "prompt": p_code,
            "max_tok": 420,
            "check": lambda s: "class PhotonicCache" in s and "def put" in s and "def stats" in s,
        },
        "code_edit_64k": {
            "prompt": p_edit,
            "max_tok": 360,
            "check": lambda s: "class TelemetryRingBuffer" in s and "def clear" in s and "dropped_frames" in s,
        },
        "math_finance_64k": {
            "prompt": p_math,
            "max_tok": 256,
            "check": lambda s: ("181,687" in s or "181687" in s) and ("469,537" in s or "469537" in s),
        },
        "spec_table_64k": {
            "prompt": p_spec,
            "max_tok": 420,
            "check": lambda s: "0x50484F54" in s and "rx_crc_errors" in s and "TelemetryFrame" in s,
        },
    }


def main():
    paras = load_real_haystack_paragraphs(max_paras=450)
    suite = build_verified_64k_suite(paras)

    configs = [
        ("IQ3_S Direct (No Spec, Q8_0 KV)", None, "none", 0, "q8_0"),
        ("IQ3_S + DSpark-Q8_0 n=4 (Q8_0 KV, 161.5 MiB)", DSPARK, "draft-dspark", 4, "q8_0"),
        ("IQ3_S + DSpark-Q8_0 n=5 (Q8_0 KV, 161.5 MiB)", DSPARK, "draft-dspark", 5, "q8_0"),
        ("IQ3_S + DSpark-Q8_0 n=7 (Q8_0 KV, 161.5 MiB)", DSPARK, "draft-dspark", 7, "q8_0"),
        ("IQ3_S + DSpark-Q8_0 n=7 (F16 KV, 304.0 MiB)", DSPARK, "draft-dspark", 7, "f16"),
        ("IQ3_S + DSpark-BF16 n=7 (F16 KV, 304.0 MiB)", DSPARK_BF16, "draft-dspark", 7, "f16"),
        ("IQ3_S + Ngram-Simple n=16 (Q8_0 KV, 0MB draft)", None, "ngram-simple", 16, "q8_0"),
        ("IQ3_S + Ngram-MapK4V n=24 (Q8_0 KV, 0MB draft)", None, "ngram-map-k4v", 24, "q8_0"),
    ]

    results = []
    print("\n================ PUSHING 26B INKLING-2-MINI DECODE PAST 250-350+ TOK/S AT 64K CONTEXT ================")
    for label, draft, stype, n_max, kv_t in configs:
        print(f"\n--- {label} ---")
        eng = PhotonSpeculativeEngine(
            base_model_path=IQ3_S,
            sidecar_gguf_path=SIDECAR,
            draft_model_path=draft,
            spec_type=stype,
            spec_draft_n_max=n_max,
            n_ctx=2048,
            flash_attn=True,
            swa_full=False,
            kv_type_k=kv_t,
            kv_type_v=kv_t,
            table_dtype="fp8",
            sidecar_half=True,
        )
        # Warmup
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
                f"(out={m.output_tokens:3d}, acc={m.acceptance_rate*100:4.1f}%) | Tot={m.total_ms/1000:4.2f}s | pass={ok}"
            )

        row = {
            "config": label,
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
            f"PEAK={row['peak_decode_tps']:.1f} tok/s | Acc={row['mean_accept_pct']:.1f}% | Pass={row['suite_score']}"
        )
        eng.close()
        gc.collect()
        torch.cuda.empty_cache()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extreme_300tps_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"profiles": results}, f, indent=2)
    print(f"\nSaved 300 tok/s push results -> {out_path}")


if __name__ == "__main__":
    main()
