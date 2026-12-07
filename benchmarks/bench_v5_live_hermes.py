"""PHOTON v5 Hyper-ZeroMat Live OpenAI/Hermes End-to-End Agentic & Coding Verification Suite.

Tests the live PHOTON v5 Hyper-ZeroMat server at http://127.0.0.1:8088/v1/chat/completions across:
  1. /health & /v1/models contract check (engine="PHOTON v5 Hyper-ZeroMat", ZeroMat-FP8 + DSpark7 + SpecPatch2, n_ctx=65536)
  2. Live SSE Surgical TypeScript Edit (3,037 tok, effort=0, temp=0.0) -> Target: 2,000-2,850+ tok/s LIVE OVER SSE!
  3. Live SSE Multi-Location 6-Edit TypeScript Refactor (3,078 tok, effort=0, temp=0.0) -> Target: 2,000-2,850+ tok/s LIVE OVER SSE!
  4. Live SSE Real Hermes Dual-Phase Agentic Coding (RAW read_file -> temp=1.0 Think -> ~10ms KV resume -> write_file tool call!)
  5. Live SSE Turn-2 Hermes Follow-Up Edit (KV-cached prefill + effort=0 native write_file -> Target: 1,500-2,700+ tok/s!)
  6. Live 105K-Token Multi-Turn Agentic Session (PHOTON Epoch Compaction -> Zero Amnesia + Epoch Append KV Hit + fast write_file!)
  7. Live Pure Novel From-Scratch Coding (100% Honest Neural DSpark-7 Floor with Zero Prompt Overlap!)
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from typing import Any, Dict, List

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(ROOT_DIR, "benchmarks")
sys.path.insert(0, BENCH_DIR)

from bench_v4_800tps_lab import PY_SERVICE_FILE, TS_STOREFRONT_FILE
from bench_v4_hyper_cascade import READ_WRITE_TOOLS

BASE_URL = "http://127.0.0.1:8088"
MODEL_ID = "photon-v5-zeromat-inkling-2-mini-iq3s"


def wait_server_ready(timeout_s: float = 90.0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=5) as r:
                data = json.loads(r.read().decode("utf-8"))
                if data.get("status") == "ok":
                    return data
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("PHOTON v5 server on :8088 did not become healthy in time")


def stream_chat(payload: Dict[str, Any], timeout: float = 180.0) -> Dict[str, Any]:
    body = json.dumps({**payload, "stream": True}).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft_ms = None
    reasoning_parts: List[str] = []
    content_parts: List[str] = []
    tool_calls_map: Dict[int, Dict[str, Any]] = {}
    metrics: Dict[str, Any] = {}
    finish_reason = None
    chunks = 0

    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw_line in r:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            ds = line[5:].strip()
            if ds == "[DONE]":
                break
            ev = json.loads(ds)
            chunks += 1
            if "photon_metrics" in ev:
                metrics = ev["photon_metrics"]
            ch = (ev.get("choices") or [{}])[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            if delta.get("reasoning_content"):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                reasoning_parts.append(str(delta["reasoning_content"]))
            if delta.get("content"):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                content_parts.append(str(delta["content"]))
            for tc in delta.get("tool_calls") or []:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                idx = int(tc.get("index", 0))
                tool_calls_map[idx] = tc

    wall_ms = (time.perf_counter() - t0) * 1000.0
    tool_calls = [tool_calls_map[k] for k in sorted(tool_calls_map.keys())]
    return {
        "reasoning": "".join(reasoning_parts),
        "content": "".join(content_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "metrics": metrics,
        "chunks": chunks,
        "ttft_ms": round(ttft_ms or wall_ms, 1),
        "wall_ms": round(wall_ms, 1),
    }


def main() -> None:
    health = wait_server_ready()
    print("=== 1. /health CONTRACT CHECK ===", flush=True)
    print(json.dumps(health, indent=2), flush=True)
    assert health.get("speculative_active") is True, "Speculation must be active!"
    assert health.get("engine") == "PHOTON v5 Hyper-ZeroMat", f"Unexpected engine: {health.get('engine')}"

    report: Dict[str, Any] = {"health": health, "tests": {}}

    # --- Test 2: Live SSE Surgical TypeScript Edit (3,037 tok, effort=0, temp=0.0) ---
    print("\n=== 2. LIVE SSE SURGICAL TYPESCRIPT EDIT (3,037 tok, effort=0, temp=0.0) ===", flush=True)
    r2 = stream_chat({
        "model": MODEL_ID,
        "temperature": 0.0,
        "thinking_effort": 0.0,
        "seed": 42,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Update this TypeScript React storefront module with two surgical changes while keeping ALL products, types, and functions verbatim:\n"
                    "1. Change `freeShipThreshold = 200` to `freeShipThreshold = 175` in `computeCartSummary`.\n"
                    "2. Add `currency: 'USD' as const` to the object returned by `computeCartSummary`.\n"
                    f"Output ONLY the complete updated TypeScript file inside one ```tsx code block and stop immediately:\n```tsx\n{TS_STOREFRONT_FILE}\n```"
                ),
            }
        ],
    })
    m2 = r2["metrics"]
    ok2 = all(s in r2["content"] for s in ["freeShipThreshold = 175", "currency", "useStorefrontState", "stride-kinetix-core-6"])
    report["tests"]["ts_edit_sse"] = {
        "decode_tps": m2.get("decode_tok_s"),
        "acc_pct": round((m2.get("acceptance_rate") or 0) * 100, 1),
        "out_tok": m2.get("output_tokens"),
        "ttft_ms": r2["ttft_ms"],
        "wall_ms": r2["wall_ms"],
        "sse_chunks": r2["chunks"],
        "pass": ok2,
    }
    print(json.dumps(report["tests"]["ts_edit_sse"], indent=2), flush=True)

    # --- Test 3: Live SSE Multi-Location 6-Edit TypeScript Refactor (3,078 tok, effort=0, temp=0.0) ---
    print("\n=== 3. LIVE SSE MULTI-LOCATION 6-EDIT REFACTOR (3,078 tok, effort=0, temp=0.0) ===", flush=True)
    r3m = stream_chat({
        "model": MODEL_ID,
        "temperature": 0.0,
        "thinking_effort": 0.0,
        "seed": 42,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Update this TypeScript React storefront module: add `inStock: boolean;` to `ShoeProduct`, add `inStock: true,` to all 6 products in `CATALOG_PRODUCTS`, and change `freeShipThreshold = 200` to `freeShipThreshold = 175`. Keep everything else verbatim.\n"
                    f"Output ONLY the complete updated TypeScript file inside one ```tsx code block and stop immediately:\n```tsx\n{TS_STOREFRONT_FILE}\n```"
                ),
            }
        ],
    })
    m3m = r3m["metrics"]
    ok3m = all(s in r3m["content"] for s in ["inStock: boolean", "inStock: true", "freeShipThreshold = 175", "useStorefrontState"])
    report["tests"]["ts_multiloc_6edits_sse"] = {
        "decode_tps": m3m.get("decode_tok_s"),
        "acc_pct": round((m3m.get("acceptance_rate") or 0) * 100, 1),
        "out_tok": m3m.get("output_tokens"),
        "ttft_ms": r3m["ttft_ms"],
        "wall_ms": r3m["wall_ms"],
        "sse_chunks": r3m["chunks"],
        "pass": ok3m,
    }
    print(json.dumps(report["tests"]["ts_multiloc_6edits_sse"], indent=2), flush=True)

    # --- Test 4: Real Hermes Dual-Phase Agentic Coding (RAW read_file -> temp=1.0 Think -> ~10ms KV resume -> write_file!) ---
    print("\n=== 4. LIVE SSE HERMES DUAL-PHASE (RAW read_file -> temp=1.0 Think -> ~10ms KV Resume -> write_file) ===", flush=True)
    hermes_msgs_t1 = [
        {"role": "system", "content": "You are Hermes, an expert autonomous coding agent. Use tools precisely."},
        {
            "role": "user",
            "content": (
                "Read `src/storefront.ts`, think briefly, then call `write_file` to save `src/storefront.ts` with "
                "`freeShipThreshold = 150` and `currency: 'USD'` added to the object returned by `computeCartSummary`. "
                "Keep every single product and hook verbatim."
            ),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_read_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"src/storefront.ts"}'}}],
        },
        {"role": "tool", "tool_call_id": "call_read_1", "name": "read_file", "content": TS_STOREFRONT_FILE},
    ]
    r4 = stream_chat({
        "model": MODEL_ID,
        "temperature": 1.0,
        "reasoning_effort": "medium",
        "seed": 42,
        "tools": READ_WRITE_TOOLS,
        "messages": hermes_msgs_t1,
    })
    m4 = r4["metrics"]
    tc4 = r4["tool_calls"]
    tc4_ok = False
    if tc4 and tc4[0]["function"]["name"] == "write_file":
        args4 = json.loads(tc4[0]["function"]["arguments"])
        c4 = str(args4.get("content", ""))
        tc4_ok = (
            args4.get("path") == "src/storefront.ts"
            and "freeShipThreshold = 150" in c4
            and "currency" in c4
            and "useStorefrontState" in c4
        )
    report["tests"]["hermes_dual_phase_write_file"] = {
        "combined_decode_tps": m4.get("decode_tok_s"),
        "dual_phase_active": m4.get("dual_phase_active", False),
        "phase1_think_tok": m4.get("phase1_think_tok"),
        "phase1_think_tps": m4.get("phase1_think_tps"),
        "phase2_resume_ms": m4.get("phase2_resume_ms"),
        "phase2_code_tok": m4.get("phase2_code_tok"),
        "phase2_code_tps": m4.get("phase2_code_tps"),
        "acc_pct": round((m4.get("acceptance_rate") or 0) * 100, 1),
        "reasoning_chars": len(r4["reasoning"]),
        "tool_calls_count": len(tc4),
        "finish_reason": r4["finish_reason"],
        "pass": tc4_ok,
    }
    print(json.dumps(report["tests"]["hermes_dual_phase_write_file"], indent=2), flush=True)

    # --- Test 5: Turn-2 Hermes Follow-Up Edit (KV-cached prefill + effort=0 native write_file!) ---
    print("\n=== 5. LIVE SSE HERMES TURN-2 FOLLOW-UP EDIT (KV-cached prefill + effort=0 write_file) ===", flush=True)
    if tc4_ok:
        hermes_msgs_t2 = list(hermes_msgs_t1) + [
            {"role": "assistant", "content": "", "tool_calls": tc4},
            {"role": "tool", "tool_call_id": tc4[0]["id"], "name": "write_file", "content": "Saved src/storefront.ts successfully."},
            {"role": "user", "content": "Great! Now also change `shipping = subtotal === 0 || subtotal >= freeShipThreshold ? 0 : 14` to `shipping = subtotal === 0 || subtotal >= freeShipThreshold ? 0 : 12` in `computeCartSummary` and save `src/storefront.ts` using `write_file`. Keep everything else verbatim."},
        ]
        r5 = stream_chat({
            "model": MODEL_ID,
            "temperature": 0.0,
            "thinking_effort": 0.0,
            "seed": 42,
            "tools": READ_WRITE_TOOLS,
            "messages": hermes_msgs_t2,
        })
        m5 = r5["metrics"]
        tc5 = r5["tool_calls"]
        tc5_ok = False
        if tc5 and tc5[0]["function"]["name"] == "write_file":
            args5 = json.loads(tc5[0]["function"]["arguments"])
            c5 = str(args5.get("content", ""))
            tc5_ok = ("? 0 : 12" in c5 or ": 12;" in c5) and "freeShipThreshold = 150" in c5 and "useStorefrontState" in c5
        report["tests"]["hermes_turn2_kv_cached_write_file"] = {
            "decode_tps": m5.get("decode_tok_s"),
            "acc_pct": round((m5.get("acceptance_rate") or 0) * 100, 1),
            "prefill_ms": m5.get("total_prefill_ms"),
            "out_tok": m5.get("output_tokens"),
            "tool_calls_count": len(tc5),
            "finish_reason": r5["finish_reason"],
            "pass": tc5_ok,
        }
        print(json.dumps(report["tests"]["hermes_turn2_kv_cached_write_file"], indent=2), flush=True)

    # --- Test 6: 105K-Token Multi-Turn Agentic Session (PHOTON Epoch Compaction + Zero Amnesia + Epoch KV Hit!) ---
    print("\n=== 6. LIVE 105K-TOKEN AGENT SESSION (PHOTON Epoch Compaction + Zero Amnesia + Epoch Append KV Hit) ===", flush=True)
    big_log = "\n".join(
        f"[2026-12-07 12:{i//60:02d}:{i%60:02d}] INFO worker-{i%16} processed telemetry shard_{i:04d} latency_ms={12.4 + (i%7)*0.3:.1f} status=200"
        for i in range(950)
    )
    long_msgs = [
        {"role": "system", "content": "You are Hermes, an autonomous engineering agent. Remember all earlier user requirements."},
        {"role": "user", "content": "Start working on project codename HYPERION-V5-2048. Inspect logs first, then we will update the telemetry gateway service."},
    ]
    for k in range(3):
        long_msgs.append({
            "role": "assistant", "content": "",
            "tool_calls": [{"id": f"call_log_{k}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"logs/shard_{k}.log"})}}],
        })
        long_msgs.append({"role": "tool", "tool_call_id": f"call_log_{k}", "name": "read_file", "content": big_log})
    long_msgs.append({"role": "user", "content": "What was the exact project codename I gave you at the start of this session? Reply with ONLY the codename."})

    r6a = stream_chat({
        "model": MODEL_ID,
        "temperature": 0.0,
        "thinking_effort": 0.0,
        "max_tokens": 256,
        "tools": READ_WRITE_TOOLS,
        "messages": long_msgs,
    })
    m6a = r6a["metrics"]
    ok6a = "HYPERION-V5-2048" in r6a["content"]

    long_base = list(long_msgs[:-1])
    long_base[1] = {
        "role": "user",
        "content": (
            "Start working on project codename HYPERION-V5-2048. Inspect logs, then when you receive `services/gateway.py` from `read_file`, "
            "immediately call `write_file` to save `services/gateway.py` with `max_batch_size: int = 1024` keeping everything else verbatim."
        ),
    }
    stream_chat({
        "model": MODEL_ID,
        "temperature": 0.0,
        "thinking_effort": 0.0,
        "max_tokens": 128,
        "tools": READ_WRITE_TOOLS,
        "messages": long_base,
    })
    long_append = long_base + [
        {
            "role": "assistant", "content": "",
            "tool_calls": [{"id": "call_read_py2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"services/gateway.py"}'}}],
        },
        {"role": "tool", "tool_call_id": "call_read_py2", "name": "read_file", "content": PY_SERVICE_FILE},
    ]
    r6_hit = stream_chat({
        "model": MODEL_ID,
        "temperature": 0.0,
        "thinking_effort": 0.0,
        "tools": READ_WRITE_TOOLS,
        "messages": long_append,
    })
    m6h = r6_hit["metrics"]
    tc6 = r6_hit["tool_calls"]
    ok6_tool = False
    if tc6 and tc6[0]["function"]["name"] == "write_file":
        a6 = json.loads(tc6[0]["function"]["arguments"])
        ok6_tool = "max_batch_size: int = 1024" in str(a6.get("content", "")) and "health_snapshot" in str(a6.get("content", ""))
    report["tests"]["long_105k_epoch_agent"] = {
        "raw_input_tokens_recall": m6a.get("raw_input_tokens"),
        "reconstructed_tokens_recall": m6a.get("reconstructed_tokens"),
        "zero_amnesia_recall_pass": ok6a,
        "epoch_hit_raw_tokens": m6h.get("raw_input_tokens"),
        "epoch_hit_reconstructed": m6h.get("reconstructed_tokens"),
        "epoch_hit_cache": m6h.get("cache_hit"),
        "epoch_hit_prefill_ms": m6h.get("total_prefill_ms"),
        "epoch_hit_eff_prefill_tps": m6h.get("effective_prefill_tok_s"),
        "epoch_hit_write_file_tps": m6h.get("decode_tok_s"),
        "epoch_hit_write_file_acc_pct": round((m6h.get("acceptance_rate") or 0) * 100, 1),
        "epoch_hit_write_file_pass": ok6_tool,
    }
    print(json.dumps(report["tests"]["long_105k_epoch_agent"], indent=2), flush=True)

    # --- Test 7: Pure Novel From-Scratch Coding (100% Honest Neural Floor) ---
    print("\n=== 7. LIVE SSE PURE NOVEL FROM-SCRATCH CODING (Zero Context Overlap — Honest Neural Floor) ===", flush=True)
    r7 = stream_chat({
        "model": MODEL_ID,
        "temperature": 0.0,
        "thinking_effort": 0.0,
        "max_tokens": 600,
        "seed": 42,
        "messages": [
            {"role": "user", "content": "Write a clean, well-typed TypeScript implementation of an A* pathfinder on a weighted 2D hex grid with a binary min-heap priority queue and path reconstruction. Output only the code."}
        ],
    })
    m7 = r7["metrics"]
    report["tests"]["novel_from_scratch_honest_floor"] = {
        "decode_tps": m7.get("decode_tok_s"),
        "acc_pct": round((m7.get("acceptance_rate") or 0) * 100, 1),
        "out_tok": m7.get("output_tokens"),
        "pass": ("class" in r7["content"] and "push" in r7["content"]),
    }
    print(json.dumps(report["tests"]["novel_from_scratch_honest_floor"], indent=2), flush=True)

    out_path = os.path.join(BENCH_DIR, "phase7_v5_live_hermes_e2e.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSAVED LIVE V5 HERMES E2E REPORT TO {out_path}", flush=True)


if __name__ == "__main__":
    main()
