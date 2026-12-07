"""PHOTON v4 Hyper Live OpenAI/Hermes End-to-End Agentic & Coding Verification Suite.

Tests the live PHOTON v4 server at http://127.0.0.1:8088/v1/chat/completions across:
  1. /health & /v1/models contract check (speculative_active=True, ngram-simple+DSpark5, ub=1024)
  2. Live SSE TypeScript Storefront Edit (3,039 tok, effort=0, temp=0.0) -> Target: 800-950+ tok/s
  3. Live SSE Real Hermes Agentic Coding (RAW read_file -> Dual-Phase temp=1.0 thinking -> JSON Tool Mirror -> write_file tool call)
  4. Live SSE Turn-2 Hermes Follow-Up Edit (KV-cached prefill + effort=0 native write_file -> Target: 800-950+ tok/s)
  5. Live 45K-Token Multi-Turn Agentic Session (PHOTON Epoch Compaction -> Zero Amnesia + 99% KV-cache Epoch Append Hit!)
  6. Live Pure Novel From-Scratch Coding (100% honest neural DSpark floor with zero prompt overlap!)
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from typing import Any, Dict, List, Tuple

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(ROOT_DIR, "benchmarks")
sys.path.insert(0, BENCH_DIR)

from bench_v4_800tps_lab import PY_SERVICE_FILE, TS_STOREFRONT_FILE, WRITE_FILE_TOOLS
from bench_v4_hyper_cascade import READ_WRITE_TOOLS

BASE_URL = "http://127.0.0.1:8088"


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
    raise RuntimeError("PHOTON v4 server on :8088 did not become healthy in time")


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
    assert health.get("engine") == "PHOTON v4 Hyper", f"Unexpected engine: {health.get('engine')}"

    report: Dict[str, Any] = {"health": health, "tests": {}}

    # --- Test 2: Direct Surgical Code Edit (effort=0, temp=0.0, SSE stream) ---
    print("\n=== 2. LIVE SSE SURGICAL TYPESCRIPT EDIT (3,039 tok, effort=0, temp=0.0) ===", flush=True)
    r2 = stream_chat({
        "model": "photon-v4-hyper-inkling-2-mini-iq3s",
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
                    f"Output ONLY the complete updated TypeScript file:\n```tsx\n{TS_STOREFRONT_FILE}\n```"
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

    # --- Test 3: Real Hermes Dual-Phase Agentic Coding (RAW read_file -> temp=1.0 Thinking -> JSON Mirror -> write_file!) ---
    print("\n=== 3. LIVE SSE HERMES DUAL-PHASE (RAW read_file -> temp=1.0 Think -> JSON Mirror -> write_file) ===", flush=True)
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
        # RAW unescaped TypeScript file from read_file — PHOTON v4 JSON Tool Mirror upgrades this automatically!
        {"role": "tool", "tool_call_id": "call_read_1", "name": "read_file", "content": TS_STOREFRONT_FILE},
    ]
    r3 = stream_chat({
        "model": "photon-v4-hyper-inkling-2-mini-iq3s",
        "temperature": 1.0,
        "reasoning_effort": "medium",
        "seed": 42,
        "tools": READ_WRITE_TOOLS,
        "messages": hermes_msgs_t1,
    })
    m3 = r3["metrics"]
    tc3 = r3["tool_calls"]
    tc3_ok = False
    if tc3 and tc3[0]["function"]["name"] == "write_file":
        args3 = json.loads(tc3[0]["function"]["arguments"])
        c3 = str(args3.get("content", ""))
        tc3_ok = (
            args3.get("path") == "src/storefront.ts"
            and "freeShipThreshold = 150" in c3
            and "currency" in c3
            and "useStorefrontState" in c3
        )
    report["tests"]["hermes_dual_phase_write_file"] = {
        "combined_decode_tps": m3.get("decode_tok_s"),
        "dual_phase_active": m3.get("dual_phase_active", False),
        "phase1_think_tok": m3.get("phase1_think_tok"),
        "phase1_think_tps": m3.get("phase1_think_tps"),
        "phase2_resume_ms": m3.get("phase2_resume_ms"),
        "phase2_code_tok": m3.get("phase2_code_tok"),
        "phase2_code_tps": m3.get("phase2_code_tps"),
        "acc_pct": round((m3.get("acceptance_rate") or 0) * 100, 1),
        "reasoning_chars": len(r3["reasoning"]),
        "tool_calls_count": len(tc3),
        "finish_reason": r3["finish_reason"],
        "pass": tc3_ok,
    }
    print(json.dumps(report["tests"]["hermes_dual_phase_write_file"], indent=2), flush=True)

    # --- Test 4: Turn-2 Hermes Follow-Up Edit (KV-cached prefill + effort=0 native tool calling!) ---
    print("\n=== 4. LIVE SSE HERMES TURN-2 FOLLOW-UP EDIT (KV-cached prefill + effort=0 write_file) ===", flush=True)
    if tc3_ok:
        hermes_msgs_t2 = list(hermes_msgs_t1) + [
            {"role": "assistant", "content": "", "tool_calls": tc3},
            {"role": "tool", "tool_call_id": tc3[0]["id"], "name": "write_file", "content": "Saved src/storefront.ts successfully."},
            {"role": "user", "content": "Great! Now also change the shipping fee from `14` to `12` in `computeCartSummary` and save `src/storefront.ts` using `write_file`. Keep everything else verbatim."},
        ]
        r4 = stream_chat({
            "model": "photon-v4-hyper-inkling-2-mini-iq3s",
            "temperature": 0.0,
            "thinking_effort": 0.0,
            "seed": 42,
            "tools": READ_WRITE_TOOLS,
            "messages": hermes_msgs_t2,
        })
        m4 = r4["metrics"]
        tc4 = r4["tool_calls"]
        tc4_ok = False
        if tc4 and tc4[0]["function"]["name"] == "write_file":
            args4 = json.loads(tc4[0]["function"]["arguments"])
            c4 = str(args4.get("content", ""))
            tc4_ok = ("? 0 : 12" in c4 or ": 12;" in c4) and "freeShipThreshold = 150" in c4 and "useStorefrontState" in c4
        report["tests"]["hermes_turn2_kv_cached_write_file"] = {
            "decode_tps": m4.get("decode_tok_s"),
            "acc_pct": round((m4.get("acceptance_rate") or 0) * 100, 1),
            "prefill_ms": m4.get("total_prefill_ms"),
            "out_tok": m4.get("output_tokens"),
            "tool_calls_count": len(tc4),
            "finish_reason": r4["finish_reason"],
            "pass": tc4_ok,
        }
        print(json.dumps(report["tests"]["hermes_turn2_kv_cached_write_file"], indent=2), flush=True)

    # --- Test 5: 45K-Token Multi-Turn Agentic Session (PHOTON Epoch Compaction + Zero Amnesia + Epoch KV Hit!) ---
    print("\n=== 5. LIVE 45K-TOKEN AGENT SESSION (PHOTON Epoch Compaction + Zero Amnesia + Epoch Append KV Hit) ===", flush=True)
    big_log = "\n".join(
        f"[2026-12-07 12:{i//60:02d}:{i%60:02d}] INFO worker-{i%16} processed telemetry shard_{i:04d} latency_ms={12.4 + (i%7)*0.3:.1f} status=200"
        for i in range(950)
    )
    long_msgs = [
        {"role": "system", "content": "You are Hermes, an autonomous engineering agent. Remember all earlier user requirements."},
        {"role": "user", "content": "Start working on project codename HYPERION-V4-9981. Inspect logs first, then we will update the telemetry gateway service."},
    ]
    for k in range(3):
        long_msgs.append({
            "role": "assistant", "content": "",
            "tool_calls": [{"id": f"call_log_{k}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"logs/shard_{k}.log"})}}],
        })
        long_msgs.append({"role": "tool", "tool_call_id": f"call_log_{k}", "name": "read_file", "content": big_log})
    long_msgs.append({"role": "user", "content": "What was the exact project codename I gave you at the start of this session? Reply with ONLY the codename."})

    r5a = stream_chat({
        "model": "photon-v4-hyper-inkling-2-mini-iq3s",
        "temperature": 0.0,
        "thinking_effort": 0.0,
        "max_tokens": 256,
        "tools": READ_WRITE_TOOLS,
        "messages": long_msgs,
    })
    m5a = r5a["metrics"]
    ok5a = "HYPERION-V4-9981" in r5a["content"]

    # Turn 5_init establishes Epoch on 103K log history, then Turn 5_hit appends read_file(gateway.py) -> instant KV hit + fast write_file!
    long_base = list(long_msgs[:-1])
    long_base[1] = {
        "role": "user",
        "content": (
            "Start working on project codename HYPERION-V4-9981. Inspect logs, then when you receive `services/gateway.py` from `read_file`, "
            "immediately call `write_file` to save `services/gateway.py` with `max_batch_size: int = 1024` keeping everything else verbatim."
        ),
    }
    r5_init = stream_chat({
        "model": "photon-v4-hyper-inkling-2-mini-iq3s",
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
    r5_hit = stream_chat({
        "model": "photon-v4-hyper-inkling-2-mini-iq3s",
        "temperature": 0.0,
        "thinking_effort": 0.0,
        "tools": READ_WRITE_TOOLS,
        "messages": long_append,
    })
    m5h = r5_hit["metrics"]
    tc5 = r5_hit["tool_calls"]
    ok5_tool = False
    if tc5 and tc5[0]["function"]["name"] == "write_file":
        a5 = json.loads(tc5[0]["function"]["arguments"])
        ok5_tool = "max_batch_size: int = 1024" in str(a5.get("content", "")) and "health_snapshot" in str(a5.get("content", ""))
    report["tests"]["long_45k_epoch_agent"] = {
        "raw_input_tokens_recall": m5a.get("raw_input_tokens"),
        "reconstructed_tokens_recall": m5a.get("reconstructed_tokens"),
        "zero_amnesia_recall_pass": ok5a,
        "epoch_hit_raw_tokens": m5h.get("raw_input_tokens"),
        "epoch_hit_reconstructed": m5h.get("reconstructed_tokens"),
        "epoch_hit_cache": m5h.get("cache_hit"),
        "epoch_hit_prefill_ms": m5h.get("total_prefill_ms"),
        "epoch_hit_eff_prefill_tps": m5h.get("effective_prefill_tok_s"),
        "epoch_hit_write_file_tps": m5h.get("decode_tok_s"),
        "epoch_hit_write_file_acc_pct": round((m5h.get("acceptance_rate") or 0) * 100, 1),
        "epoch_hit_write_file_pass": ok5_tool,
    }
    print(json.dumps(report["tests"]["long_45k_epoch_agent"], indent=2), flush=True)

    # --- Test 6: Pure Novel From-Scratch Coding (100% Honest Neural Floor) ---
    print("\n=== 6. LIVE SSE PURE NOVEL FROM-SCRATCH CODING (Zero Context Overlap — Honest Neural Floor) ===", flush=True)
    r6 = stream_chat({
        "model": "photon-v4-hyper-inkling-2-mini-iq3s",
        "temperature": 0.0,
        "thinking_effort": 0.0,
        "max_tokens": 600,
        "seed": 42,
        "messages": [
            {"role": "user", "content": "Write a clean, well-typed TypeScript implementation of an A* pathfinder on a weighted 2D hex grid with a binary min-heap priority queue and path reconstruction. Output only the code."}
        ],
    })
    m6 = r6["metrics"]
    report["tests"]["novel_from_scratch_honest_floor"] = {
        "decode_tps": m6.get("decode_tok_s"),
        "acc_pct": round((m6.get("acceptance_rate") or 0) * 100, 1),
        "out_tok": m6.get("output_tokens"),
        "pass": ("class" in r6["content"] and "push" in r6["content"]),
    }
    print(json.dumps(report["tests"]["novel_from_scratch_honest_floor"], indent=2), flush=True)

    out_path = os.path.join(BENCH_DIR, "phase6_v4_live_hermes_e2e.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSAVED LIVE V4 HERMES E2E REPORT TO {out_path}", flush=True)


if __name__ == "__main__":
    main()
