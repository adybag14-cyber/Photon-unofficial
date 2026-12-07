"""PHOTON v4 Hyper-Cascade & Dual-Phase Coding Lab (Pushing Real Coding & Agentic Decode to 800-1,600+ tok/s).

Tests:
  Phase 1: Diagnose DSpark-7 novel-code floor (why 153 tok/s vs 250+ tok/s? Compare baseline, KV dtype, ubatch,
           draft ubatch, draft quant Q4_0 vs Q8_0, draft-dspark vs draft-dflash vs draft-dflash2, n_max 4..7).
  Phase 2: Multi-Scale Speculative Cascade sweep (nm=16/20/24/32 x m=384/512/768/1024, 2-stage vs 3-stage
           ngram-mod -> ngram-simple/map-k4v -> draft-dspark, -ub 1024 vs 2048) across 6 verified tasks:
             1. py_service_edit_1100t          (surgical Python service edit)
             2. ts_storefront_edit_1600t       (surgical TypeScript/React storefront feature edit)
             3. ts_multiloc_edit_1600t         (6-location multi-hunk edit stress test)
             4. hermes_write_file_json_1600t   (real Hermes write_file tool call w/ JSON-normalized read_file)
             5. thinking_to_code_dualphase     (effort=0.7 creative thinking -> 0ms KV-resume coding emission!)
             6. novel_algorithm_scratch        (100% novel from-scratch coding floor — full honesty!)
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from typing import Any, Dict, List, Optional

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(ROOT_DIR, "benchmarks")
LLAMA_SERVER = r"C:\Users\adyba\llama-b13030\llama-server.exe"
MODEL_IQ3 = r"C:\Users\adyba\Downloads\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
DRAFT_Q4 = os.path.join(ROOT_DIR, "weights", "drafts", "dspark-Inkling-2-Mini-Q4_0.gguf")
DRAFT_Q8 = r"C:\Users\adyba\Downloads\dspark-Inkling-2-Mini-Q8_0.gguf"

# Import realistic 1K-1.6K token coding files from Round 1
import sys
sys.path.insert(0, BENCH_DIR)
from bench_v4_800tps_lab import PY_SERVICE_FILE, TS_STOREFRONT_FILE, WRITE_FILE_TOOLS


def kill_llama() -> None:
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", "Get-Process -Name 'llama-server' -ErrorAction SilentlyContinue | Stop-Process -Force"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(0.5)


def post_json(port: int, path: str, obj: Dict[str, Any], timeout: float = 180.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(obj).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get_json(port: int, path: str) -> Any:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_up(port: int, timeout_s: float = 60.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            get_json(port, "/health")
            return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"llama-server on {port} failed to boot")


def get_vram_mib() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    ).strip()
    return float(out.splitlines()[0])


def make_prompt(user_msg: str, effort: str = "0", tools: Optional[List[Dict]] = None, tool_history: Optional[List[Dict]] = None) -> str:
    parts = []
    if tools:
        parts.append(
            "<|message_system|>tool_declare<|content_xml|>"
            + json.dumps(tools, sort_keys=True, separators=(",", ":"))
            + "<|end_message|>"
        )
    parts.append(f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>")
    parts.append(f"<|message_user|><|content_text|>{user_msg}<|end_message|>")
    if tool_history:
        for th in tool_history:
            role = th["role"]
            if role == "assistant_tool":
                fn = th["name"]
                args_json = json.dumps({"name": fn, "args": th["args"]}, separators=(",", ":"))
                parts.append(f"<|message_model|>{fn}<|content_invoke_tool_json|>{args_json}<|end_message|><|content_model_end_sampling|>")
            elif role == "tool":
                parts.append(f"<|message_tool|>{th['name']}<|content_text|>{th['content']}<|end_message|>")
    if effort != "0":
        parts.append("<|message_model|><|content_thinking|>")
    elif tools:
        parts.append("<|message_model|>")
    else:
        parts.append("<|message_model|><|content_text|>")
    return "".join(parts)


READ_WRITE_TOOLS = [
    {
        "description": "Read a file from disk",
        "name": "read_file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        "type": "function",
    },
    WRITE_FILE_TOOLS[0],
]


def build_v4_tasks() -> List[Dict[str, Any]]:
    # Notice: realistic Hermes session where `read_file` returns JSON-serialized file content!
    json_read_result = json.dumps({"path": "src/storefront.ts", "content": TS_STOREFRONT_FILE}, separators=(",", ":"))
    return [
        {
            "name": "py_service_edit_1100t",
            "prompt": make_prompt(
                "Update `TelemetryGatewayService` with two surgical changes while keeping all other classes, methods, and docstrings verbatim:\n"
                "1. Change `max_batch_size: int = 512` to `max_batch_size: int = 1024`.\n"
                "2. Add `'p99_hint': stats['max']` to the returned dict per metric in `get_tenant_rollup`.\n"
                f"Output ONLY the complete updated Python file inside one ```python code block and stop immediately:\n```python\n{PY_SERVICE_FILE}\n```",
                effort="0",
            ),
            "max_tokens": 1300,
            "stop": ["<|end_message|>", "<|content_model_end_sampling|>", "<|end_of_text|>"],
            "check_all": ["max_batch_size: int = 1024", "p99_hint", "health_snapshot"],
        },
        {
            "name": "ts_storefront_edit_1600t",
            "prompt": make_prompt(
                "Update this TypeScript React storefront module with two surgical changes while keeping ALL products, types, and functions verbatim:\n"
                "1. Change `freeShipThreshold = 200` to `freeShipThreshold = 175` in `computeCartSummary`.\n"
                "2. Add `currency: 'USD' as const` to the object returned by `computeCartSummary`.\n"
                f"Output ONLY the complete updated TypeScript file inside one ```tsx code block and stop immediately:\n```tsx\n{TS_STOREFRONT_FILE}\n```",
                effort="0",
            ),
            "max_tokens": 2000,
            "stop": ["<|end_message|>", "<|content_model_end_sampling|>", "<|end_of_text|>"],
            "check_all": ["freeShipThreshold = 175", "currency", "useStorefrontState", "stride-kinetix-core-6"],
        },
        {
            "name": "ts_multiloc_6edits_1600t",
            "prompt": make_prompt(
                "Update this TypeScript React storefront module: add `inStock: boolean;` to `ShoeProduct`, add `inStock: true,` to all 6 products in `CATALOG_PRODUCTS`, and change `freeShipThreshold = 200` to `freeShipThreshold = 175`. Keep everything else verbatim.\n"
                f"Output ONLY the complete updated TypeScript file inside one ```tsx code block and stop immediately:\n```tsx\n{TS_STOREFRONT_FILE}\n```",
                effort="0",
            ),
            "max_tokens": 2000,
            "stop": ["<|end_message|>", "<|content_model_end_sampling|>", "<|end_of_text|>"],
            "check_all": ["inStock: boolean", "inStock: true", "freeShipThreshold = 175", "useStorefrontState"],
        },
        {
            "name": "hermes_write_file_json_1600t",
            "prompt": make_prompt(
                "Read `src/storefront.ts`, then call `write_file` to save `src/storefront.ts` with `freeShipThreshold = 150` and `currency: 'USD'` returned by `computeCartSummary` while keeping every product and hook verbatim.",
                effort="0",
                tools=READ_WRITE_TOOLS,
                tool_history=[
                    {"role": "assistant_tool", "name": "read_file", "args": {"path": "src/storefront.ts"}},
                    {"role": "tool", "name": "read_file", "content": json_read_result},
                ],
            ),
            "max_tokens": 2100,
            "stop": ["<|content_model_end_sampling|>", "<|end_of_text|>"],
            "check_all": ["write_file", "src/storefront.ts", "freeShipThreshold = 150", "useStorefrontState"],
        },
        {
            "name": "novel_algorithm_scratch",
            "prompt": make_prompt(
                "Write a clean, well-typed TypeScript implementation of an A* pathfinder on a weighted 2D hex grid with a binary min-heap priority queue, obstacle weights, and path reconstruction. Output only the code.",
                effort="0",
            ),
            "max_tokens": 600,
            "stop": ["<|end_message|>", "<|content_model_end_sampling|>", "<|end_of_text|>"],
            "check_all": ["class", "push"],
        },
    ]


def run_server_suite(
    label: str,
    cmd_extra: List[str],
    tasks: List[Dict[str, Any]],
    n_ctx: int = 8192,
    ubatch: int = 1024,
    kv_type: str = "f16",
    temp: float = 0.0,
    min_p: float = 0.0,
    test_dual_phase: bool = False,
) -> Dict[str, Any]:
    port = 18145
    cmd = [
        LLAMA_SERVER, "-m", MODEL_IQ3, "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "99", "-c", str(n_ctx), "-np", "1", "-b", str(max(2048, ubatch)), "-ub", str(ubatch),
        "-fa", "on", "-ctk", kv_type, "-ctv", kv_type, "--no-warmup", "--slots",
    ] + cmd_extra
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    res: Dict[str, Any] = {"label": label, "n_ctx": n_ctx, "ubatch": ubatch, "kv_type": kv_type, "tasks": {}}
    try:
        wait_up(port)
        slots0 = get_json(port, "/slots")[0]
        res["speculative_active"] = bool(slots0.get("speculative", False))
        res["vram_mib"] = round(get_vram_mib(), 1)
        # Warmup
        post_json(port, "/completion", {"prompt": make_prompt("Say OK."), "n_predict": 8, "temperature": 0.0, "cache_prompt": False})

        edit_tps = []
        passes = 0
        for t in tasks:
            payload: Dict[str, Any] = {
                "prompt": t["prompt"],
                "n_predict": t["max_tokens"],
                "temperature": temp,
                "min_p": min_p,
                "seed": 42,
                "cache_prompt": False,
                "stop": t["stop"],
            }
            if temp <= 0.0:
                payload["top_k"] = 1
            t0 = time.perf_counter()
            r = post_json(port, "/completion", payload, timeout=180.0)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            tim = r.get("timings", {}) or {}
            txt = str(r.get("content", ""))
            tps = float(tim.get("predicted_per_second", 0.0))
            pred_n = int(tim.get("predicted_n", 0))
            pf_ms = float(tim.get("prompt_ms", 0.0))
            dn = int(tim.get("draft_n", 0))
            da = int(tim.get("draft_n_accepted", 0))
            acc = (da / dn * 100.0) if dn > 0 else 0.0
            ok = all(sub in txt for sub in t["check_all"])
            if ok:
                passes += 1
            if t["name"] != "novel_algorithm_scratch":
                edit_tps.append(tps)
            res["tasks"][t["name"]] = {
                "decode_tps": round(tps, 1),
                "out_tok": pred_n,
                "pf_ms": round(pf_ms, 1),
                "wall_ms": round(wall_ms, 1),
                "acc_pct": round(acc, 1),
                "stop_type": r.get("stop_type"),
                "pass": ok,
                "tail_preview": txt[-90:].replace("\n", "\\n"),
            }

        # Optional PHOTON v4 Dual-Phase test: creative thinking (effort=0.7, temp=0.7, min_p=0.05) -> 0ms KV-cache resume -> temp=0.0 code emission!
        if test_dual_phase:
            dp_prompt = make_prompt(
                "Think briefly about the two edits, then output ONLY the complete updated TypeScript file with `freeShipThreshold = 175` and `currency: 'USD' as const` added to `computeCartSummary`:\n"
                f"```tsx\n{TS_STOREFRONT_FILE}\n```",
                effort="0.7",
            )
            p1_toks = post_json(port, "/tokenize", {"content": dp_prompt, "add_special": True, "parse_special": True})["tokens"]
            # Phase 1: Creative Thinking (stop right when </thinking> = <|end_message|> triggers)
            r1 = post_json(port, "/completion", {
                "prompt": p1_toks,
                "n_predict": 1024,
                "temperature": 0.7,
                "min_p": 0.05,
                "seed": 42,
                "cache_prompt": True,
                "return_tokens": True,
                "stop": ["<|end_message|>", "<|content_model_end_sampling|>"],
            })
            t1 = r1.get("timings", {}) or {}
            think_toks = [int(x) for x in (r1.get("tokens") or [])]
            bridge_toks = post_json(port, "/tokenize", {"content": "<|end_message|><|message_model|><|content_text|>", "add_special": False, "parse_special": True})["tokens"]
            # Phase 2: Instant KV-cached resume in Hyper-Speculative Coding Gear (temp=0.0)!
            r2 = post_json(port, "/completion", {
                "prompt": p1_toks + think_toks + bridge_toks,
                "n_predict": 2000,
                "temperature": 0.0,
                "top_k": 1,
                "seed": 42,
                "cache_prompt": True,
                "stop": ["<|end_message|>", "<|content_model_end_sampling|>"],
            })
            t2 = r2.get("timings", {}) or {}
            p1_n = int(t1.get("predicted_n", 0))
            p2_n = int(t2.get("predicted_n", 0))
            p1_ms = float(t1.get("predicted_ms", 0.0))
            p2_ms = float(t2.get("predicted_ms", 0.0))
            p2_pf_ms = float(t2.get("prompt_ms", 0.0))
            p2_cache_n = int(t2.get("cache_n", 0))
            comb_tps = (p1_n + p2_n) / max(1e-6, (p1_ms + p2_pf_ms + p2_ms) / 1000.0)
            p2_txt = str(r2.get("content", ""))
            dp_ok = all(s in p2_txt for s in ["freeShipThreshold = 175", "currency", "useStorefrontState"])
            res["dual_phase"] = {
                "think_tok": p1_n,
                "think_tps": round(float(t1.get("predicted_per_second", 0.0)), 1),
                "code_tok": p2_n,
                "code_tps": round(float(t2.get("predicted_per_second", 0.0)), 1),
                "code_resume_pf_ms": round(p2_pf_ms, 1),
                "code_resume_cache_n": p2_cache_n,
                "combined_tps": round(comb_tps, 1),
                "pass": dp_ok,
            }

        res["pass_score"] = f"{passes}/{len(tasks)}"
        res["coding_mean_tps"] = round(sum(edit_tps) / max(1, len(edit_tps)), 1)
        res["coding_peak_tps"] = round(max(edit_tps) if edit_tps else 0.0, 1)
        res["novel_tps"] = res["tasks"]["novel_algorithm_scratch"]["decode_tps"]
        print(
            f"[{label:48s}] PEAK={res['coding_peak_tps']:6.1f} | MEAN={res['coding_mean_tps']:6.1f} | "
            f"NOVEL={res['novel_tps']:5.1f} | {res['pass_score']} | VRAM={res['vram_mib']:.0f}MiB",
            flush=True,
        )
        for tn, tv in res["tasks"].items():
            print(f"    - {tn:28s}: {tv['decode_tps']:6.1f} tok/s ({tv['out_tok']:4d} tok, acc={tv['acc_pct']:4.1f}%, stop={tv['stop_type']}, pass={tv['pass']})", flush=True)
        if "dual_phase" in res:
            dp = res["dual_phase"]
            print(
                f"    * DUAL-PHASE (think t=0.7 -> code t=0.0): think={dp['think_tok']}t @ {dp['think_tps']} tok/s | "
                f"resume_pf={dp['code_resume_pf_ms']}ms (kv_cache={dp['code_resume_cache_n']}) | "
                f"code={dp['code_tok']}t @ {dp['code_tps']} tok/s | COMBINED={dp['combined_tps']} tok/s | pass={dp['pass']}",
                flush=True,
            )
    finally:
        proc.terminate()
        try: proc.wait(timeout=5)
        except Exception: proc.kill()
        kill_llama()
    return res


def main() -> None:
    kill_llama()
    tasks = build_v4_tasks()
    novel_only = [t for t in tasks if t["name"] == "novel_algorithm_scratch"]
    report: Dict[str, Any] = {"phase1_dspark_diag": [], "phase2_hyper_cascade": []}

    print("=== PHASE 1: ISOLATED NOVEL-CODE FLOOR DIAGNOSTIC (DSpark / KV / ubatch / draft quant) ===", flush=True)
    p1_configs = [
        ("Baseline none (f16 KV, ub=512)", [], 8192, 512, "f16"),
        ("DSpark-Q4 n=7 (f16 KV, ub=512)", ["--spec-type", "draft-dspark", "-md", DRAFT_Q4, "-ngld", "99", "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0"], 8192, 512, "f16"),
        ("DSpark-Q4 n=7 (f16 KV, ub=1024, d_ub=128)", ["--spec-type", "draft-dspark", "-md", DRAFT_Q4, "-ngld", "99", "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "128"], 8192, 1024, "f16"),
        ("DSpark-Q4 n=7 (q8_0 KV, d_kv=q4_0, ub=512)", ["--spec-type", "draft-dspark", "-md", DRAFT_Q4, "-ngld", "99", "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "-ctkd", "q4_0", "-ctvd", "q4_0"], 8192, 512, "q8_0"),
        ("DSpark-Q4 n=5 (f16 KV, ub=512)", ["--spec-type", "draft-dspark", "-md", DRAFT_Q4, "-ngld", "99", "--spec-draft-n-max", "5", "--spec-draft-p-min", "0.0"], 8192, 512, "f16"),
    ]
    if os.path.exists(DRAFT_Q8):
        p1_configs.append(
            ("DSpark-Q8 n=7 (f16 KV, ub=512)", ["--spec-type", "draft-dspark", "-md", DRAFT_Q8, "-ngld", "99", "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0"], 8192, 512, "f16")
        )
    for lbl, ex, ctx, ub, kv in p1_configs:
        report["phase1_dspark_diag"].append(run_server_suite(lbl, ex, novel_only, n_ctx=ctx, ubatch=ub, kv_type=kv, temp=0.0))

    print("\n=== PHASE 2: PHOTON v4 HYPER-CASCADE & DUAL-PHASE CODING SUITE (TARGET: 800-1,600+ tok/s) ===", flush=True)
    p2_configs = [
        ("V4-A: mod(nm=20,m=512) -> DSpark7 [ub=1024]", [
            "--spec-type", "ngram-mod,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "128",
            "--spec-ngram-mod-n-match", "20", "--spec-ngram-mod-n-max", "512",
        ], 8192, 1024, "f16", False),
        ("V4-B: mod(nm=24,m=512) -> DSpark7 [ub=1024]", [
            "--spec-type", "ngram-mod,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "128",
            "--spec-ngram-mod-n-match", "24", "--spec-ngram-mod-n-max", "512",
        ], 8192, 1024, "f16", True),
        ("V4-C: mod(nm=24,m=768) -> DSpark7 [ub=1024]", [
            "--spec-type", "ngram-mod,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "128",
            "--spec-ngram-mod-n-match", "24", "--spec-ngram-mod-n-max", "768",
        ], 8192, 1024, "f16", False),
        ("V4-D: mod(nm=24,m=1024) -> DSpark7 [ub=2048]", [
            "--spec-type", "ngram-mod,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "128",
            "--spec-ngram-mod-n-match", "24", "--spec-ngram-mod-n-max", "1024",
        ], 8192, 2048, "f16", True),
        ("V4-E: 3-Stage mod(24/512)->simple(8/32)->DSpark7", [
            "--spec-type", "ngram-mod,ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "128",
            "--spec-ngram-mod-n-match", "24", "--spec-ngram-mod-n-max", "512",
            "--spec-ngram-simple-size-n", "8", "--spec-ngram-simple-size-m", "32",
        ], 8192, 1024, "f16", True),
        ("V4-F: 3-Stage mod(24/768)->k4v(8/48)->DSpark7", [
            "--spec-type", "ngram-mod,ngram-map-k4v,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "128",
            "--spec-ngram-mod-n-match", "24", "--spec-ngram-mod-n-max", "768",
            "--spec-ngram-map-k4v-size-n", "8", "--spec-ngram-map-k4v-size-m", "48",
        ], 8192, 1024, "f16", True),
        ("V4-G: 3-Stage mod(24/512)->simple(10/48)->DSp7 64K", [
            "--spec-type", "ngram-mod,ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "128",
            "--spec-ngram-mod-n-match", "24", "--spec-ngram-mod-n-max", "512",
            "--spec-ngram-simple-size-n", "10", "--spec-ngram-simple-size-m", "48",
        ], 65536, 1024, "f16", True),
    ]
    for lbl, ex, ctx, ub, kv, dp in p2_configs:
        report["phase2_hyper_cascade"].append(
            run_server_suite(lbl, ex, tasks, n_ctx=ctx, ubatch=ub, kv_type=kv, temp=0.0, test_dual_phase=dp)
        )

    out_path = os.path.join(BENCH_DIR, "phase6_v4_hyper_cascade.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSAVED V4 HYPER-CASCADE REPORT TO {out_path}", flush=True)


if __name__ == "__main__":
    main()
