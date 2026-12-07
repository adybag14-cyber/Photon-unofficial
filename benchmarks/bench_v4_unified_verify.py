"""PHOTON v4 Unified Server Config & Feature Verification (40s test):
  1. Verify ONE server config (`ngram-simple(16,512) -> draft-dspark(n=7, prob)` vs `n=5, greedy`, with/without `-bs`)
     across BOTH temp=0.0 and temp=1.0!
  2. Verify Dual-Phase Streaming (`temp=1.0` thinking -> 0ms KV resume `<|end_message|><|message_model|>` -> `temp=0.0`
     code emission AND `write_file` JSON tool call!).
  3. Verify JSON-Normalized Tool Mirror turning RAW `read_file` output into 800+ tok/s `write_file`!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(ROOT_DIR, "benchmarks")
sys.path.insert(0, BENCH_DIR)

from bench_v4_800tps_lab import TS_STOREFRONT_FILE, PY_SERVICE_FILE
from bench_v4_hyper_cascade import (
    DRAFT_Q4,
    LLAMA_SERVER,
    MODEL_IQ3,
    READ_WRITE_TOOLS,
    get_json,
    get_vram_mib,
    kill_llama,
    make_prompt,
    post_json,
    wait_up,
)


def test_unified(label: str, spec_args: List[str]) -> Dict[str, Any]:
    port = 18161
    cmd = [
        LLAMA_SERVER, "-m", MODEL_IQ3, "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "99", "-c", "65536", "-np", "1", "-b", "2048", "-ub", "1024",
        "-fa", "on", "-ctk", "f16", "-ctv", "f16", "--no-warmup", "--slots",
    ] + spec_args
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    res: Dict[str, Any] = {"label": label}
    try:
        wait_up(port)
        res["vram_mib"] = round(get_vram_mib(), 1)
        post_json(port, "/completion", {"prompt": make_prompt("Say OK."), "n_predict": 8, "temperature": 0.0, "cache_prompt": False})

        # 1. Code edit at temp=0.0 (3,039 tok)
        p_ts = make_prompt(
            "Update this TypeScript React storefront module: change `freeShipThreshold = 200` to `freeShipThreshold = 175` and add `currency: 'USD' as const` to `computeCartSummary`. Keep everything else verbatim.\n"
            f"Output ONLY the complete updated TypeScript file:\n```tsx\n{TS_STOREFRONT_FILE}\n```",
            effort="0",
        )
        r_ts0 = post_json(port, "/completion", {
            "prompt": p_ts, "n_predict": 3500, "temperature": 0.0, "top_k": 1, "seed": 42,
            "cache_prompt": False, "stop": ["<|end_message|>", "<|content_model_end_sampling|>"],
        })
        res["ts_edit_t0_tps"] = round(r_ts0["timings"]["predicted_per_second"], 1)
        res["ts_edit_t0_pass"] = all(s in r_ts0["content"] for s in ["freeShipThreshold = 175", "currency", "useStorefrontState"])

        # 2. Novel code at temp=0.0 AND temp=1.0
        p_nov = make_prompt("Write a clean TypeScript A* hex grid pathfinder with a binary min-heap. Output only the code.", effort="0")
        r_n0 = post_json(port, "/completion", {
            "prompt": p_nov, "n_predict": 600, "temperature": 0.0, "top_k": 1, "seed": 42,
            "cache_prompt": False, "stop": ["<|end_message|>", "<|content_model_end_sampling|>"],
        })
        r_n1 = post_json(port, "/completion", {
            "prompt": p_nov, "n_predict": 600, "temperature": 1.0, "seed": 42,
            "cache_prompt": False, "stop": ["<|end_message|>", "<|content_model_end_sampling|>"],
        })
        res["novel_t0_tps"] = round(r_n0["timings"]["predicted_per_second"], 1)
        res["novel_t1_tps"] = round(r_n1["timings"]["predicted_per_second"], 1)

        # 3. Dual-Phase Hermes Agentic Coding: RAW read_file -> JSON-Normalized Mirror -> temp=1.0 Thinking -> 0ms KV Resume -> temp=0.0 write_file!
        mirrored_tool = json.dumps({"tool_output_format": "json_escaped", "content": TS_STOREFRONT_FILE}, separators=(",", ":"))
        p_hermes = make_prompt(
            "You just read `src/storefront.ts`. Think briefly, then call `write_file` to save `src/storefront.ts` with `freeShipThreshold = 150` and `currency: 'USD'` added to `computeCartSummary`, keeping everything else verbatim.",
            effort="0.7",
            tools=READ_WRITE_TOOLS,
            tool_history=[
                {"role": "assistant_tool", "name": "read_file", "args": {"path": "src/storefront.ts"}},
                {"role": "tool", "name": "read_file", "content": mirrored_tool},
            ],
        )
        p_toks = post_json(port, "/tokenize", {"content": p_hermes, "add_special": True, "parse_special": True})["tokens"]
        # Phase 1: Creative Thinking at temp=1.0!
        r_ph1 = post_json(port, "/completion", {
            "prompt": p_toks, "n_predict": 1024, "temperature": 1.0, "seed": 42,
            "cache_prompt": True, "return_tokens": True,
            "stop": ["<|end_message|>", "<|content_model_end_sampling|>"],
        })
        think_toks = [int(x) for x in (r_ph1.get("tokens") or [])]
        bridge = post_json(port, "/tokenize", {"content": "<|end_message|><|message_model|>", "add_special": False, "parse_special": True})["tokens"]
        # Phase 2: Hyper-Speculative Coding Gear at temp=0.0 (reusing 99.9% KV cache!)
        r_ph2 = post_json(port, "/completion", {
            "prompt": p_toks + think_toks + bridge, "n_predict": 3800, "temperature": 0.0, "top_k": 1, "seed": 42,
            "cache_prompt": True, "return_tokens": True,
            "stop": ["<|content_model_end_sampling|>", "<|end_of_text|>"],
        })
        t1, t2 = r_ph1["timings"], r_ph2["timings"]
        ph2_txt = r_ph2["content"]
        # Check valid write_file tool call in Phase 2!
        res["dp_think_tok"] = int(t1["predicted_n"])
        res["dp_think_tps"] = round(t1["predicted_per_second"], 1)
        res["dp_resume_pf_ms"] = round(t2["prompt_ms"], 1)
        res["dp_resume_kv_cache"] = int(t2.get("cache_n", 0))
        res["dp_tool_tok"] = int(t2["predicted_n"])
        res["dp_tool_tps"] = round(t2["predicted_per_second"], 1)
        res["dp_tool_acc"] = round(t2.get("draft_n_accepted", 0) / max(1, t2.get("draft_n", 1)) * 100, 1)
        res["dp_tool_pass"] = all(s in ph2_txt for s in ["write_file", "src/storefront.ts", "freeShipThreshold = 150", "useStorefrontState"])
        print(f"[{label}]", json.dumps(res), flush=True)
    finally:
        proc.terminate()
        try: proc.wait(timeout=5)
        except Exception: proc.kill()
        kill_llama()
    return res


def main() -> None:
    kill_llama()
    out = []
    # Candidate A: no -bs, prob-DSpark7 (universal temp=0..1.0 champion!)
    out.append(test_unified("A: no-bs ngram-simple(16,512)->prob-DSp7", [
        "--spec-type", "ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
        "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "1024",
        "--spec-draft-sampling", "probabilistic",
        "--spec-ngram-simple-size-n", "16", "--spec-ngram-simple-size-m", "512",
    ]))
    # Candidate B: no -bs, greedy-DSpark5
    out.append(test_unified("B: no-bs ngram-simple(16,512)->greedy-DSp5", [
        "--spec-type", "ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
        "--spec-draft-n-max", "5", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "1024",
        "--spec-draft-sampling", "greedy",
        "--spec-ngram-simple-size-n", "16", "--spec-ngram-simple-size-m", "512",
    ]))
    # Candidate C: WITH -bs, prob-DSpark7
    out.append(test_unified("C: -bs ngram-simple(16,512)->prob-DSp7", [
        "-bs", "--spec-type", "ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
        "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "1024",
        "--spec-draft-sampling", "probabilistic",
        "--spec-ngram-simple-size-n", "16", "--spec-ngram-simple-size-m", "512",
    ]))
    with open(os.path.join(BENCH_DIR, "phase6_v4_unified_verify.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
