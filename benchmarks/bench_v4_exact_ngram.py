"""PHOTON v4 Exact N-gram Breakthrough Lab: Comparing ngram-simple vs ngram-map-k vs ngram-map-k4v vs ngram-mod
at large draft lengths (m=256, 384, 512, 768, 1024) on full-length verified coding & Hermes write_file tasks!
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

from bench_v4_hyper_cascade import (
    DRAFT_Q4,
    LLAMA_SERVER,
    MODEL_IQ3,
    build_v4_tasks,
    get_json,
    get_vram_mib,
    kill_llama,
    make_prompt,
    post_json,
    wait_up,
)


def build_full_tasks() -> List[Dict[str, Any]]:
    tasks = build_v4_tasks()
    # Give EVERY task full token headroom to complete 100% cleanly to EOS!
    caps = {
        "py_service_edit_1100t": 2200,
        "ts_storefront_edit_1600t": 3600,
        "ts_multiloc_6edits_1600t": 3600,
        "hermes_write_file_json_1600t": 3800,
        "novel_algorithm_scratch": 600,
    }
    for t in tasks:
        t["max_tokens"] = caps[t["name"]]
    return tasks


def bench_one(
    label: str,
    spec_args: List[str],
    tasks: List[Dict[str, Any]],
    n_ctx: int = 8192,
    ubatch: int = 1024,
    temp: float = 0.0,
    min_p: float = 0.0,
) -> Dict[str, Any]:
    port = 18151
    cmd = [
        LLAMA_SERVER, "-m", MODEL_IQ3, "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "99", "-c", str(n_ctx), "-np", "1", "-b", str(max(2048, ubatch)), "-ub", str(ubatch),
        "-fa", "on", "-ctk", "f16", "-ctv", "f16", "--no-warmup", "--slots",
    ] + spec_args
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out: Dict[str, Any] = {"label": label, "n_ctx": n_ctx, "ubatch": ubatch, "temp": temp, "tasks": {}}
    try:
        wait_up(port)
        slots0 = get_json(port, "/slots")[0]
        out["speculative_active"] = bool(slots0.get("speculative", False))
        out["vram_mib"] = round(get_vram_mib(), 1)
        post_json(port, "/completion", {"prompt": make_prompt("Say OK."), "n_predict": 8, "temperature": 0.0, "cache_prompt": False})

        coding_tps = []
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
            dn = int(tim.get("draft_n", 0))
            da = int(tim.get("draft_n_accepted", 0))
            acc = (da / dn * 100.0) if dn > 0 else 0.0
            ok = all(sub in txt for sub in t["check_all"])
            if ok:
                passes += 1
            if t["name"] != "novel_algorithm_scratch":
                coding_tps.append(tps)
            out["tasks"][t["name"]] = {
                "decode_tps": round(tps, 1),
                "out_tok": pred_n,
                "pf_ms": round(float(tim.get("prompt_ms", 0.0)), 1),
                "wall_ms": round(wall_ms, 1),
                "draft_n": dn,
                "draft_acc": da,
                "acc_pct": round(acc, 1),
                "stop_type": r.get("stop_type"),
                "pass": ok,
            }

        out["pass_score"] = f"{passes}/{len(tasks)}"
        out["coding_mean_tps"] = round(sum(coding_tps) / max(1, len(coding_tps)), 1)
        out["coding_peak_tps"] = round(max(coding_tps) if coding_tps else 0.0, 1)
        out["novel_tps"] = out["tasks"]["novel_algorithm_scratch"]["decode_tps"]
        print(
            f"[{label:52s}] PEAK={out['coding_peak_tps']:6.1f} | MEAN={out['coding_mean_tps']:6.1f} | "
            f"NOVEL={out['novel_tps']:5.1f} | {out['pass_score']} | VRAM={out['vram_mib']:.0f}MiB",
            flush=True,
        )
        for tn, tv in out["tasks"].items():
            print(
                f"    - {tn:28s}: {tv['decode_tps']:6.1f} tok/s ({tv['out_tok']:4d}t, dn={tv['draft_n']:5d}, da={tv['draft_acc']:4d}, acc={tv['acc_pct']:5.1f}%, stop={tv['stop_type']}, pass={tv['pass']})",
                flush=True,
            )
    finally:
        proc.terminate()
        try: proc.wait(timeout=5)
        except Exception: proc.kill()
        kill_llama()
    return out


def main() -> None:
    kill_llama()
    tasks = build_full_tasks()
    results = []

    configs = [
        ("ngram-simple(n=8, m=256) -> DSpark7 [ub=1024]", [
            "--spec-type", "ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "128",
            "--spec-ngram-simple-size-n", "8", "--spec-ngram-simple-size-m", "256",
        ], 8192, 1024, 0.0),
        ("ngram-simple(n=8, m=384) -> DSpark7 [ub=1024]", [
            "--spec-type", "ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "128",
            "--spec-ngram-simple-size-n", "8", "--spec-ngram-simple-size-m", "384",
        ], 8192, 1024, 0.0),
        ("ngram-simple(n=8, m=512) -> DSpark7 [ub=1024]", [
            "--spec-type", "ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "128",
            "--spec-ngram-simple-size-n", "8", "--spec-ngram-simple-size-m", "512",
        ], 8192, 1024, 0.0),
        ("ngram-simple(n=12, m=512) -> DSpark7 [ub=1024]", [
            "--spec-type", "ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "128",
            "--spec-ngram-simple-size-n", "12", "--spec-ngram-simple-size-m", "512",
        ], 8192, 1024, 0.0),
        ("ngram-simple(n=12, m=768) -> DSpark7 [ub=1024]", [
            "--spec-type", "ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "128",
            "--spec-ngram-simple-size-n", "12", "--spec-ngram-simple-size-m", "768",
        ], 8192, 1024, 0.0),
        ("ngram-simple(n=12, m=1024) -> DSpark7 [ub=2048]", [
            "--spec-type", "ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "128",
            "--spec-ngram-simple-size-n", "12", "--spec-ngram-simple-size-m", "1024",
        ], 8192, 2048, 0.0),
        ("ngram-map-k(n=12, m=512) -> DSpark7 [ub=1024]", [
            "--spec-type", "ngram-map-k,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "128",
            "--spec-ngram-map-k-size-n", "12", "--spec-ngram-map-k-size-m", "512",
        ], 8192, 1024, 0.0),
        ("ngram-map-k4v(n=12, m=512) -> DSpark7 [ub=1024]", [
            "--spec-type", "ngram-map-k4v,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "128",
            "--spec-ngram-map-k4v-size-n", "12", "--spec-ngram-map-k4v-size-m", "512",
        ], 8192, 1024, 0.0),
        # Also test 65K full PHOTON server context on ngram-simple(n=12, m=512) + probabilistic temp=1.0!
        ("ngram-simple(n=12, m=512) -> DSpark7 [64K, t=0.0]", [
            "--spec-type", "ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "128",
            "--spec-ngram-simple-size-n", "12", "--spec-ngram-simple-size-m", "512",
        ], 65536, 1024, 0.0),
        ("ngram-simple(n=12, m=512) -> prob-DSp7 [64K, t=1.0]", [
            "--spec-type", "ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "128",
            "--spec-draft-sampling", "probabilistic",
            "--spec-ngram-simple-size-n", "12", "--spec-ngram-simple-size-m", "512",
        ], 65536, 1024, 1.0),
    ]

    for lbl, sargs, ctx, ub, tval in configs:
        results.append(bench_one(lbl, sargs, tasks, n_ctx=ctx, ubatch=ub, temp=tval))

    out_path = os.path.join(BENCH_DIR, "phase6_v4_exact_ngram.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSAVED EXACT NGRAM BREAKTHROUGH REPORT TO {out_path}", flush=True)


if __name__ == "__main__":
    main()
