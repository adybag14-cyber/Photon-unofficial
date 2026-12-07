"""PHOTON v4 GPU Backend Sampling (-bs) Breakthrough Test!
Eliminates 537 MB/step PCIe D2H logit transfers (512 x 262,144 x 4B) and 134M-float CPU sampling!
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

from bench_v4_exact_ngram import build_full_tasks
from bench_v4_hyper_cascade import (
    DRAFT_Q4,
    LLAMA_SERVER,
    MODEL_IQ3,
    get_json,
    get_vram_mib,
    kill_llama,
    make_prompt,
    post_json,
    wait_up,
)


def bench_bs(
    label: str,
    spec_args: List[str],
    tasks: List[Dict[str, Any]],
    n_ctx: int = 8192,
    ubatch: int = 1024,
    kv_type: str = "f16",
    temp: float = 0.0,
) -> Dict[str, Any]:
    port = 18159
    cmd = [
        LLAMA_SERVER, "-m", MODEL_IQ3, "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "99", "-c", str(n_ctx), "-np", "1", "-b", str(max(2048, ubatch)), "-ub", str(ubatch),
        "-fa", "on", "-ctk", kv_type, "-ctv", kv_type, "--no-warmup", "--slots",
    ] + spec_args
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out: Dict[str, Any] = {"label": label, "tasks": {}}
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
                "seed": 42,
                "cache_prompt": False,
                "stop": t["stop"],
            }
            if temp <= 0.0:
                payload["top_k"] = 1
            r = post_json(port, "/completion", payload, timeout=180.0)
            tim = r.get("timings", {}) or {}
            txt = str(r.get("content", ""))
            tps = float(tim.get("predicted_per_second", 0.0))
            pred_n = int(tim.get("predicted_n", 0))
            pred_ms = float(tim.get("predicted_ms", 0.0))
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
                "pred_ms": round(pred_ms, 1),
                "draft_n": dn,
                "draft_acc": da,
                "acc_pct": round(acc, 1),
                "pass": ok,
            }
        out["pass_score"] = f"{passes}/{len(tasks)}"
        out["coding_mean_tps"] = round(sum(coding_tps) / max(1, len(coding_tps)), 1)
        out["coding_peak_tps"] = round(max(coding_tps) if coding_tps else 0.0, 1)
        out["novel_tps"] = out["tasks"]["novel_algorithm_scratch"]["decode_tps"]
        print(
            f"[{label:56s}] PEAK={out['coding_peak_tps']:7.1f} | MEAN={out['coding_mean_tps']:6.1f} | "
            f"NOVEL={out['novel_tps']:5.1f} | {out['pass_score']} | VRAM={out['vram_mib']:.0f}MiB",
            flush=True,
        )
        for tn, tv in out["tasks"].items():
            eff_ver = (tv["draft_n"] / max(1e-3, tv["pred_ms"] / 1000.0)) if tv["pred_ms"] > 0 else 0.0
            print(
                f"    - {tn:28s}: {tv['decode_tps']:7.1f} tok/s ({tv['out_tok']:4d}t, acc={tv['acc_pct']:5.1f}%, ver={eff_ver:6.0f}t/s, pass={tv['pass']})",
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
        ("BS-1: -bs ngram-simple(16, 512) -> DSpark5 [t=0.0]", [
            "-bs", "--spec-type", "ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "5", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "1024",
            "--spec-ngram-simple-size-n", "16", "--spec-ngram-simple-size-m", "512",
        ], 8192, 1024, "f16", 0.0),
        ("BS-2: -bs ngram-simple(16, 768) -> DSpark5 [t=0.0]", [
            "-bs", "--spec-type", "ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "5", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "1024",
            "--spec-ngram-simple-size-n", "16", "--spec-ngram-simple-size-m", "768",
        ], 8192, 1024, "f16", 0.0),
        ("BS-3: -bs ngram-simple(16, 512) -> DSpark7 [t=0.0]", [
            "-bs", "--spec-type", "ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "1024",
            "--spec-ngram-simple-size-n", "16", "--spec-ngram-simple-size-m", "512",
        ], 8192, 1024, "f16", 0.0),
        ("BS-4: -bs ngram-simple(16, 384) -> DSpark5 [t=0.0]", [
            "-bs", "--spec-type", "ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "5", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "1024",
            "--spec-ngram-simple-size-n", "16", "--spec-ngram-simple-size-m", "384",
        ], 8192, 1024, "f16", 0.0),
        ("BS-5: -bs ngram-simple(16, 512) -> DSpark5 [64K, f16, t=0]", [
            "-bs", "--spec-type", "ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "5", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "1024",
            "--spec-ngram-simple-size-n", "16", "--spec-ngram-simple-size-m", "512",
        ], 65536, 1024, "f16", 0.0),
        ("BS-6: -bs ngram-simple(16, 512) -> DSpark5 [64K, q8_0, t=0]", [
            "-bs", "--spec-type", "ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "5", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "1024",
            "--spec-ngram-simple-size-n", "16", "--spec-ngram-simple-size-m", "512",
        ], 65536, 1024, "q8_0", 0.0),
        ("BS-7: -bs ngram-simple(16, 512) -> prob-DSp5 [64K, t=1.0]", [
            "-bs", "--spec-type", "ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "5", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "1024",
            "--spec-draft-sampling", "probabilistic",
            "--spec-ngram-simple-size-n", "16", "--spec-ngram-simple-size-m", "512",
        ], 65536, 1024, "f16", 1.0),
        ("BS-8: -bs ngram-simple(16, 512) -> prob-DSp7 [64K, t=1.0]", [
            "-bs", "--spec-type", "ngram-simple,draft-dspark", "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", "--spec-draft-n-ubatch", "1024",
            "--spec-draft-sampling", "probabilistic",
            "--spec-ngram-simple-size-n", "16", "--spec-ngram-simple-size-m", "512",
        ], 65536, 1024, "f16", 1.0),
    ]

    for lbl, sargs, ctx, ub, kv, tval in configs:
        results.append(bench_bs(lbl, sargs, tasks, n_ctx=ctx, ubatch=ub, kv_type=kv, temp=tval))

    out_path = os.path.join(BENCH_DIR, "phase6_v4_backend_sampling.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSAVED BACKEND SAMPLING REPORT TO {out_path}", flush=True)


if __name__ == "__main__":
    main()
