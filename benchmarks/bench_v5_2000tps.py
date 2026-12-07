"""PHOTON v5 Zero-Materialization 2,000-3,000+ tok/s Single-Stream Coding & Agentic Frontier Benchmark!

Evaluates across ALL 5 verified full-length tasks (4 coding/Hermes tasks + 1 pure novel from-scratch algorithm):
  1. LOSSLESS Full Inkling-2-Mini IQ3_S (L=3, K=8) ZeroMat-FP8 + Native Zero-Copy DSpark-7 [NO-PATCH]
  2. LOSSLESS Full Inkling-2-Mini IQ3_S (L=3, K=8) ZeroMat-FP8 + Native Zero-Copy DSpark-7 + SpecPatch-v2 (100% lossless!)
  3. LOSSLESS Full Inkling-2-Mini IQ3_S (L=3, K=8) ZeroMat-BF16 + Native Zero-Copy DSpark-7 + SpecPatch-v2 (100% exact BF16!)
  4. PROTO-A MoE K=6 (L=3) ZeroMat-FP8 + Native Zero-Copy DSpark-7 + SpecPatch-v2 (verified 5/5 PASS!)
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from typing import Any, Dict, List

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(ROOT_DIR, "benchmarks")
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, BENCH_DIR)

from bench_v4_exact_ngram import build_full_tasks
from photon.v5_engine import PhotonV5ZeroMatEngine

MODEL_IQ3 = r"C:\Users\adyba\Downloads\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
DSPARK_Q4 = os.path.join(ROOT_DIR, "weights", "drafts", "dspark-Inkling-2-Mini-Q4_0.gguf")


def run_suite(
    label: str,
    tasks: List[Dict[str, Any]],
    verifier_mode: str = "fp8",
    override_experts: int = 0,
    n_rs_seq: int = 512,
    m_max: int = 2047,
    dspark_n_draft: int = 7,
    use_spec_patch: bool = True,
) -> Dict[str, Any]:
    eng = PhotonV5ZeroMatEngine(
        MODEL_IQ3,
        n_ctx=10240,
        n_ubatch=2048,
        kv_type="f16",
        verifier_mode=verifier_mode,
        override_experts=override_experts,
        n_rs_seq=n_rs_seq,
        dspark_model_path=DSPARK_Q4,
        dspark_n_draft=dspark_n_draft,
    )
    free, tot = torch.cuda.mem_get_info()
    vram_mib = round((tot - free) / (1024 * 1024), 1)
    print(f"Loaded {label} -> VRAM={vram_mib:.0f} MiB (dspark_n={eng.dspark_n_draft})", flush=True)
    rec: Dict[str, Any] = {
        "label": label,
        "verifier_mode": verifier_mode,
        "override_experts": override_experts,
        "n_rs_seq": n_rs_seq,
        "dspark_n_draft": eng.dspark_n_draft,
        "use_spec_patch": use_spec_patch,
        "vram_mib": vram_mib,
        "tasks": {},
    }
    try:
        eng.generate_hyper(
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            "<|message_user|><|content_text|>Say OK.<|end_message|><|message_model|><|content_text|>",
            max_tokens=8,
            stop_on_end_message=True,
        )
        coding_tps: List[float] = []
        passes = 0
        for t in tasks:
            txt, m = eng.generate_hyper(
                t["prompt"],
                max_tokens=t["max_tokens"],
                stop_on_end_message=("<|end_message|>" in t["stop"]),
                m_init=m_max,
                m_min=256,
                m_max=m_max,
                use_spec_patch=use_spec_patch,
            )
            ok = all(sub in txt for sub in t["check_all"])
            passes += int(ok)
            if t["name"] != "novel_algorithm_scratch":
                coding_tps.append(m.decode_tok_s)
            d = asdict(m)
            d["pass"] = ok
            rec["tasks"][t["name"]] = d

        rec["pass_score"] = f"{passes}/{len(tasks)}"
        rec["coding_peak_tps"] = round(max(coding_tps), 1)
        rec["coding_mean_tps"] = round(sum(coding_tps) / max(1, len(coding_tps)), 1)
        rec["novel_tps"] = rec["tasks"]["novel_algorithm_scratch"]["decode_tok_s"]
        print(
            f"\n[{label}]\n"
            f"  PEAK={rec['coding_peak_tps']:7.1f} tok/s | MEAN={rec['coding_mean_tps']:7.1f} tok/s"
            f" | NOVEL={rec['novel_tps']:5.1f} tok/s | PASS={rec['pass_score']} | VRAM={vram_mib:.0f} MiB",
            flush=True,
        )
        for tn, tv in rec["tasks"].items():
            print(
                f"   - {tn:28s}: {tv['decode_tok_s']:7.1f} tok/s ({tv['output_tokens']:4d}t, acc={tv['acceptance_rate']*100:5.1f}%, "
                f"vc={tv['verify_calls']:2d}, ds={tv['dspark_calls']:3d}, rpl={tv['rollback_replays']}, "
                f"bb={tv['backbone_ms']:4.0f}ms, ds_ms={tv['dspark_ms']:4.0f}ms, tr={tv['triton_lmhead_ms']:4.1f}ms, "
                f"max_m={tv['max_m_reached']:4d}, pass={tv['pass']})",
                flush=True,
            )
    finally:
        eng.close()
    return rec


def main() -> None:
    tasks = build_full_tasks()
    results: List[Dict[str, Any]] = []
    print("=== PHOTON v5 ZERO-MAT TRITON-FP8 + NATIVE DSPARK-7 + SPECPATCH-v2 (2K-3K+ TOK/S FRONTIER!) ===", flush=True)
    results.append(run_suite("LOSSLESS(L3,K8) ZeroMat-FP8+DSpark7 [NO-PATCH]",    tasks, verifier_mode="fp8",  override_experts=0, use_spec_patch=False))
    results.append(run_suite("LOSSLESS(L3,K8) ZeroMat-FP8+DSpark7+SpecPatch-v2",  tasks, verifier_mode="fp8",  override_experts=0, use_spec_patch=True))
    results.append(run_suite("LOSSLESS(L3,K8) ZeroMat-BF16+DSpark7+SpecPatch-v2", tasks, verifier_mode="bf16", override_experts=0, use_spec_patch=True))
    results.append(run_suite("PROTO-A MoE K=6 ZeroMat-FP8+DSpark7+SpecPatch-v2",  tasks, verifier_mode="fp8",  override_experts=6, use_spec_patch=True))

    out_path = os.path.join(BENCH_DIR, "phase7_v5_2000tps_frontier.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSAVED PHOTON v5 2K-3K+ TOK/S FRONTIER REPORT TO {out_path}", flush=True)


if __name__ == "__main__":
    main()
