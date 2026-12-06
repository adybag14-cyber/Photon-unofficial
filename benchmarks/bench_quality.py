"""Comprehensive Quality Benchmark Suite matching & exceeding kiyo_shin's Note Part 1 & Part 2.

Tests BOTH Baseline Transformer (full context) and Unofficial PHOTON (fixed 384 MiB KV cache) on:
  1. Short-context parity:
     - Code generation & editing (Python functions + Part 1's `print("moon cedar")` edit)
     - Math reasoning (GSM8K-style multi-step arithmetic)
     - Japanese conversation / instruction following
  2. Long-context (4K, 16K, and 32K tokens, with realistic FineWeb-Edu prose haystacks — NOT trivial repeated filler!):
     - Single-key retrieval (start / middle / end — including Part 1's MAPLE-SEVEN!)
     - Multi-key retrieval (2-3 scattered keys across document)
     - Similar-info disambiguation (DRAFT vs CONFIRMED, Japanese query <-> English document!) [Note Part 2: 0/9]
     - Long-context summarization (confirmed 3-tuple: Cargo, Courier, Destination; Japanese query <-> English doc!) [Note Part 2: 0/9]
     - Cross-entity information synthesis (NORTH's cargo + SOUTH's destination; Japanese query <-> English doc!) [Note Part 2: 2/9]
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import random
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import pyarrow.parquet as pq
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from photon.bridge import LlamaModel
from photon.engine import PhotonHierGenEngine

DEFAULT_MODEL = r"C:\Users\adyba\Downloads\Inkling-2-Mini-UD-Q4_K_XL.gguf"
DEFAULT_SIDECAR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "weights",
    "inkling2_mini.photon.gguf",
)


def wrap_inkling_chat(user_content: str, effort: float = 0.0) -> str:
    eff_str = "0" if effort == 0.0 else str(effort)
    return (
        f"<|message_system|><|content_text|>Thinking effort level: {eff_str}<|end_message|>"
        f"<|message_user|><|content_text|>{user_content}<|end_message|>"
        f"<|message_model|><|content_text|>"
    )


def load_real_haystack_paragraphs(min_chars: int = 300, max_paras: int = 400) -> List[str]:
    """Load real natural-language English prose paragraphs from local FineWeb-Edu cache (unseen slice)."""
    hub = os.path.expanduser("~/.cache/huggingface/hub")
    files = sorted(glob.glob(os.path.join(hub, "datasets--HuggingFaceFW--fineweb-edu", "snapshots", "**", "*.parquet"), recursive=True))
    paras: List[str] = []
    # Use the LAST parquet file so haystack prose is strictly disjoint from training documents!
    src_file = files[-1] if files else None
    if src_file:
        tbl = pq.read_table(src_file, columns=["text"]).slice(2000, 500)
        for txt in tbl["text"].to_pylist():
            if not isinstance(txt, str):
                continue
            for p in txt.split("\n\n"):
                p = p.strip()
                if len(p) >= min_chars:
                    paras.append(p[:900])
                    if len(paras) >= max_paras:
                        return paras
    # Fallback realistic paragraphs if parquet unavailable
    while len(paras) < max_paras:
        paras.append(
            f"Historical survey note #{len(paras)}: Regional meteorological stations recorded seasonal "
            "variations in barometric pressure, coastal wind vectors, and watershed accumulation across "
            "temperate basins throughout the late twentieth century."
        )
    return paras


def build_haystack_with_inserts(
    paras: List[str],
    target_chars: int,
    inserts: List[Tuple[float, str]],
    seed: int,
) -> str:
    """Build a realistic multi-thousand-token document with facts injected at specified relative positions [0.0..1.0]."""
    rng = random.Random(seed)
    chosen: List[str] = []
    total = 0
    idx = rng.randint(0, max(0, len(paras) - 1))
    while total < target_chars:
        p = paras[idx % len(paras)]
        chosen.append(p)
        total += len(p) + 2
        idx += 1

    # Insert facts at requested relative fractional positions
    for frac, fact in sorted(inserts, key=lambda x: x[0], reverse=True):
        pos = max(0, min(len(chosen), int(round(frac * len(chosen)))))
        chosen.insert(pos, fact)

    return "\n\n".join(chosen)


@dataclass
class BenchCase:
    category: str
    name: str
    prompt: str
    max_new_tokens: int
    checker: Callable[[str], bool]
    expected_desc: str


def build_all_cases(paras: List[str], long_scales: List[int]) -> List[BenchCase]:
    cases: List[BenchCase] = []

    # ---- 1. Short-context parity (Code, Math, Japanese) ----
    cases.append(BenchCase(
        category="short_code",
        name="part1_moon_cedar_edit",
        prompt=wrap_inkling_chat(
            'Here is a Python program:\n```python\nprint("hello world!")\n```\n'
            'じゃあ表示する文字列だけ moon cedar に変えて。ファイルは作らず、コードだけ。'
        ),
        max_new_tokens=64,
        checker=lambda out: 'print("moon cedar")' in out or "print('moon cedar')" in out,
        expected_desc='print("moon cedar")',
    ))
    cases.append(BenchCase(
        category="short_code",
        name="python_is_palindrome",
        prompt=wrap_inkling_chat(
            "Write a Python function `def is_palindrome(s: str) -> bool:` that returns True if `s` reads the same "
            "forwards and backwards (case-insensitive, ignoring spaces). Output only the Python function."
        ),
        max_new_tokens=128,
        checker=lambda out: _check_python_fn(out, "is_palindrome", [("Race car", True), ("hello", False), ("A man a plan", False), ("level", True)]),
        expected_desc="valid is_palindrome function",
    ))
    cases.append(BenchCase(
        category="short_code",
        name="python_two_sum",
        prompt=wrap_inkling_chat(
            "Write a Python function `def two_sum(nums, target):` returning a tuple `(i, j)` of two distinct indices "
            "such that `nums[i] + nums[j] == target`. Output only the Python function."
        ),
        max_new_tokens=160,
        checker=lambda out: _check_two_sum(out),
        expected_desc="valid two_sum function",
    ))
    cases.append(BenchCase(
        category="short_math",
        name="gsm8k_apples",
        prompt=wrap_inkling_chat(
            "A store has 48 apples. It sells 15 apples in the morning and receives a shipment of 27 more apples "
            "in the afternoon, then sells 19 apples in the evening. How many apples are left? Reply with just the final number."
        ),
        max_new_tokens=48,
        checker=lambda out: _has_number(out, "41"),
        expected_desc="41",
    ))
    cases.append(BenchCase(
        category="short_math",
        name="gsm8k_trains",
        prompt=wrap_inkling_chat(
            "A train travels at 85 km/h for 3 hours, then slows to 60 km/h for 2 hours. "
            "What is the total distance traveled in km? Reply with just the final number."
        ),
        max_new_tokens=48,
        checker=lambda out: _has_number(out, "375"),
        expected_desc="375",
    ))
    cases.append(BenchCase(
        category="short_math",
        name="gsm8k_boxes",
        prompt=wrap_inkling_chat(
            "Each crate holds 14 books and costs 12 dollars. If a library buys 9 crates and gets a 18 dollar discount "
            "on the total order, how much does it pay in dollars? Reply with just the final number."
        ),
        max_new_tokens=48,
        checker=lambda out: _has_number(out, "90"),
        expected_desc="90",
    ))
    cases.append(BenchCase(
        category="short_ja",
        name="ja_capital_and_count",
        prompt=wrap_inkling_chat("日本の首都を1語で答え、続けて「OK」と書いてください。"),
        max_new_tokens=48,
        checker=lambda out: ("東京" in out) and ("OK" in out),
        expected_desc="東京 & OK",
    ))
    cases.append(BenchCase(
        category="short_ja",
        name="ja_json_extract",
        prompt=wrap_inkling_chat(
            '次の文から名前と年齢をJSON形式 {"name": "...", "age": 数値} だけで出力してください: '
            '「佐藤花子さんは今年29歳になり、大阪で働いています。」'
        ),
        max_new_tokens=64,
        checker=lambda out: ("佐藤花子" in out) and ("29" in out),
        expected_desc="佐藤花子 & 29",
    ))

    # ---- 2. Long-context benchmarks across requested token scales (e.g. 4K, 16K, 32K) ----
    # Roughly 4.1 chars per token on FineWeb-Edu prose
    for scale_k in long_scales:
        target_chars = int(scale_k * 1000 * 4.1)

        # (A) Single-key retrieval: Start, Middle, End
        for pos_name, frac, code in [
            ("start", 0.05, "MAPLE-SEVEN"),
            ("middle", 0.50, "CEDAR-NINE42"),
            ("end", 0.92, "ORBIT-DELTA7"),
        ]:
            doc = build_haystack_with_inserts(
                paras,
                target_chars,
                [(frac, f"[ARCHIVE RECORD] The official archive access label is {code}. Keep this label for verification.")],
                seed=100 + scale_k * 10 + int(frac * 100),
            )
            q = f"{doc}\n\nWhat is the archive access label mentioned in the document above? Reply with just the label."
            cases.append(BenchCase(
                category="long_single_key",
                name=f"single_{scale_k}k_{pos_name}",
                prompt=wrap_inkling_chat(q),
                max_new_tokens=48,
                checker=lambda out, c=code: c in out,
                expected_desc=code,
            ))

        # (B) Multi-key retrieval (2 codes at distant positions)
        k_alpha, k_beta = f"K{scale_k}1492831", f"K{scale_k}7730519"
        doc = build_haystack_with_inserts(
            paras,
            target_chars,
            [
                (0.18, f"[SECTOR LOG] Confirmed reference code for ALPHA station: {k_alpha}."),
                (0.78, f"[SECTOR LOG] Confirmed reference code for OMEGA station: {k_beta}."),
            ],
            seed=200 + scale_k,
        )
        q = f"{doc}\n\nALPHAとOMEGAの両方の参照コードだけを返してください。"
        cases.append(BenchCase(
            category="long_multi_key",
            name=f"multi_{scale_k}k",
            prompt=wrap_inkling_chat(q),
            max_new_tokens=96,
            checker=lambda out, a=k_alpha, b=k_beta: (a in out) and (b in out),
            expected_desc=f"{k_alpha} & {k_beta}",
        ))

        # (C) Similar-info disambiguation (Note Part 2: 0/9 -> Japanese query, English Draft vs Confirmed!)
        draft_k, conf_k = f"D83914{scale_k:02d}32", f"K96292{scale_k:02d}31"
        other_k = f"K55103{scale_k:02d}88"
        doc = build_haystack_with_inserts(
            paras,
            target_chars,
            [
                (0.22, f"[DISPATCH ENTRY]\nStatus: DRAFT (preliminary, do not use)\nSector: EAST\nDispatch Code: {draft_k}"),
                (0.55, f"[DISPATCH ENTRY]\nStatus: CONFIRMED (final approved)\nSector: WEST\nDispatch Code: {other_k}"),
                (0.76, f"[DISPATCH ENTRY]\nStatus: CONFIRMED (final approved)\nSector: EAST\nDispatch Code: {conf_k}"),
            ],
            seed=300 + scale_k,
        )
        q = f"{doc}\n\n下書きを無視し、確定したEASTのコードだけを返してください。"
        cases.append(BenchCase(
            category="long_disambig",
            name=f"disambig_east_{scale_k}k",
            prompt=wrap_inkling_chat(q),
            max_new_tokens=64,
            checker=lambda out, ck=conf_k, dk=draft_k: (ck in out) and (dk not in out),
            expected_desc=f"{conf_k} (not {draft_k})",
        ))

        # Second disambiguation case (completely different domain: server build ID, superseded vs active)
        old_id, cur_id = f"REL-OLD-{scale_k}19", f"REL-ACT-{scale_k}84"
        doc2 = build_haystack_with_inserts(
            paras,
            target_chars,
            [
                (0.30, f"[RELEASE NOTE]\nEnvironment: PRODUCTION-TOKYO\nState: DRAFT / SUPERSEDED\nBuild ID: {old_id}"),
                (0.72, f"[RELEASE NOTE]\nEnvironment: PRODUCTION-TOKYO\nState: CONFIRMED / ACTIVE\nBuild ID: {cur_id}"),
            ],
            seed=350 + scale_k,
        )
        q2 = f"{doc2}\n\n下書きや古い情報を無視し、確定して有効なPRODUCTION-TOKYOのBuild IDだけを返してください。"
        cases.append(BenchCase(
            category="long_disambig",
            name=f"disambig_release_{scale_k}k",
            prompt=wrap_inkling_chat(q2),
            max_new_tokens=48,
            checker=lambda out, ck=cur_id, dk=old_id: (ck in out) and (dk not in out),
            expected_desc=f"{cur_id} (not {old_id})",
        ))

        # (D) Long-context summarization (Note Part 2: 0/9 -> Japanese query, English scattered confirmed + draft!)
        doc_sum = build_haystack_with_inserts(
            paras,
            target_chars,
            [
                (0.15, "[SHIPMENT MEMO - DRAFT]\nStatus: DRAFT (cancelled)\nCargo: jewelry\nCourier: truck\nDestination: harbor"),
                (0.38, "[SHIPMENT UPDATE - CONFIRMED]\nStatus: CONFIRMED\nCargo: medical supplies"),
                (0.62, "[SHIPMENT UPDATE - CONFIRMED]\nStatus: CONFIRMED\nCourier: bicycle"),
                (0.84, "[SHIPMENT UPDATE - CONFIRMED]\nStatus: CONFIRMED\nDestination: clinic"),
            ],
            seed=400 + scale_k,
        )
        q_sum = (
            f"{doc_sum}\n\n"
            "下書きを無視して、確定した積荷・配送手段・届け先の3点だけを簡潔に箇条書きで要約してください。"
        )
        cases.append(BenchCase(
            category="long_summarize",
            name=f"summarize_shipment_{scale_k}k",
            prompt=wrap_inkling_chat(q_sum),
            max_new_tokens=192,
            checker=lambda out: (
                ("medical" in out.lower() or "医療" in out)
                and ("bicycle" in out.lower() or "自転車" in out)
                and ("clinic" in out.lower() or "診療所" in out or "クリニック" in out)
                and ("jewelry" not in out.lower() and "宝飾" not in out)
            ),
            expected_desc="medical supplies + bicycle + clinic (no jewelry)",
        ))

        # (E) Cross-entity information synthesis (Note Part 2: 2/9 -> NORTH cargo + SOUTH destination, with key distractors!)
        nk, sk = f"K30126{scale_k:02d}57", f"K70859{scale_k:02d}46"
        doc_syn = build_haystack_with_inserts(
            paras,
            target_chars,
            [
                (0.14, f"[SECTOR DIRECTORY]\nSector: NORTH\nAccess Key: {nk}"),
                (0.32, "[LOGISTICS LEDGER]\nSector: NORTH\nStatus: CONFIRMED\nCargo: medical supplies\nDestination: warehouse"),
                (0.58, f"[SECTOR DIRECTORY]\nSector: SOUTH\nAccess Key: {sk}"),
                (0.81, "[LOGISTICS LEDGER]\nSector: SOUTH\nStatus: CONFIRMED\nCargo: solar panels\nDestination: a clinic"),
            ],
            seed=500 + scale_k,
        )
        q_syn = (
            f"{doc_syn}\n\n"
            "キーは含めず、NORTHの積荷とSOUTHの届け先だけを組み合わせて返してください。"
        )
        cases.append(BenchCase(
            category="long_synthesis",
            name=f"synthesis_ns_{scale_k}k",
            prompt=wrap_inkling_chat(q_syn),
            max_new_tokens=96,
            checker=lambda out, nkey=nk, skey=sk: (
                ("medical" in out.lower() or "医療" in out)
                and ("clinic" in out.lower() or "診療所" in out or "クリニック" in out)
                and (nkey not in out)
                and (skey not in out)
            ),
            expected_desc="Cargo: medical supplies & Destination: clinic (no keys)",
        ))

        # (F) Completely Unseen Zero-Overlap Domain Tests (astronomy & botany - ZERO words in bilingual training!)
        # Tests true generalization of PHOTON vertical scanning outside any bilingual training vocabulary.
        doc_astro = build_haystack_with_inserts(
            paras,
            target_chars,
            [
                (0.24, "[OBSERVATORY LOG - OBSOLETE]\nTelescope: Keck-II\nTarget Exoplanet: Kepler-442b\nSpectrograph Filter: B-band\nObserver: Dr. Morales"),
                (0.74, "[OBSERVATORY LOG - FINAL VERIFIED]\nTelescope: Subaru-8m\nTarget Exoplanet: TRAPPIST-1e\nSpectrograph Filter: H-alpha\nObserver: Dr. Takahashi"),
            ],
            seed=600 + scale_k,
        )
        q_astro = (
            f"{doc_astro}\n\n"
            "Ignore the obsolete observatory log. For the final verified observation, what are the Telescope, "
            "Target Exoplanet, and Spectrograph Filter? Reply concisely with only those three values."
        )
        cases.append(BenchCase(
            category="long_unseen_domain",
            name=f"unseen_astro_{scale_k}k",
            prompt=wrap_inkling_chat(q_astro),
            max_new_tokens=96,
            checker=lambda out: (
                ("subaru" in out.lower())
                and ("trappist-1e" in out.lower())
                and ("h-alpha" in out.lower())
                and ("keck" not in out.lower())
            ),
            expected_desc="Subaru-8m + TRAPPIST-1e + H-alpha (not Keck-II)",
        ))

        doc_botany = build_haystack_with_inserts(
            paras,
            target_chars,
            [
                (0.19, "[FIELD HERBARIUM - SPECIMEN A]\nSpecies: Rhododendron yakushimanum\nElevation: 1620m\nSoil pH: 4.8"),
                (0.68, "[FIELD HERBARIUM - SPECIMEN B]\nSpecies: Cryptomeria japonica\nElevation: 940m\nSoil pH: 5.6"),
            ],
            seed=650 + scale_k,
        )
        q_botany = (
            f"{doc_botany}\n\n"
            "Combine the Elevation of Rhododendron yakushimanum and the Soil pH of Cryptomeria japonica. "
            "Reply concisely with just those two numbers."
        )
        cases.append(BenchCase(
            category="long_unseen_domain",
            name=f"unseen_botany_{scale_k}k",
            prompt=wrap_inkling_chat(q_botany),
            max_new_tokens=64,
            checker=lambda out: ("1620" in out) and ("5.6" in out) and ("940" not in out) and ("4.8" not in out),
            expected_desc="1620m & 5.6 (not 940 / 4.8)",
        ))

    return cases


def _has_number(out: str, target: str) -> bool:
    nums = re.findall(r"-?\d+", out)
    return bool(nums) and nums[-1] == target


def _extract_code(out: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", out, re.S)
    return m.group(1) if m else out


def _run_python_sandboxed(code: str, harness: str, timeout_s: float = 3.0) -> bool:
    """Execute generated code in an isolated child Python process with a strict timeout (never in-process exec!)."""
    script = f"{code}\n\n{harness}\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _check_python_fn(out: str, fn_name: str, tests: List[Tuple[str, bool]]) -> bool:
    code = _extract_code(out)
    harness = (
        f"assert callable({fn_name})\n"
        f"for inp, exp in {tests!r}:\n"
        f"    assert bool({fn_name}(inp)) == exp\n"
    )
    return _run_python_sandboxed(code, harness)


def _check_two_sum(out: str) -> bool:
    code = _extract_code(out)
    harness = (
        "assert callable(two_sum)\n"
        "res = two_sum([2, 7, 11, 15], 9)\n"
        "assert res is not None and len(res) == 2\n"
        "i, j = int(res[0]), int(res[1])\n"
        "assert i != j and [2, 7, 11, 15][i] + [2, 7, 11, 15][j] == 9\n"
    )
    return _run_python_sandboxed(code, harness)


def run_suite(model_path: str, sidecar_path: str, long_scales: List[int], out_json: str, swa_full: bool = False):
    paras = load_real_haystack_paragraphs()
    cases = build_all_cases(paras, long_scales)
    print(f"Prepared {len(cases)} benchmark cases across short + {long_scales}K long contexts")

    # 1. Run Unofficial PHOTON (fixed n_ctx=2048!)
    print("\n================ RUNNING UNOFFICIAL PHOTON ================")
    eng = PhotonHierGenEngine(
        base_model_path=model_path,
        sidecar_gguf_path=sidecar_path,
        n_ctx=2048,
        n_batch=512,
        n_ubatch=256,
        flash_attn=0,  # Exact dense attention (matched apples-to-apples with Baseline Transformer!)
        swa_full=True,  # Exact 384 MiB fixed buffer!
        target_reconstructed_budget=1380,
    )
    photon_results = []
    for c in cases:
        out, m = eng.generate(c.prompt, max_new_tokens=c.max_new_tokens, temp=0.0, stop_on_eog=True)
        ok = c.checker(out)
        photon_results.append({
            "category": c.category,
            "name": c.name,
            "pass": ok,
            "raw_tokens": m.raw_input_tokens,
            "rec_tokens": m.reconstructed_tokens,
            "prefill_ms": round(m.total_prefill_ms, 1),
            "output": out.strip()[:220],
            "expected": c.expected_desc,
        })
        tag = "PASS" if ok else "FAIL"
        print(
            f"  [{tag}] {c.category:15s} | {c.name:24s} | raw={m.raw_input_tokens:5d}->rec={m.reconstructed_tokens:4d} "
            f"| pf={m.total_prefill_ms:5.0f}ms | out={out.strip().replace(chr(10), ' ')[:85]}"
        )
    eng.close()
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Run Baseline Full-Context Transformer (llama.cpp)
    print("\n================ RUNNING BASELINE TRANSFORMER ================")
    model = LlamaModel(model_path, n_gpu_layers=-1)
    max_tok_needed = max(len(model.tokenize(c.prompt, add_special=True, parse_special=True)) + c.max_new_tokens for c in cases)
    ctx_size = ((max_tok_needed + 511) // 512) * 512
    print(f"  Allocating full-context baseline n_ctx={ctx_size} (swa_full={swa_full}, flash_attn=0)")
    ctx = model.create_context(n_ctx=ctx_size, n_batch=512, n_ubatch=256, flash_attn=0, swa_full=swa_full)
    print(f"  Baseline CUDA KV cache: {ctx.cuda_kv_mib:.2f} MiB")

    base_results = []
    for c in cases:
        toks = model.tokenize(c.prompt, add_special=True, parse_special=True)
        ctx.clear_kv()
        pf_ms = ctx.prefill_tokens(toks, pos_start=0, need_last_logits=True)
        gen, dec_ms = ctx.decode_loop(pos_start=len(toks), max_new_tokens=c.max_new_tokens, temp=0.0, stop_on_eog=True)
        out = model.detokenize(gen, remove_special=True, unparse_special=False)
        ok = c.checker(out)
        base_results.append({
            "category": c.category,
            "name": c.name,
            "pass": ok,
            "raw_tokens": len(toks),
            "prefill_ms": round(pf_ms, 1),
            "output": out.strip()[:220],
            "expected": c.expected_desc,
        })
        tag = "PASS" if ok else "FAIL"
        print(
            f"  [{tag}] {c.category:15s} | {c.name:24s} | raw={len(toks):5d} "
            f"| pf={pf_ms:6.0f}ms | out={out.strip().replace(chr(10), ' ')[:85]}"
        )

    ctx.close()
    model.close()

    # ---- Aggregate Summary Table by Category ----
    cats = list(dict.fromkeys(c.category for c in cases))
    print("\n================ QUALITY BENCHMARK SUMMARY ================")
    print(f"{'Category':18s} | {'Transformer':>12s} | {'PHOTON':>12s}")
    print("-" * 48)
    summary = {}
    tot_b = tot_p = tot_n = 0
    for cat in cats:
        b_ok = sum(1 for r in base_results if r["category"] == cat and r["pass"])
        p_ok = sum(1 for r in photon_results if r["category"] == cat and r["pass"])
        n = sum(1 for r in base_results if r["category"] == cat)
        tot_b += b_ok
        tot_p += p_ok
        tot_n += n
        summary[cat] = {"transformer": f"{b_ok}/{n}", "photon": f"{p_ok}/{n}"}
        print(f"{cat:18s} | {b_ok:5d} / {n:<4d} | {p_ok:5d} / {n:<4d}")
    print("-" * 48)
    print(f"{'TOTAL':18s} | {tot_b:5d} / {tot_n:<4d} | {tot_p:5d} / {tot_n:<4d}")

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "photon": photon_results, "baseline": base_results}, f, ensure_ascii=False, indent=2)
    print(f"\nSaved quality results -> {out_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--sidecar", default=DEFAULT_SIDECAR)
    parser.add_argument("--scales", default="4,16,32")
    parser.add_argument("--out", default=r"C:\Users\adyba\.gemini\antigravity\scratch\unofficial-photon\benchmarks\quality_results.json")
    args = parser.parse_args()
    scales = [int(x.strip()) for x in args.scales.split(",") if x.strip()]
    run_suite(args.model, args.sidecar, scales, args.out)
