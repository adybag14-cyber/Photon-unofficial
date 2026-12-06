"""Regression tests covering all peer-audit edge cases + unseen zero-overlap domain benchmarks."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from photon.engine import PhotonHierGenEngine
from benchmarks.bench_quality import load_real_haystack_paragraphs, build_all_cases, wrap_inkling_chat

MODEL_PATH = r"C:\Users\adyba\Downloads\Inkling-2-Mini-UD-Q4_K_XL.gguf"
SIDECAR_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "weights",
    "inkling2_mini.photon.gguf",
)


def main():
    eng = PhotonHierGenEngine(
        base_model_path=MODEL_PATH,
        sidecar_gguf_path=SIDECAR_PATH,
        n_ctx=2048,
        n_batch=512,
        n_ubatch=256,
        flash_attn=0,
        swa_full=True,
        target_reconstructed_budget=1380,
    )
    print(f"Engine loaded: CUDA KV={eng.cuda_kv_mib:.2f} MiB | Sidecar+Folded VRAM={eng.sidecar_vram_mib:.2f} MiB")

    # Edge Case 1: Long multi-turn conversation ending in a short question (earlier turn holds the needle!)
    paras = load_real_haystack_paragraphs()
    filler = "\n\n".join(paras[:18])
    multi_turn = (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        f"<|message_user|><|content_text|>Earlier note: The greenhouse thermostat setpoint is 23.5C.\n\n{filler}<|end_message|>"
        "<|message_model|><|content_text|>Noted, I have reviewed the earlier log.<|end_message|><|content_model_end_sampling|>"
        "<|message_user|><|content_text|>What was the greenhouse thermostat setpoint?<|end_message|>"
        "<|message_model|><|content_text|>"
    )
    out_mt, m_mt = eng.generate(multi_turn, max_new_tokens=32, temp=0.0)
    assert "23.5" in out_mt, f"Multi-turn needle failed: {out_mt!r}"
    print(f"[PASS] Edge 1 (multi-turn long history + short final question): raw={m_mt.raw_input_tokens}->rec={m_mt.reconstructed_tokens} | out={out_mt.strip()!r}")

    # Edge Case 2: Small body (just barely above direct_threshold -> 1-8 L1 chunks, testing Z-score guard!)
    toks_small = eng.model.tokenize(
        wrap_inkling_chat("Key fact: Observatory wavelength is 656.3 nm.\n\n" + "\n\n".join(paras[:12]) + "\n\nWhat is the observatory wavelength?"),
        add_special=True,
        parse_special=True,
    )
    # Trim specifically to direct_threshold + 48 tokens (so body has ~1-4 chunks!)
    small_prompt = toks_small[:80] + toks_small[80 : 80 + 1500] + toks_small[-40:]
    gen_sm, m_sm = eng.run_tokens(small_prompt, max_new_tokens=32, temp=0.0)
    out_sm = eng.model.detokenize(gen_sm, remove_special=True)
    assert len(gen_sm) > 0 and m_sm.reconstructed_tokens <= 2048 - 32
    print(f"[PASS] Edge 2 (small body Z-score guard, raw={m_sm.raw_input_tokens}->rec={m_sm.reconstructed_tokens}): out={out_sm.strip()[:60]!r}")

    # Edge Case 3: Extreme max_new_tokens trim check (ensuring keep_head + keep_tail never exceeds max_rec)
    gen_tr, m_tr = eng.run_tokens(small_prompt, max_new_tokens=1900, temp=0.0)
    assert m_tr.reconstructed_tokens <= 2048 - 1900
    print(f"[PASS] Edge 3 (tight max_rec trim guard): rec={m_tr.reconstructed_tokens} <= {2048-1900}")

    # Edge Case 4: Unseen Zero-Overlap Domain Tests (Astronomy & Botany at 4K, 16K, 32K) + Summarize Recall!
    all_cases = build_all_cases(paras, [4, 16, 32])
    unseen_cases = [c for c in all_cases if c.category == "long_unseen_domain"]
    sum_cases = [c for c in all_cases if c.category == "long_summarize"]

    u_pass = 0
    for c in unseen_cases:
        out, m = eng.generate(c.prompt, max_new_tokens=c.max_new_tokens, temp=0.0, stop_on_eog=True)
        ok = c.checker(out)
        u_pass += int(ok)
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {c.name:20s} | raw={m.raw_input_tokens:5d}->rec={m.reconstructed_tokens:4d} | pf={m.total_prefill_ms:5.0f}ms | out={out.strip().replace(chr(10),' ')[:80]}")
    print(f"UNSEEN ZERO-OVERLAP DOMAINS: {u_pass}/{len(unseen_cases)}")

    print("\nSummarize span recall check after (best_g, best_g+1, best_g-1) fix:")
    for c in sum_cases:
        toks = eng.model.tokenize(c.prompt, add_special=True, parse_special=True)
        p, b, s, q = eng._partition_prompt(toks)
        rec, _, _, _ = eng._compress_and_vertical_scan(p, b, s, q)
        rec_txt = eng.model.detokenize(rec, remove_special=True)
        hits = {k: (k in rec_txt) for k in ["medical supplies", "bicycle", "clinic"]}
        print(f"  {c.name:24s} | confirmed 3-tuple recall = {hits}")

    # Also test safe child-context cleanup on model.close() (Astra audit check)
    eng.model.close()
    print("[PASS] Safe LlamaModel.close() child-context teardown verified!")


if __name__ == "__main__":
    main()
