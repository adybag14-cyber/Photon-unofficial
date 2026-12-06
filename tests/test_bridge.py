"""Smoke test for native photon_bridge.dll on Inkling-2-Mini-UD-Q4_K_XL.gguf."""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from photon.bridge import LlamaModel

MODEL_PATH = r"C:\Users\adyba\Downloads\Inkling-2-Mini-UD-Q4_K_XL.gguf"


def main():
    m = LlamaModel(MODEL_PATH, n_gpu_layers=-1)
    print("MODEL INFO:", m.info)

    for swa_full in (False, True):
        ctx = m.create_context(n_ctx=2048, n_batch=2048, n_ubatch=512, flash_attn=1, swa_full=swa_full)
        print(f"n_ctx=2048 swa_full={swa_full} -> CUDA KV MiB: {ctx.cuda_kv_mib:.2f} (CPU: {ctx.cpu_kv_mib:.2f})")
        for line in ctx.init_log().splitlines():
            if "KV" in line or "CUDA0" in line:
                print("  ", line)
        if not swa_full:
            ctx.close()

    # Keep swa_full=True ctx for generation test
    prompt = (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>Reply with ONLY the exact Python line: print(\"moon cedar\")<|end_message|>"
        "<|message_model|><|content_text|>"
    )
    toks = m.tokenize(prompt, add_special=True, parse_special=True)
    print("Prompt tokens:", len(toks))

    pf_ms = ctx.prefill_tokens(toks, pos_start=0, need_last_logits=True)
    gen, dec_ms = ctx.decode_loop(pos_start=len(toks), max_new_tokens=32, temp=0.0)
    tps = (max(1, len(gen) - 1) / (dec_ms / 1000.0)) if dec_ms > 0 else 0.0
    print(f"Token prefill: {pf_ms:.1f} ms | Decode: {len(gen)} tok in {dec_ms:.1f} ms ({tps:.1f} tok/s)")
    print("Output:", repr(m.detokenize(gen)))

    # Verify continuous embd prefill (PHOTON soft-latent prefix + tokens!)
    ctx.clear_kv()
    fake_latents = np.zeros((4, m.info.n_embd), dtype=np.float32)
    embd_ms = ctx.prefill_embd(fake_latents, pos_start=0, need_last_logits=False)
    pf2_ms = ctx.prefill_tokens(toks, pos_start=4, need_last_logits=True)
    gen2, _ = ctx.decode_loop(pos_start=4 + len(toks), max_new_tokens=24, temp=0.0)
    print(f"Mixed embd+token prefill OK! embd_ms={embd_ms:.1f}ms, tok_ms={pf2_ms:.1f}ms")
    print("Output2:", repr(m.detokenize(gen2)))

    ctx.close()
    m.close()


if __name__ == "__main__":
    main()
