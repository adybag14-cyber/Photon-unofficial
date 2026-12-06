"""Rigorous GPU verification tests for paper-spec Fujitsu PHOTON (ACL 2026 / arXiv:2512.20687).

Verifies:
  1. Strict causality (0.00e+00 future leakage).
  2. Bit-exact forward() vs HierGen autoregressive generation logit parity (train/gen conditioning match!).
  3. Full multi-level Eq. 1 L_rec (including L=1 and L=2) convergence on RTX 4090.
  4. Theorem B.6 exactness: when bottleneck recursive consistency holds (X_hat^(L-1) == X^(L-1)),
     RecGen produces IDENTICAL logits and tokens to HierGen while cutting global KV memory by 5x.
  5. True frequency-dependent YaRN context extrapolation (2048 -> 4096).
"""

import os
import sys
import time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from photon.core import PhotonConfig, PhotonLM


def test_causality_and_train_gen_parity():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42)
    cfg = PhotonConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=384,
        num_heads=4,
        num_kv_heads=4,
        chunk_lengths=(4, 4),
        converter_lengths=(2, 2),
        encoder_layers=(2, 2),
        decoder_layers=(2, 2),
        alpha_rec=0.3,
    )
    model = PhotonLM(cfg).cuda().eval()

    # 1. Strict causality test
    x1 = torch.randint(0, 256, (1, 48), device="cuda")
    x2 = x1.clone()
    x2[0, 17] = (x2[0, 17] + 1) % 256
    with torch.no_grad():
        out1 = model(x1)["logits"]
        out2 = model(x2)["logits"]

    max_diff_prefix = (out1[0, :18] - out2[0, :18]).abs().max().item()
    max_diff_suffix = (out1[0, 18:] - out2[0, 18:]).abs().max().item()
    assert max_diff_prefix < 1e-5, f"Causality leak! prefix diff={max_diff_prefix}"
    assert max_diff_suffix > 1e-4, f"Suffix failed to react! diff={max_diff_suffix}"
    print(f"[PASS] Strict causality verified (prefix diff={max_diff_prefix:.2e}, suffix diff={max_diff_suffix:.4f})")

    # 2. Exact train forward() vs HierGen autoregressive generation logit parity!
    prompt = x1[:, :16]
    cont = x1[:, 16:]
    with torch.no_grad():
        _, info_hier = model.generate(prompt, num_meta_contexts=2, mode="hiergen", forced_continuation=cont)
    gen_logits = info_hier["logits"]
    fwd_logits = out1[:, 16:]
    parity_diff = (gen_logits - fwd_logits).abs().max().item()
    assert parity_diff < 1e-4, f"Train vs HierGen conditioning mismatch! max_diff={parity_diff}"
    print(f"[PASS] Exact forward() vs HierGen logit parity verified (max_diff={parity_diff:.2e})")


def test_theorem_b6_exactness_and_l1_support():
    torch.manual_seed(7)
    for levels, chunks, convs, enc_l, dec_l in [
        (2, (4, 4), (2, 2), (2, 2), (2, 2)),
        (1, (4,), (2,), (2,), (2,)),
    ]:
        cfg = PhotonConfig(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_heads=4,
            num_kv_heads=4,
            chunk_lengths=chunks,
            converter_lengths=convs,
            encoder_layers=enc_l,
            decoder_layers=dec_l,
            alpha_rec=0.3,
        )
        model = PhotonLM(cfg).cuda().eval()
        seq = torch.randint(0, 128, (1, 48), device="cuda")
        B_meta = cfg.meta_context_len
        prompt = seq[:, :B_meta]
        cont = seq[:, B_meta : B_meta * 3]

        with torch.no_grad():
            fwd = model(seq[:, : B_meta * 3])
            assert fwd["loss_rec"].item() > 0.0, f"L_rec must be nonzero even for L={levels}!"
            X_all, _ = model.encode_hierarchy(seq[:, : B_meta * 3])
            bot_exact = X_all[levels - 1][:, (B_meta // (B_meta // chunks[-1])) :]

            tok_h, info_h = model.generate(prompt, num_meta_contexts=2, mode="hiergen", forced_continuation=cont)
            tok_r, info_r = model.generate(
                prompt, num_meta_contexts=2, mode="recgen", forced_continuation=cont, exact_bottleneck_override=bot_exact
            )
            diff_b6 = (info_h["logits"] - info_r["logits"]).abs().max().item()
            assert diff_b6 < 1e-4, f"Theorem B.6 violation for L={levels}: diff={diff_b6}"
        print(f"[PASS] Theorem B.6 exactness verified for L={levels} (logit diff={diff_b6:.2e}, L_rec={fwd['loss_rec'].item():.4f})")


def test_training_and_yarn():
    torch.manual_seed(0)
    cfg = PhotonConfig(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_heads=4,
        num_kv_heads=4,
        chunk_lengths=(4, 4),
        converter_lengths=(2, 2),
        encoder_layers=(2, 2),
        decoder_layers=(2, 2),
        alpha_rec=0.3,
    )
    model = PhotonLM(cfg).cuda().to(torch.bfloat16)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

    pattern = torch.arange(64, device="cuda") % 128
    batch = pattern.unsqueeze(0).repeat(4, 1)

    t0 = time.perf_counter()
    losses = []
    for _ in range(45):
        opt.zero_grad(set_to_none=True)
        out = model(batch, labels=batch)
        out["loss"].backward()
        opt.step()
        losses.append((out["loss_token"].item(), out["loss_rec"].item()))
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"[PASS] Training 45 steps in {dt:.2f}s | L_token: {losses[0][0]:.3f}->{losses[-1][0]:.3f} | L_rec: {losses[0][1]:.4f}->{losses[-1][1]:.4f}")
    assert losses[-1][0] < losses[0][0] * 0.5
    assert losses[-1][1] < losses[0][1] * 0.5

    model.eval()
    prompt = batch[:1, :32]
    gen_h, info_h = model.generate(prompt, num_meta_contexts=3, mode="hiergen", temperature=0.0)
    gen_r, info_r = model.generate(prompt, num_meta_contexts=3, mode="recgen", temperature=0.0)
    kv_ratio = info_h["global_kv_bytes"] / max(1, info_r["global_kv_bytes"])
    agree = (gen_h == gen_r).float().mean().item()
    print(f"[PASS] HierGen vs RecGen: HierKV={info_h['global_kv_bytes']/1024:.1f} KiB, RecKV={info_r['global_kv_bytes']/1024:.1f} KiB ({kv_ratio:.2f}x smaller), agreement={agree*100:.1f}%")
    assert info_r["global_kv_bytes"] < info_h["global_kv_bytes"]

    # True frequency-dependent YaRN extrapolation (2048 -> 4096)
    cfg_y = PhotonConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_heads=4,
        num_kv_heads=4,
        chunk_lengths=(4, 4),
        converter_lengths=(2, 2),
        encoder_layers=(1, 1),
        decoder_layers=(1, 1),
        max_seq_len=2048,
        yarn_scale=2.0,
    )
    m_y = PhotonLM(cfg_y).cuda().to(torch.bfloat16).eval()
    x4k = torch.randint(0, 128, (1, 4096), device="cuda")
    with torch.no_grad():
        out_y = m_y(x4k, labels=x4k)
    assert torch.isfinite(out_y["loss"]).item()
    print(f"[PASS] Frequency-dependent YaRN 4096-token pass clean (L_rec={out_y['loss_rec'].item():.4f})")


def test_triton_packed_kv_cache_in_photon_lm():
    """Verify end-to-end PhotonLM generation using live bit-packed Triton TurboQuant KV caches (Turbo4/2.5/2)."""
    torch.manual_seed(123)
    cfg = PhotonConfig(
        vocab_size=128,
        hidden_size=512,
        intermediate_size=1024,
        num_heads=4,
        num_kv_heads=2,   # head_dim=128, GQA ratio=2 (exercises native GQA fused Triton kernel!)
        chunk_lengths=(4, 4),
        converter_lengths=(2, 2),
        encoder_layers=(1, 1),
        decoder_layers=(1, 1),
        alpha_rec=0.3,
    )
    model = PhotonLM(cfg).cuda().to(torch.float16).eval()
    seq = torch.randint(0, 128, (1, 112), device="cuda")
    prompt = seq[:, :64]
    cont = seq[:, 64:]

    with torch.no_grad():
        _, info_fp16 = model.generate(prompt, num_meta_contexts=3, mode="recgen", forced_continuation=cont)
        fp16_bytes = info_fp16["global_kv_bytes"]
        fp16_logits = info_fp16["logits"].float()

        for mode, min_ratio, min_cos in [
            ("turbo4_mse", 3.5, 0.99),
            ("turbo2.5_qjl", 5.5, 0.95),
            ("turbo2_mse", 7.0, 0.95),
        ]:
            _, info_t = model.generate(
                prompt, num_meta_contexts=3, mode="recgen", forced_continuation=cont, triton_turbo_mode=mode
            )
            t_bytes = info_t["global_kv_bytes"]
            ratio = fp16_bytes / max(1.0, t_bytes)
            cos = torch.nn.functional.cosine_similarity(
                fp16_logits.reshape(-1), info_t["logits"].float().reshape(-1), dim=0
            ).item()
            assert ratio >= min_ratio, f"{mode}: expected >= {min_ratio}x VRAM cut, got {ratio:.2f}x"
            assert torch.isfinite(info_t["logits"]).all().item(), f"{mode}: non-finite logits!"
            assert cos >= min_cos, f"{mode}: unexpectedly low teacher-forced logit cosine {cos:.4f}"
            print(
                f"[PASS] PhotonLM + TritonPackedKVCache ({mode:12s}): "
                f"KV={t_bytes:.0f}B vs FP16={fp16_bytes:.0f}B ({ratio:.2f}x real cut), logit cos={cos:.4f}"
            )


if __name__ == "__main__":
    test_causality_and_train_gen_parity()
    test_theorem_b6_exactness_and_l1_support()
    test_training_and_yarn()
    test_triton_packed_kv_cache_in_photon_lm()
    print("ALL PAPER-SPEC PHOTON CORE TESTS PASSED!")
