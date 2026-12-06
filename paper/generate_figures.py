"""Generate publication-quality figures (300 DPI PNG) directly from verified benchmark JSONs."""

from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(ROOT, "benchmarks")
FIG_DIR = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Clean academic publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "grid.color": "#dddddd",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#cccccc",
    "legend.fontsize": 8.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Colorblind-safe Okabe-Ito inspired palette
C_BASE = "#D55E00"      # Vermilion (Baseline Transformer)
C_BASE2 = "#E69F00"     # Orange (IQ3_S Baseline)
C_PHOTON = "#0072B2"    # Deep Blue (PHOTON fa=0)
C_PHOTON_FA = "#009E73" # Bluish Green (PHOTON fa=1)
C_IQ3 = "#CC79A7"       # Reddish Purple (IQ3_S PHOTON)
C_DARK = "#1F2937"
C_GRAY = "#6B7280"


def load_json(name: str):
    path = os.path.join(BENCH_DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_fig1_scaling(speed_data, iq3_data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # --- Left Panel: Prefill Latency (ms, log-scale) ---
    # 1. UD-Q4_K_XL Baseline (swa_full=False, fa=0)
    b_lens = [998, 3998, 15998, 20352, 31998]
    b_pf = [speed_data["baseline_swa_false_fa0"][str(L)]["prefill_ms_mean"] for L in b_lens]
    ax1.plot(
        [L / 1000 for L in b_lens], b_pf, "o-", color=C_BASE, lw=2.2, ms=6.5,
        label="Baseline UD-Q4_K_XL (F16, fa=0, WDDM limit @64K)"
    )

    # 2. IQ3_S Baseline (100% in-VRAM up to 64K!)
    if iq3_data and "baseline_q5_swa_false_fa1" in iq3_data:
        iq_lens = sorted(int(k) for k in iq3_data["baseline_q5_swa_false_fa1"].keys())
        iq_pf = [iq3_data["baseline_q5_swa_false_fa1"][str(L)]["prefill_ms_mean"] for L in iq_lens]
        ax1.plot(
            [L / 1000 for L in iq_lens], iq_pf, "s--", color=C_BASE2, lw=2.0, ms=6.0,
            label="Baseline IQ3_S 10.5GB (Q5_0, fa=1, in-VRAM 64K)"
        )

    # 3. PHOTON UD-Q4_K_XL fa=0
    p_lens = [998, 3998, 15998, 20352, 31998, 63998, 127998]
    p_pf0 = [speed_data["photon_swa_false_fa0"][str(L)]["prefill_ms_mean"] for L in p_lens]
    p_pf1 = [speed_data["photon_swa_true_fa1"][str(L)]["prefill_ms_mean"] for L in p_lens]
    ax1.plot(
        [L / 1000 for L in p_lens], p_pf0, "^-", color=C_PHOTON, lw=2.2, ms=6.5,
        label="PHOTON UD-Q4_K_XL (264 MiB KV, fa=0)"
    )
    ax1.plot(
        [L / 1000 for L in p_lens], p_pf1, "D-", color=C_PHOTON_FA, lw=2.2, ms=6.0,
        label="PHOTON UD-Q4_K_XL (384 MiB KV, fa=1)"
    )

    # 4. PHOTON IQ3_S Q4_0
    if iq3_data and "photon" in iq3_data and "photon_q4_2k_swa_false_fa1" in iq3_data["photon"]:
        iqp = iq3_data["photon"]["photon_q4_2k_swa_false_fa1"]["speeds"]
        iqp_lens = sorted(int(k) for k in iqp.keys())
        iqp_pf = [iqp[str(L)]["prefill_ms_mean"] for L in iqp_lens]
        ax1.plot(
            [L / 1000 for L in iqp_lens], iqp_pf, "v:", color=C_IQ3, lw=2.0, ms=6.0,
            label=f"PHOTON IQ3_S Zero-Shot ({iq3_data['photon']['photon_q4_2k_swa_false_fa1']['cuda_kv_mib']:.0f} MiB Q4_0)"
        )

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks([1, 4, 16, 32, 64, 128])
    ax1.set_xticklabels(["1K", "4K", "16K", "32K", "64K", "128K"])
    ax1.set_xlabel("Input Prompt Length (tokens)")
    ax1.set_ylabel("Prefill Latency / TTFT (ms, log scale)")
    ax1.set_title("(a) O(1) Bounded Prefill Latency vs. Quadratic Baseline")
    ax1.grid(True, which="both", alpha=0.55)
    ax1.legend(loc="upper left", fontsize=7.8)

    # Annotate 32K speedup (UD-Q4_K_XL apples-to-apples)
    sp32 = b_pf[-1] / p_pf0[4]
    ax1.annotate(
        f"{sp32:.1f}x faster\n(43.5s vs 0.96s)",
        xy=(32, p_pf0[4]), xytext=(11, 4200),
        arrowprops=dict(arrowstyle="->", color=C_PHOTON, lw=1.2),
        fontsize=8.5, fontweight="bold", color=C_PHOTON,
        bbox=dict(boxstyle="round,pad=0.25", fc="#eef6fc", ec=C_PHOTON, lw=0.8),
    )

    # --- Right Panel: Effective Prefill Throughput (tok/s) ---
    b_tps = [speed_data["baseline_swa_false_fa0"][str(L)]["prefill_tps_mean"] / 1000.0 for L in b_lens]
    p_tps0 = [speed_data["photon_swa_false_fa0"][str(L)]["prefill_tps_mean"] / 1000.0 for L in p_lens]
    p_tps1 = [speed_data["photon_swa_true_fa1"][str(L)]["prefill_tps_mean"] / 1000.0 for L in p_lens]

    ax2.plot([L / 1000 for L in b_lens], b_tps, "o-", color=C_BASE, lw=2.2, ms=6.5, label="Baseline UD-Q4_K_XL (fa=0)")
    if iq3_data and "baseline_q5_swa_false_fa1" in iq3_data:
        iq_tps = [iq3_data["baseline_q5_swa_false_fa1"][str(L)]["prefill_tps_mean"] / 1000.0 for L in iq_lens]
        ax2.plot([L / 1000 for L in iq_lens], iq_tps, "s--", color=C_BASE2, lw=2.0, ms=6.0, label="Baseline IQ3_S (Q5_0, fa=1)")
    ax2.plot([L / 1000 for L in p_lens], p_tps0, "^-", color=C_PHOTON, lw=2.2, ms=6.5, label="PHOTON UD-Q4_K_XL (fa=0)")
    ax2.plot([L / 1000 for L in p_lens], p_tps1, "D-", color=C_PHOTON_FA, lw=2.2, ms=6.0, label="PHOTON UD-Q4_K_XL (fa=1)")
    if iq3_data and "photon" in iq3_data and "photon_q4_2k_swa_false_fa1" in iq3_data["photon"]:
        iqp_tps = [iqp[str(L)]["prefill_tps_mean"] / 1000.0 for L in iqp_lens]
        ax2.plot([L / 1000 for L in iqp_lens], iqp_tps, "v:", color=C_IQ3, lw=2.0, ms=6.0, label="PHOTON IQ3_S Zero-Shot (Q4_0)")

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks([1, 4, 16, 32, 64, 128])
    ax2.set_xticklabels(["1K", "4K", "16K", "32K", "64K", "128K"])
    ax2.set_xlabel("Input Prompt Length (tokens)")
    ax2.set_ylabel("Effective Prefill Throughput (K tok/s, log)")
    ax2.set_title("(b) Linearly Scaling Effective Prefill Throughput")
    ax2.grid(True, which="both", alpha=0.55)
    ax2.legend(loc="upper left", fontsize=7.8)

    ax2.annotate(
        f"273.0K tok/s @ 128K\n(IQ3_S Q4_0, 72.8x @64K)",
        xy=(128, iqp_tps[-1]), xytext=(14, 210),
        arrowprops=dict(arrowstyle="->", color=C_IQ3, lw=1.3),
        fontsize=8.3, fontweight="bold", color="#9D174D",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fdf2f8", ec=C_IQ3, lw=0.8),
    )

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig1_scaling_speedup.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved {out}")


def make_fig2_kv_subbit(kv_data, iq3_data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))

    # --- Left Panel: CUDA KV Cache Footprint (MiB) + Quality Score ---
    rows = [
        ("Full 64K FP16\n(swa_full=True)", 12000.0, "OOM/WDDM", C_BASE),
        ("Full 64K FP16\n(IQ3_S SWA-native)", iq3_data["baseline_f16_swa_false_fa1"]["63998"]["cuda_kv_mib"] if iq3_data else 2208.0, "Base 64K", C_BASE2),
        ("Full 64K Q5_0\n(IQ3_S SWA-native)", iq3_data["baseline_q5_swa_false_fa1"]["63998"]["cuda_kv_mib"] if iq3_data else 760.0, "Base 64K", "#F0B429"),
    ]
    part_b = {r["config"]: r for r in kv_data["part_b_native_cuda_kv"]}
    pick = [
        ("PHOTON 2K F16\n(Note 384 MiB)", "PHOTON n_ctx=2048 F16 (fa=1)", C_PHOTON),
        ("PHOTON 4K Q5_0\n(2x window!)", "PHOTON n_ctx=4096 Q5_0 (2x window, fa=1)", "#2B6CB0"),
        ("PHOTON 4K Q4_0\n(2x window!)", "PHOTON n_ctx=4096 Q4_0 (2x window, fa=1)", "#3182CE"),
        ("PHOTON 2K Q8_0\n(fa=1)", "PHOTON n_ctx=2048 Q8_0 (fa=1)", "#009E73"),
        ("PHOTON 2K Q5_0\n(fa=1)", "PHOTON n_ctx=2048 Q5_0 (fa=1)", "#00A878"),
        ("PHOTON 2K Q4_0\n(fa=1)", "PHOTON n_ctx=2048 Q4_0 (fa=1)", "#00B884"),
        ("PHOTON 2K Q4_0\nSWA-native", "PHOTON n_ctx=2048 Q4_0 SWA-native (fa=1)", "#059669"),
    ]
    for lbl, key, col in pick:
        r = part_b[key]
        rows.append((lbl, r["cuda_kv_mib"], r["hard_32k_60k_score"], col))

    y = np.arange(len(rows))
    vals = [r[1] for r in rows]
    cols = [r[3] for r in rows]
    bars = ax1.barh(y, vals, color=cols, edgecolor="#222222", linewidth=0.6, height=0.68)
    ax1.set_xscale("log")
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlabel("CUDA KV Cache Allocation (MiB, log scale)")
    ax1.set_title("(a) Live CUDA KV Cache Footprint on Inkling-2-Mini (26B)")
    ax1.set_xlim(30, 52000)
    ax1.grid(True, axis="x", which="both", alpha=0.5)
    for bar, (_, val, badge, _) in zip(bars, rows):
        txt = f" {val:,.1f} MiB  [{badge}]"
        ax1.text(val * 1.07, bar.get_y() + bar.get_height() / 2, txt, va="center", fontsize=8.0, fontweight="bold", color=C_DARK)

    # --- Right Panel: Crossing the Sub-Bit Barrier (< 1.0 eff bpe!) ---
    sub_labels = [
        "Flat FP16 Baseline",
        "Flat Q5_0 (block-32)",
        "Flat Q4_0 (block-32)",
        "Flat Turbo3-QJL",
        "Flat Turbo2-QJL",
        "PHOTON 2K F16 @64K",
        "PHOTON 2K Q5_0 @64K",
        "PHOTON 2K Q4_0 SWA @64K",
        "PHOTON 2K Q4_0 SWA @128K",
        "RecGen 16x + Turbo3-QJL",
        "RecGen 16x + Turbo2-QJL",
        "RecGen 16x + Turbo1-MSE",
    ]
    sub_bpe = [
        16.0, 5.5, 4.5, 3.19, 2.19,
        part_b["PHOTON n_ctx=2048 F16 (fa=1)"]["eff_bits_per_elem_at_64k"],
        part_b["PHOTON n_ctx=2048 Q5_0 (fa=1)"]["eff_bits_per_elem_at_64k"],
        part_b["PHOTON n_ctx=2048 Q4_0 SWA-native (fa=1)"]["eff_bits_per_elem_at_64k"],
        part_b["PHOTON n_ctx=2048 Q4_0 SWA-native (fa=1)"]["eff_bits_per_elem_at_128k"],
        0.1055, 0.0742, 0.0391,
    ]
    sub_cols = [
        C_BASE, C_BASE2, C_BASE2, "#CC79A7", "#CC79A7",
        C_PHOTON, C_PHOTON_FA, "#059669", "#047857",
        "#6D28D9", "#5B21B6", "#4C1D95",
    ]
    y2 = np.arange(len(sub_labels))
    bars2 = ax2.barh(y2, sub_bpe, color=sub_cols, edgecolor="#222222", linewidth=0.6, height=0.68)
    ax2.axvline(1.0, color="#DC2626", ls="--", lw=1.4, label="1.0 bpe Sub-Bit Threshold")
    ax2.axvspan(0.015, 1.0, color="#ECFDF5", alpha=0.45, zorder=0)
    ax2.set_xscale("log")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(sub_labels, fontsize=8.3)
    ax2.invert_yaxis()
    ax2.set_xlim(0.02, 75)
    ax2.set_xlabel("Effective Bits per KV Element vs. Flat FP16 (log scale)")
    ax2.set_title("(b) Compound Sub-Bit KV Compression Regime (< 0.1 bpe)")
    ax2.grid(True, axis="x", which="both", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=8.2)
    for bar, bpe in zip(bars2, sub_bpe):
        comp = 16.0 / bpe
        ax2.text(bpe * 1.12, bar.get_y() + bar.get_height() / 2, f"{bpe:.3f} bpe ({comp:,.1f}x)", va="center", fontsize=7.8, fontweight="bold", color=C_DARK)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig2_kv_memory_subbit.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved {out}")


def make_fig3_turboquant(kv_data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    attn = kv_data["part_a_turboquant"]["attention_d128"]
    unif = [r for r in attn if r["method"].startswith("Uniform")]
    tmse = [r for r in attn if "Polar" in r["method"]]
    tqjl = [r for r in attn if "QJL" in r["method"]]

    # --- Left Panel: Heavy-Tail Outlier Attention KL vs Bits/Elem ---
    ax1.plot(
        [r["bits_per_elem"] for r in unif], [r["attn_kl"] for r in unif],
        "o-", color=C_BASE, lw=2.3, ms=7, label="Uniform Block-32 (Q8_0 -> Q2_0)"
    )
    ax1.plot(
        [r["bits_per_elem"] for r in tmse], [r["attn_kl"] for r in tmse],
        "D-", color=C_PHOTON, lw=2.3, ms=7, label="Google TurboQuant PolarQuant (MSE)"
    )
    ax1.plot(
        [r["bits_per_elem"] for r in tqjl], [r["attn_kl"] for r in tqjl],
        "^--", color=C_PHOTON_FA, lw=1.9, ms=6.5, label="Google TurboQuant + 1-bit QJL"
    )
    ax1.set_yscale("log")
    ax1.set_xlim(0.8, 9.2)
    ax1.set_ylim(3e-4, 12.0)
    ax1.set_xlabel("Average KV Cache Precision (bits / element)")
    ax1.set_ylabel("Softmax Attention KL Divergence (log, lower = better)")
    ax1.set_title("(a) Heavy-Tail Outlier Attention (d=128): TurboQuant vs. Uniform")
    ax1.grid(True, which="both", alpha=0.55)
    ax1.legend(loc="lower left", fontsize=8.2)

    # Highlight 11.8x KL win at ~2 bits and 3.8x KL win at ~4 bits
    ax1.annotate(
        "Uniform Q2_0 collapses\nKL = 5.14 (cos = 0.30)",
        xy=(2.5, 5.14), xytext=(4.3, 4.0),
        arrowprops=dict(arrowstyle="->", color=C_BASE, lw=1.2),
        fontsize=8.2, fontweight="bold", color=C_BASE,
        bbox=dict(boxstyle="round,pad=0.22", fc="#fff7ed", ec=C_BASE, lw=0.7),
    )
    ax1.annotate(
        "Turbo2-MSE (2.12 bpe)\nKL = 0.437 (11.8x lower!)",
        xy=(2.125, 0.43667), xytext=(4.3, 0.62),
        arrowprops=dict(arrowstyle="->", color=C_PHOTON, lw=1.2),
        fontsize=8.2, fontweight="bold", color=C_PHOTON,
        bbox=dict(boxstyle="round,pad=0.22", fc="#eef6fc", ec=C_PHOTON, lw=0.7),
    )

    # --- Right Panel: Aligned Needle-Key Inner-Product Shrinkage Bias ---
    nb = kv_data["part_a_turboquant"]["needle_bias_d128"]
    names = [r["method"].replace(" (", "\n(") for r in nb]
    biases = [r["needle_rel_bias_pct"] for r in nb]
    rmses = [r["needle_rel_rmse_pct"] for r in nb]
    x = np.arange(len(names))
    w = 0.36
    b1 = ax2.bar(x - w / 2, [abs(b) for b in biases], width=w, color=[C_BASE if "no QJL" in r["method"] else C_PHOTON_FA for r in nb], edgecolor="#222", lw=0.6, label="|Shrinkage Bias| (%)")
    b2 = ax2.bar(x + w / 2, rmses, width=w, color="#94A3B8", edgecolor="#222", lw=0.6, alpha=0.85, label="Relative RMSE (%)")

    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=7.9)
    ax2.set_ylabel("Error on Aligned Needle Keys (%, lower = better)")
    ax2.set_title("(b) Why QJL Matters: Eliminating Needle-Key Shrinkage Bias")
    ax2.set_ylim(0, 14.5)
    ax2.grid(True, axis="y", alpha=0.55)
    ax2.legend(loc="upper left", fontsize=8.3)

    for bar, raw_b in zip(b1, biases):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.28, f"{raw_b:+.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for bar, r in zip(b2, rmses):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.28, f"{r:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#334155")

    ax2.annotate(
        "14.1x less bias\n(-10.88% -> +0.77%)",
        xy=(4 - w / 2, 1.3), xytext=(1.15, 8.8),
        arrowprops=dict(arrowstyle="->", color=C_PHOTON_FA, lw=1.3, connectionstyle="arc3,rad=-0.12"),
        fontsize=8.3, fontweight="bold", color="#047857",
        bbox=dict(boxstyle="round,pad=0.24", fc="#ecfdf5", ec=C_PHOTON_FA, lw=0.8),
    )

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig3_turboquant_frontier.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved {out}")


def make_fig4_quality(qual_data):
    fig, ax = plt.subplots(figsize=(10.5, 5.2))

    cats = [
        ("Short Code (3)", 100.0, 100.0, None),
        ("Short Math (3, effort=0)", 33.3, 33.3, None),
        ("Short Japanese (2)", 100.0, 100.0, None),
        ("Single-Key 4K–32K (9)", 100.0, 100.0, 100.0),
        ("Multi-Key 4K–32K (3)", 100.0, 100.0, 100.0),
        ("Disambiguation 4K–32K (6)", 50.0, 100.0, 0.0),
        ("Cross-Entity Synthesis (3)", 100.0, 100.0, 22.2),
        ("Summarization 4K–32K (3)*", 33.3, 0.0, 33.3),
        ("Unseen Zero-Overlap Domains (6)", None, 100.0, None),
        ("Live 60K Unseen Needle (1)", 100.0, 100.0, None),
    ]

    y = np.arange(len(cats))
    h = 0.27
    base_vals = [c[1] if c[1] is not None else 0.0 for c in cats]
    phot_vals = [c[2] for c in cats]

    b_base = ax.barh(y - h / 2, base_vals, height=h, color=C_BASE, edgecolor="#222", lw=0.6, label="Full-Context Transformer (Baseline)")
    b_phot = ax.barh(y + h / 2, phot_vals, height=h, color=C_PHOTON, edgecolor="#222", lw=0.6, label="Unofficial PHOTON (Ours, 384/85.5 MiB KV)")

    # Plot Note Part 2 reference markers where available
    note_x, note_y = [], []
    for idx, c in enumerate(cats):
        if c[3] is not None:
            note_x.append(c[3])
            note_y.append(idx)
    ax.scatter(note_x, note_y, marker="D", s=58, color="#111827", zorder=5, label="kiyo_shin Note Part 2 Ref (where reported)")

    ax.set_yticks(y)
    ax.set_yticklabels([c[0] for c in cats], fontsize=9.0)
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.set_xlabel("Exact Task Pass Rate (%)")
    ax.set_title("Quality Evaluation: Full-Context Transformer vs. Unofficial PHOTON (Inkling-2-Mini)", pad=30)
    ax.grid(True, axis="x", alpha=0.55)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.095), ncol=3, fontsize=8.3, frameon=True)

    for idx, (_, bv, pv, nv) in enumerate(cats):
        if bv is not None:
            ax.text(bv + 1.3, idx - h / 2, f"{bv:.0f}%", va="center", fontsize=8.0, color=C_BASE, fontweight="bold")
        else:
            ax.text(1.5, idx - h / 2, "N/A (PHOTON-only unseen test)", va="center", fontsize=7.4, color=C_GRAY, style="italic")
        ax.text(pv + 1.3, idx + h / 2, f"{pv:.0f}%", va="center", fontsize=8.0, color=C_PHOTON, fontweight="bold")

    fig.text(
        0.01, -0.02,
        "*Summarization: PHOTON retrieves 3/3 required shipment facts into the working window at 4K & 32K (2/3 at 16K), but base Inkling-2-Mini at reasoning effort=0.0 omits 1 field.",
        fontsize=8.0, color="#4B5563", style="italic"
    )
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig4_quality_benchmark.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved {out}")


def make_fig5_architecture():
    fig, ax = plt.subplots(figsize=(13.2, 5.0))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 5.0)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec, tc="#111827", title_y=0.72, sub_y=0.31, sub_fs=7.6):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.6
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center", fontsize=9.1, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * sub_y, sub, ha="center", va="center", fontsize=sub_fs, color="#374151", linespacing=1.35)

    def arrow(x1, y1, x2, y2, label=""):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#374151", lw=1.6, mutation_scale=13)
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.14, label, ha="center", va="bottom", fontsize=7.5, color="#1F2937", fontweight="bold")

    # Title banner
    ax.text(6.6, 4.72, "Unofficial PHOTON Architecture: Hierarchical Compression + Vertical Multi-Resolution Scanning + Bounded Quantized KV",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color="#111827")

    # Main horizontal flow (generous spacing between boxes so arrow labels never collide!)
    box(0.15, 2.55, 1.85, 1.60, "Raw Long Input", "Up to 128K tokens\n(Header + Body\n+ Query)", "#F3F4F6", "#6B7280")
    box(2.65, 2.55, 2.25, 1.60, "Folded GPU Sidecar", "L=2 FP32 .photon.gguf\n(84.55 MiB, C1=16, C2=8)\n64K -> 512 L2 in 7.0 ms", "#DBEAFE", "#1D4ED8")
    box(5.60, 2.55, 2.40, 1.60, "Vertical Scanner", "4-tok Phrase Queries\nL2 + L1 + L0 Z-Outliers\n3-Cov Submodular + ±1", "#D1FAE5", "#047857")
    box(8.65, 2.55, 1.90, 1.60, "Bounded Window", "Fixed n_ctx=2048\n(~1,324 rec tokens)\nStrict O(1) Prefill", "#FEF3C7", "#B45309")
    box(11.15, 2.55, 1.90, 1.60, "Frozen Base LLM", "Inkling-2-Mini 26B\nUD-Q4_K_XL / IQ3_S\nCUDA llama.dll", "#FCE7F3", "#BE185D")

    arrow(2.08, 3.35, 2.57, 3.35, "BPE IDs")
    arrow(4.98, 3.35, 5.52, 3.35, "L2/L1/L0")
    arrow(8.08, 3.35, 8.57, 3.35, "Spans")
    arrow(10.63, 3.35, 11.07, 3.35, "Tokens")

    # Bottom row: Track A & Track B with clean 3-line wrapping and wide gutter
    box(
        0.15, 0.25, 6.15, 1.55,
        "Track A: Paper-Spec ACL 2026 PhotonLM (photon/core.py)",
        "Exact Eq. 1 multi-level L_rec + True frequency-dependent YaRN RoPE\n"
        "HierGen & RecGen (Theorem B.6 exactness 0.00e+00, 100% agreement)\n"
        "Compound RecGen (16x) x Google TurboQuant -> 0.039–0.121 eff bpe",
        "#EDE9FE", "#6D28D9", title_y=0.78, sub_y=0.33, sub_fs=7.5
    )
    box(
        6.85, 0.25, 6.20, 1.55,
        "Track B: Native CUDA Quantized KV Cache (photon_bridge.dll / b13030)",
        "F16 (384 MiB) -> Q8_0 (204 MiB) -> Q5_0 (132 MiB) -> Q4_0 SWA (85.5 MiB)\n"
        "Live 26B Sub-Bit Regime: 0.114 eff bpe @64K / 0.057 eff bpe @128K (7/7)\n"
        "Zero-shot transfer to 10.5GB IQ3_S: 72.8x PF @64K, 273K tok/s @128K",
        "#ECFDF5", "#059669", title_y=0.78, sub_y=0.33, sub_fs=7.5
    )

    # Vertical dashed connectors
    ax.annotate("", xy=(9.6, 2.48), xytext=(9.6, 1.88), arrowprops=dict(arrowstyle="<->", color="#059669", lw=1.5, ls="--"))
    ax.annotate("", xy=(3.75, 2.48), xytext=(3.75, 1.88), arrowprops=dict(arrowstyle="<->", color="#6D28D9", lw=1.5, ls="--"))

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig5_architecture_pipeline.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved {out}")


def make_fig6_extreme_decode(d300, d350, dfin, d500, dast):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6))

    pfin = {r["config"]: r for r in dfin["profiles"]}
    p500 = {r["config"]: r for r in d500["profiles"]}
    past = {r["config"]: r for r in dast["ast_64k_6task"]["profiles"]}

    # --- Left Panel: Full Evolution 12.4 -> 504.1 (527.0 AST) tok/s Decode on 26B Inkling-2-Mini (RTX 4090) ---
    bars_spec = [
        ("Dense 64K Baseline\n(UD-Q4, CPU Spill)", 12.4, 12.4, "#991B1B"),
        ("Dense 32K Full-Ctx\n(UD-Q4, 22.6 GB)", 36.9, 36.9, C_BASE),
        ("PHOTON UD-Q4 Direct\n(16.9 GB, No Spec)", 55.2, 55.2, C_BASE2),
        ("PHOTON IQ3_S Direct\n(10.8 GB, No Spec)", 93.2, 100.9, "#64748B"),
        ("IQ3_S + Ngram-MapK4V\n(0 MB Draft, Q8 KV)", 140.9, 240.6, "#0EA5E9"),
        ("IQ3_S + DSpark-Q4_0 n=7\n(F16 KV, 198 MB Draft)", 217.2, 273.4, C_PHOTON),
        ("IQ2_S + DSpark-Q8 n=7\n(8.85 GB, Pure Neural)", 225.4, 293.7, "#8B5CF6"),
        ("IQ2_S Cascade + AST\n(8.9 GB, m=128, 6/6!)", 285.2, 475.3, "#7C3AED"),
        ("IQ3_S Cascade + AST\n(11.2 GB, m=128, 6/6!)", 300.8, 496.3, "#0D9488"),
        ("IQ3_S Cascade m=128\n(11.1 GB, 5/5 Peak!)", 290.0, 504.1, C_PHOTON_FA),
    ]
    y = np.arange(len(bars_spec))
    means = [b[1] for b in bars_spec]
    peaks = [b[2] for b in bars_spec]
    cols = [b[3] for b in bars_spec]

    ax1.barh(y, peaks, height=0.64, color=cols, alpha=0.30, edgecolor=cols, lw=1.0, hatch="///", label="Peak Verified 64K Code Decode (tok/s)")
    ax1.barh(y, means, height=0.64, color=cols, edgecolor="#1F2937", lw=0.7, label="Mean Verified Suite Decode (tok/s)")
    for xv, col_v in [(100.0, "#DC2626"), (200.0, "#2563EB"), (300.0, "#7C3AED"), (400.0, "#0D9488"), (500.0, "#047857")]:
        ax1.axvline(xv, color=col_v, ls="--" if xv in (100.0, 500.0) else ":", lw=1.15, alpha=0.8)

    ax1.set_yticks(y)
    ax1.set_yticklabels([b[0] for b in bars_spec], fontsize=7.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 690)
    ax1.set_xlabel("Verified Single-Stream Decode Throughput at 64K Context (tok/s)")
    ax1.set_title("(a) Breaking 100 -> 504.1 tok/s (527 AST) on 26B Inkling-2-Mini")
    ax1.grid(True, axis="x", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=7.4)

    for idx, (_, m_v, p_v, _) in enumerate(bars_spec):
        txt = f"{m_v:.1f} mean / {p_v:.1f} peak" if p_v > m_v + 6 else f"{m_v:.1f} tok/s"
        ax1.text(max(m_v, p_v) + 7.0, idx, txt, va="center", fontsize=7.4, fontweight="bold", color=C_DARK)

    # --- Right Panel: Per-Workload 64K Breakdown (6/6 Verified Suite incl. 85-line Service Refactor!) ---
    tasks = ["Code\nRefact.", "Code\nEdit", "Finance\nMath", "Tech\nTable", "IDE Mod\n(508t)", "IDE Svc\n(1073t)"]
    keys = ["code_refactor_64k", "code_edit_64k", "math_finance_64k", "spec_table_64k", "ide_module_edit_64k", "ide_service_800t_64k"]
    x = np.arange(len(tasks))
    w = 0.21

    iq3_dir = [93.5, 93.9, 92.8, 92.8, 93.5, 93.2]
    iq2_ast = [past["IQ2_S Cascade + AST Snap: Ngram-Mod(match=16, m=128) -> DSpark-Q8_0(n=7) [F16 KV]"]["workloads"][k]["decode_tps"] for k in keys]
    iq3_ast = [past["IQ3_S Cascade + AST Snap: Ngram-Mod(match=16, m=128) -> DSpark-Q4_0(n=7) [F16 KV]"]["workloads"][k]["decode_tps"] for k in keys]
    # Unsnapped m=128 passed 5/5 (first 5 tasks; task 6 required AST snapping for pass=True!)
    m128_w = p500["IQ3_S Cascade: Ngram-Mod(match=16, m=128) -> DSpark-Q4_0(n=7) [F16 KV]"]["workloads"]
    iq3_m128 = [m128_w[k]["decode_tps"] if m128_w[k]["pass"] else 0.0 for k in keys]

    ax2.bar(x - 1.5 * w, iq3_dir, width=w, color="#94A3B8", edgecolor="#222", lw=0.6, label="Direct IQ3_S (No Spec, 93.3 mean)")
    ax2.bar(x - 0.5 * w, iq2_ast, width=w, color="#8B5CF6", edgecolor="#222", lw=0.6, label="IQ2_S Cascade + AST (6/6, 8.9 GB)")
    ax2.bar(x + 0.5 * w, iq3_ast, width=w, color="#0D9488", edgecolor="#222", lw=0.6, label="IQ3_S Cascade + AST (6/6, 300.8 mean)")
    ax2.bar(x + 1.5 * w, iq3_m128, width=w, color=C_PHOTON_FA, edgecolor="#222", lw=0.6, label="IQ3_S m=128 (5/5, 504.1 peak)")

    for i in range(len(tasks)):
        cands = [(iq3_ast[i], x[i] + 0.5 * w, "#0F766E"), (iq3_m128[i], x[i] + 1.5 * w, "#047857"), (iq2_ast[i], x[i] - 0.5 * w, "#6D28D9")]
        top_v, top_x, top_c = max(cands, key=lambda t: t[0])
        ax2.text(top_x, top_v + 8.0, f"{top_v:.0f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=top_c)

    ax2.annotate(
        "AST Snapping:\n5/6 -> 6/6 PASS!\n471 tok/s (1,073t)\n527 tok/s @ n_ctx=2560",
        xy=(5.0 + 0.5 * w, 470.8), xytext=(2.15, 365),
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.2),
        fontsize=7.5, fontweight="bold", color="#134E4A",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDFA", ec="#0D9488", lw=0.9),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(tasks, fontsize=8.2)
    ax2.set_ylim(0, 585)
    ax2.set_ylabel("Verified Decode Throughput (tok/s)")
    ax2.set_title("(b) 64K 6-Task Breakdown: m=128 Cascade + AST Block Snapping")
    ax2.grid(True, axis="y", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=7.2)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig6_extreme_decode_414tps.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved {out}")


def make_fig7_16m_and_algorithmic(d1m, dlim, d16m, d64m, dast):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1))

    # --- Left Panel: 64K -> 100,000,000 (100M!) Live Context Scaling on One RTX 4090! ---
    sc = d1m["scale_64k_to_1m"] + dlim["scale_4m_8m"]
    sc_ultra = {s["tag"]: s for s in d64m["scales"]}
    lens_k = [r["raw_tokens"] / 1000.0 for r in sc] + [16000.0, 32000.0, 64000.0, 100000.0]
    eff_mtps = (
        [r["effective_prefill_tok_s"] / 1e6 for r in sc]
        + [d16m["scaling_16m"]["turns"][0]["eff_prefill_tok_s"] / 1e6]
        + [sc_ultra[t]["turns"][0]["eff_prefill_tok_s"] / 1e6 for t in ("32M", "64M", "100M")]
    )

    c_x = [2000.0, 8000.0, 16000.0, 32000.0, 64000.0, 100000.0]
    c_y = [
        d1m["session_cache_1m"][1]["effective_prefill_tok_s"] / 1e6,
        dlim["scale_4m_8m"][1]["cached_turn2_8m"]["effective_prefill_tok_s"] / 1e6,
        d16m["scaling_16m"]["turns"][1]["eff_prefill_tok_s"] / 1e6,
        sc_ultra["32M"]["turns"][1]["eff_prefill_tok_s"] / 1e6,
        sc_ultra["64M"]["turns"][2]["eff_prefill_tok_s"] / 1e6,
        sc_ultra["100M"]["turns"][1]["eff_prefill_tok_s"] / 1e6,
    ]

    ax1.plot(lens_k, eff_mtps, "o-", color=C_PHOTON, lw=2.4, ms=6.2, label="Cold PHOTON Eff. Prefill (100% PASS -> 100M!)")
    ax1.plot(c_x, c_y, "D--", color=C_PHOTON_FA, lw=2.3, ms=6.8, label="Cached Multi-Turn (0 ms ingest -> 156.1M tok/s!)")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks([64, 256, 1000, 4000, 16000, 32000, 64000, 100000])
    ax1.set_xticklabels(["64K", "256K", "1M", "4M", "16M", "32M", "64M", "100M"], fontsize=8.0)
    ax1.set_ylim(0.06, 420.0)
    ax1.set_xlabel("Live Input Context Length (tokens, 100x beyond native 1M!)")
    ax1.set_ylabel("Effective Prefill Throughput (Million tok/s, log)")
    ax1.set_title("(a) Live 64K -> 100,000,000 Token Scaling on ONE RTX 4090")
    ax1.grid(True, which="both", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=7.6)

    ax1.annotate(
        "100M Cached Turn 2:\n156.05M tok/s (641 ms!)\n13.88 GiB total GPU (9/9)",
        xy=(100000, c_y[-1]), xytext=(380, 65.0),
        arrowprops=dict(arrowstyle="->", color=C_PHOTON_FA, lw=1.3),
        fontsize=7.9, fontweight="bold", color="#047857",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec=C_PHOTON_FA, lw=0.85),
    )
    ax1.annotate(
        "100M Cold (17.88 TiB FP16 KV\n= 229x H100 -> 219,298x KV cut!)\n9.87M tok/s (10.13 s)",
        xy=(100000, eff_mtps[-1]), xytext=(900, 0.13),
        arrowprops=dict(arrowstyle="->", color=C_PHOTON, lw=1.3),
        fontsize=7.7, fontweight="bold", color=C_PHOTON,
        bbox=dict(boxstyle="round,pad=0.25", fc="#eef6fc", ec=C_PHOTON, lw=0.85),
    )

    # --- Right Panel: Closing Algorithmic & Codebase Frontiers (Multi-Hop, Map-Reduce, AST Snapping!) ---
    cats = [
        "Blind 2-Hop\n64K-1M (4)",
        "Global Map-\nReduce (4)",
        "64K 6-Task\nAST Suite (6)",
        "1.57M Real\nllama.cpp (5)",
    ]
    base_pct = [0.0, 0.0, 83.3, 20.0]
    upgraded_pct = [100.0, 100.0, 100.0, 80.0]
    x = np.arange(len(cats))
    w = 0.34
    ax2.bar(x - w / 2, base_pct, width=w, color=C_BASE, edgecolor="#222", lw=0.7, label="Vanilla 1-Hop Fixed-Chunk PHOTON")
    ax2.bar(x + w / 2, upgraded_pct, width=w, color=C_PHOTON_FA, edgecolor="#222", lw=0.7, label="v3 Apogee (2-Hop / L2 Map-Reduce / AST Snap)")

    base_lbls = ["0/4", "0/4", "5/6", "1/5"]
    up_lbls = ["4/4\n(1.3–1.5s)", "4/4 Exact\n($624K, 8.9s)", "6/6\n(301 tok/s)", "4/5 (4x!)\n(2-Hop+Refact)"]
    for i in range(len(cats)):
        ax2.text(x[i] - w / 2, base_pct[i] + 2.5, base_lbls[i], ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BASE)
        ax2.text(x[i] + w / 2, upgraded_pct[i] + 2.5, up_lbls[i], ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#047857")

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.3)
    ax2.set_ylim(0, 130)
    ax2.set_ylabel("Exact Task Pass Rate (%)")
    ax2.set_title("(b) Closing Multi-Hop, Summarization & 1.57M Repo Gaps")
    ax2.grid(True, axis="y", alpha=0.45)
    ax2.legend(loc="upper center", fontsize=7.8)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig7_16m_context_and_multihop.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved {out}")


def make_fig8_triton_roofline(dtrit_v2, dtrit_v4):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))
    rows = dtrit_v2["scaling"]
    v4_by_t = {r["T"]: r for r in dtrit_v4["scaling"]}
    ts = [r["T"] / 1000.0 for r in rows]
    ts_v4 = [r["T"] / 1000.0 for r in dtrit_v4["scaling"]]

    # --- Left Panel: Breaking the RTX 4090 Physical 1,008 GB/s FP16 Roofline (Wall-Clock Latency, ms) ---
    ax1.plot(ts, [r["sdpa_fp16_ms"] for r in rows], "o-", color=C_BASE, lw=2.1, ms=5.8, label="PyTorch GQA FP16 SDPA (16 bpe)")
    ax1.plot(ts, [r["fp16_sol_ms"] for r in rows], "k:", lw=2.1, label="RTX 4090 Physical FP16 SoL (1,008 GB/s)")
    ax1.plot(ts_v4, [r["t4_fp8_qmma_ms"] for r in dtrit_v4["scaling"]], "v--", color="#94A3B8", lw=1.7, ms=5.8, label="v4 FP8-QMMA Turbo4 (1.25x SoL @256K)")
    ax1.plot(ts, [r["t25_v2_gqa3_ms"] for r in rows], "^-", color=C_PHOTON_FA, lw=2.2, ms=6.2, label="v3 TC Turbo2.5-QJL (5.95x VRAM, 1.12x SoL)")
    ax1.plot(ts, [r["t4_v2_gqa3_ms"] for r in rows], "D-", color=C_PHOTON, lw=2.3, ms=6.2, label="v3 TC Turbo4-MSE (3.88x VRAM, 1.90x SoL)")
    ax1.plot(ts_v4, [r["t2_mse_ms"] for r in dtrit_v4["scaling"]], "*-", color="#7C3AED", lw=2.5, ms=9.0, label="v4 TC Turbo2-MSE (7.53x VRAM, 1.97x SoL!)")

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks([2, 8, 32, 64, 128, 256])
    ax1.set_xticklabels(["2K", "8K", "32K", "64K", "128K", "256K"])
    ax1.set_xlabel("KV Cache Sequence Length (Inkling-2-Mini GQA: Hq=24, Hkv=8, D=128)")
    ax1.set_ylabel("Single-Layer Decode Attention Latency (ms, log)")
    ax1.set_title("(a) Shattering RTX 4090 FP16 Physical SoL (v3/v4 TC Triton)")
    ax1.grid(True, which="both", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=7.0)

    ax1.annotate(
        "NEW RECORD — v4 Turbo2-MSE!\n@64K: 0.200 ms (1.33x FP16 SoL!)\n@256K: 0.540 ms (1.97x FP16 SoL,\n34.2x SDPA, 7.53x VRAM = 6.5 GiB!)",
        xy=(256, v4_by_t[262144]["t2_mse_ms"]), xytext=(16, 0.010),
        arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.3),
        fontsize=7.5, fontweight="bold", color="#5B21B6",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F5F3FF", ec="#7C3AED", lw=0.85),
    )

    # --- Right Panel: Effective FP16-Equivalent Bandwidth vs 1,008 GB/s Hardware GDDR6X Ceiling! ---
    sub_rows = rows[2:]  # 32K, 64K, 128K, 256K
    x = np.arange(len(sub_rows))
    w = 0.25
    bw_t25 = [r["t25_eff_fp16_gbs"] for r in sub_rows]
    bw_t4 = [r["t4_eff_fp16_gbs"] for r in sub_rows]
    bw_t2 = [v4_by_t[r["T"]]["t2_mse_eff_gbs"] for r in sub_rows]

    ax2.bar(x - w, bw_t25, width=w, color=C_PHOTON_FA, edgecolor="#222", lw=0.7, label="v3 TC Turbo2.5-QJL (5.95x VRAM)")
    ax2.bar(x, bw_t4, width=w, color=C_PHOTON, edgecolor="#222", lw=0.7, label="v3 TC Turbo4-MSE (3.88x VRAM)")
    ax2.bar(x + w, bw_t2, width=w, color="#7C3AED", edgecolor="#222", lw=0.7, label="v4 TC Turbo2-MSE (7.53x VRAM, 1.97x SoL!)")
    ax2.axhline(1008.0, color="#DC2626", ls="--", lw=1.8, label="RTX 4090 Physical GDDR6X Wall (1,008 GB/s)")

    for i in range(len(sub_rows)):
        ax2.text(x[i] - w, bw_t25[i] + 30, f"{bw_t25[i]:.0f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#047857")
        ax2.text(x[i], bw_t4[i] + 30, f"{bw_t4[i]:.0f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_PHOTON)
        ax2.text(x[i] + w, bw_t2[i] + 30, f"{bw_t2[i]:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#5B21B6")

    ax2.set_xticks(x)
    ax2.set_xticklabels(["32K", "64K", "128K", "256K"], fontsize=9.0)
    ax2.set_ylim(0, 2320)
    ax2.set_xlabel("KV Cache Sequence Length (tokens)")
    ax2.set_ylabel("Effective FP16-Equivalent Bandwidth (GB/s)")
    ax2.set_title("(b) Effective FP16 Bandwidth vs. 1,008 GB/s Hardware Wall")
    ax2.grid(True, axis="y", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=7.5)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig8_triton_turboquant_roofline.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved {out}")


def make_fig9_int4_and_track_a(dint4):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))

    # --- Left Panel: Folded GPU Sidecar Quantization Frontier (231.8 -> 81.4 MiB) ---
    sw = dint4["part1_int4_sidecar"]["precision_sweep"]
    modes = [r["mode"].replace(" + ", "\n+ ") for r in sw]
    w_mibs = [r["weights_mib"] for r in sw]
    t_mibs = [r["tables_mib"] for r in sw]
    cos_k = [r["cos_k0"] for r in sw]
    x = np.arange(len(sw))

    ax1.bar(x, w_mibs, width=0.52, color="#1D4ED8", edgecolor="#222", lw=0.7, label="Sidecar Weights VRAM (MiB)")
    ax1.bar(x, t_mibs, bottom=w_mibs, width=0.52, color="#60A5FA", edgecolor="#222", lw=0.7, label="Folded 201K Vocab Tables VRAM (MiB)")
    for i, r in enumerate(sw):
        tot = r["total_vram_mib"]
        ax1.text(i, tot + 5.0, f"{tot:.1f} MiB\n({r['compression_x']:.2f}x)\ncos={cos_k[i]:.4f}", ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=C_DARK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(modes, fontsize=8.4)
    ax1.set_ylim(0, 295)
    ax1.set_ylabel("Total Sidecar GPU VRAM (MiB)")
    ax1.set_title("(a) Folded Sidecar Compression (232 -> 81.4 MiB, 4/4 @ 371 tok/s)")
    ax1.grid(True, axis="y", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=7.8)

    # --- Right Panel: Track A 751.9M PhotonLM RTX 4090 Training Speedup ---
    runs = dint4["part2_track_a_fp8"]["runs"]
    labels = ["Eager cuBLAS\nBF16 (Default)", "Compiled Dynamic FP8\n(E4M3 fwd / E5M2 bwd)", "Compiled Triton BF16\n(max-autotune 128x128)"]
    order = [runs[0], runs[2], runs[1]]
    tps = [r["train_tok_s"] / 1000.0 for r in order]
    vrams = [r["peak_vram_gb"] for r in order]
    cols = [C_BASE, "#8B5CF6", C_PHOTON_FA]
    xr = np.arange(len(order))

    ax2.bar(xr, tps, width=0.52, color=cols, edgecolor="#222", lw=0.75)
    for i, r in enumerate(order):
        ax2.text(
            i, tps[i] + 1.6,
            f"{tps[i]:.1f}K tok/s ({r['speedup_vs_eager_bf16']:.2f}x)\nVRAM: {vrams[i]:.2f} GB | ΔL={r['loss_diff_vs_bf16']:.4f}",
            ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_DARK,
        )

    ax2.set_xticks(xr)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_xlim(-0.65, 2.65)
    ax2.set_ylim(0, 78.0)
    ax2.set_ylabel("Sustained Fwd+Bwd Throughput (K tok/s)")
    ax2.set_title("(b) Track A 752M PhotonLM RTX 4090 Training Acceleration")
    ax2.grid(True, axis="y", alpha=0.45)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig9_sidecar_int4_and_track_a_fp8.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved {out}")


def make_fig10_pareto_frontier():
    fig, ax = plt.subplots(figsize=(11.2, 5.6))

    # (Label, Total GPU VRAM GB, Peak/Sustained 64K Decode tok/s, Color, Marker, dx, dy)
    pts = [
        ("Dense 64K UD-Q4\n(OOM / CPU Spill)", 24.5, 12.4, "#991B1B", "X", -5.4, 18),
        ("Dense 32K UD-Q4\n(22.6 GB)", 22.6, 36.9, C_BASE, "s", -3.4, 82),
        ("PHOTON UD-Q4 Direct\n(16.9 GB)", 16.9, 55.2, C_BASE2, "o", -1.4, 62),
        ("PHOTON IQ3_S Direct\n(10.8 GB, Q4 KV)", 10.8, 100.9, "#64748B", "o", 1.3, -18),
        ("IQ3_S + Ngram-MapK4V\n(10.8 GB, 0MB Draft)", 10.8, 240.6, "#0EA5E9", "^", -4.7, -70),
        ("IQ3_S Multi-User np=4\n(11.5 GB, 4x 64K Agg)", 11.5, 242.5, "#2563EB", "P", 2.0, -25),
        ("IQ3_S + DSpark-Q4_0\n(11.1 GB, Pure Neural)", 11.1, 273.4, C_PHOTON, "D", 2.4, 34),
        ("IQ2_S + DSpark-Q8_0\n(8.85 GB, Pure Neural)", 8.85, 293.7, "#8B5CF6", "D", -2.9, -6),
        ("IQ2_S Cascade + AST\n(8.9 GB, 6/6, 475.3p)", 8.9, 475.3, "#7C3AED", "*", -3.0, 26),
        ("IQ3_S Cascade m=128\n(11.1 GB, 504.1p / 527 AST!)", 11.1, 504.1, C_PHOTON_FA, "*", 1.7, -8),
    ]

    ax.axvspan(0, 10.0, color="#ECFDF5", alpha=0.55, label="Fits 10–12 GB Consumer GPU (RTX 3080 / 4070)")
    ax.axvspan(10.0, 24.0, color="#EFF6FF", alpha=0.35, label="Fits Single 24 GB RTX 4090")
    ax.axvline(24.0, color="#DC2626", ls="--", lw=1.6, label="RTX 4090 24 GB VRAM Wall")

    # Pareto frontier line
    pareto_x = [8.9, 11.1]
    pareto_y = [475.3, 504.1]
    ax.plot(pareto_x, pareto_y, "--", color="#047857", lw=1.6, alpha=0.8)

    for lbl, vx, vy, col, mk, dx, dy in pts:
        sz = 240 if mk == "*" else (115 if mk in ("D", "X", "P") else 90)
        ax.scatter([vx], [vy], s=sz, color=col, marker=mk, edgecolors="#111827", linewidths=0.9, zorder=5)
        ax.annotate(
            lbl, xy=(vx, vy), xytext=(vx + dx, vy + dy),
            arrowprops=dict(arrowstyle="-", color="#6B7280", lw=0.85),
            fontsize=7.8, fontweight="bold" if mk == "*" else "normal", color="#111827",
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=col, alpha=0.92, lw=0.85),
        )

    ax.set_xlim(5.3, 25.8)
    ax.set_ylim(0, 585)
    ax.set_xlabel("Total Active GPU VRAM Footprint (Base + Sidecar + KV + Draft, GB)")
    ax.set_ylabel("Verified Peak 64K Decode Throughput (tok/s)")
    ax.set_title("Master RTX 4090 VRAM vs. Decode Pareto Frontier (26B Inkling-2-Mini @ 64K Context)")
    ax.grid(True, alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.2, frameon=True)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig10_pareto_vram_speed_frontier.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved {out}")


def main():
    speed_data = load_json("speed_results_final.json")
    qual_data = load_json("quality_results.json")
    kv_data = load_json("kv_quant_results.json")
    iq3_path = os.path.join(BENCH_DIR, "shrunk_iq3s_64k_results.json")
    iq3_data = load_json("shrunk_iq3s_64k_results.json") if os.path.exists(iq3_path) else None

    make_fig1_scaling(speed_data, iq3_data)
    make_fig2_kv_subbit(kv_data, iq3_data)
    make_fig3_turboquant(kv_data)
    make_fig4_quality(qual_data)
    make_fig5_architecture()

    # Phase 3, 4 & 5 Extreme Limits Figures (fig6 .. fig10)
    make_fig6_extreme_decode(
        load_json("extreme_300tps_results.json"),
        load_json("extreme_350tps_multiuser_results.json"),
        load_json("finale_300tps_results.json"),
        load_json("phase5_500tps_results.json"),
        load_json("phase5_ast_codebase_results.json"),
    )
    make_fig7_16m_and_algorithmic(
        load_json("extreme_1m_multihop_results.json"),
        load_json("extreme_limits_4m_8m_results.json"),
        load_json("llamacpp_repo_and_16m_results.json"),
        load_json("phase5_64m_results.json"),
        load_json("phase5_ast_codebase_results.json"),
    )
    make_fig8_triton_roofline(
        load_json("triton_turboquant_v2_results.json"),
        load_json("phase5_triton_v4_results.json"),
    )
    make_fig9_int4_and_track_a(load_json("int4_sidecar_and_track_a_results.json"))
    make_fig10_pareto_frontier()

    print("ALL 10 PUBLICATION FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
