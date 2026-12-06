"""Train & export an FP32 `.photon.gguf` sidecar for any pretrained GGUF LLM on RTX 4090.

Pipeline:
  Stage 1: Tokenize real local FineWeb-Edu + WikiText + FineMath corpora with the base GGUF's exact
           tokenizer, and harvest deep hidden-state teacher embeddings from the base LLM itself
           (self-distillation across English, code/math, and general Japanese-English bilingual concepts).
  Stage 2: Train PhotonSidecar (L=2 hierarchical encoder, top-down converter+decoder, vertical-scan
           routing keys, and salience head) jointly on:
             (a) Exact PHOTON cosine recursive consistency loss L_rec (Paper Eq. 1)
             (b) Base-LLM latent bridge & whitened deep hidden-state distillation loss L_distill
             (c) Multi-resolution contrastive InfoNCE (L2, L1, and L0 late-interaction MaxSim)
                 including cross-lingual alignment and hard-negative status/entity discrimination
             (d) Self-supervised Shannon-surprise chunk salience prediction L_sal
  Stage 3: Export all trained weights strictly as an FP32 GGUF file (`weights/*.photon.gguf`)
           and verify bit-exact round-trip load.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from photon.bridge import LlamaModel
from photon.gguf_embd import GGUFTokenEmbeddings
from photon.sidecar import (
    PhotonSidecar,
    PhotonSidecarConfig,
    load_photon_gguf,
    save_photon_gguf,
)

DEFAULT_MODEL = r"C:\Users\adyba\Downloads\Inkling-2-Mini-UD-Q4_K_XL.gguf"
DEFAULT_OUT_GGUF = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "weights",
    "inkling2_mini.photon.gguf",
)
DEFAULT_CACHE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "inkling2_train_cache.pt",
)


# Broad, general-purpose bilingual English <-> Japanese concept & phrase pairs for multilingual alignment
# (strictly general vocabulary across everyday life, science, engineering, logistics, finance, governance, status).
GENERAL_BILINGUAL_PAIRS: List[Tuple[str, str]] = [
    # General status / workflow / verification concepts
    ("confirmed final status", "確定した最終ステータス"),
    ("draft preliminary version", "下書きの暫定バージョン"),
    ("approved official record", "承認済みの公式記録"),
    ("cancelled obsolete entry", "取り消された古い項目"),
    ("active current setting", "有効な現在の設定"),
    ("archived historical log", "アーカイブされた過去ログ"),
    ("revised updated schedule", "改訂された最新の予定"),
    ("pending review request", "確認待ちの申請"),
    ("verified access key", "検証済みのアクセスキー"),
    ("secret passcode token", "秘密の合言葉トークン"),
    ("reference identifier code", "参照用の識別コード"),
    ("ignore preliminary notes", "下書きメモを無視する"),
    # Directions / locations / geography
    ("northern region sector", "北部の地域セクター"),
    ("southern region sector", "南部の地域セクター"),
    ("eastern district office", "東部の地区オフィス"),
    ("western district office", "西部の地区オフィス"),
    ("central headquarters", "中央の本社拠点"),
    ("destination address location", "届け先の住所と場所"),
    ("origin departure point", "出発元の拠点"),
    ("storage warehouse facility", "保管用の倉庫施設"),
    ("medical clinic hospital", "医療クリニックと病院"),
    ("university research lab", "大学の研究室"),
    ("airport harbor station", "空港や港や駅"),
    ("library archive museum", "図書館と資料館と博物館"),
    # Transport / items / logistics / commerce
    ("cargo freight shipment", "積荷と貨物と発送品"),
    ("package parcel contents", "荷物と小包の中身"),
    ("courier delivery transport", "配送手段と輸送方法"),
    ("bicycle truck train ship", "自転車やトラックや電車や船"),
    ("aircraft drone vessel", "航空機やドローンや船舶"),
    ("medical supplies equipment", "医療用品と医療機器"),
    ("electronic hardware parts", "電子部品とハードウェア"),
    ("chemical laboratory samples", "化学実験室のサンプル"),
    ("agricultural food grain", "農産物と食料と穀物"),
    ("precious stones jewelry", "貴金属と宝石と宝飾品"),
    ("construction steel lumber", "建設用の鉄鋼と木材"),
    ("pharmaceutical vaccine boxes", "医薬品とワクチンの箱"),
    ("textile clothing fabrics", "繊維と衣類と布地"),
    # Computing / engineering / science
    ("algorithm complexity speed", "アルゴリズムの計算量と速度"),
    ("memory cache bandwidth", "メモリとキャッシュ帯域幅"),
    ("database query index", "データベースの検索インデックス"),
    ("network latency throughput", "ネットワークの遅延とスループット"),
    ("source code function bug", "ソースコードの関数とバグ"),
    ("neural network weights", "ニューラルネットワークの重み"),
    ("temperature pressure energy", "温度と圧力とエネルギー"),
    ("voltage current resistance", "電圧と電流と抵抗"),
    ("protein enzyme genetics", "タンパク質と酵素と遺伝学"),
    ("climate ocean atmosphere", "気候と海洋と大気"),
    # Finance / business / summarization / synthesis
    ("summary of key facts", "重要な事実の要約"),
    ("combine two records", "二つの記録を組み合わせる"),
    ("compare different reports", "異なる報告書を比較する"),
    ("quarterly revenue profit", "四半期の売上と利益"),
    ("budget expense forecast", "予算と支出の見通し"),
    ("contract deadline date", "契約の締切日と日付"),
    ("project manager engineer", "プロジェクト管理者と技術者"),
    ("customer support ticket", "顧客サポートの問い合わせ"),
    ("policy rule requirement", "方針と規則と要件"),
    ("safety inspection report", "安全点検の報告書"),
    # Everyday nouns / verbs for dense anchor coverage
    ("water river rain", "水と川と雨"),
    ("mountain forest island", "山と森と島"),
    ("book paper document", "本と紙と文書"),
    ("time clock calendar", "時間と時計とカレンダー"),
    ("price cost discount", "価格と費用と割引"),
    ("number count total", "数値と個数と合計"),
    ("name label title", "名前とラベルとタイトル"),
    ("answer reply result", "回答と返答と結果"),
    ("question instruction prompt", "質問と指示とプロンプト"),
    ("color shape size", "色と形とサイズ"),
    ("start beginning end", "冒頭と開始と末尾"),
    ("middle center section", "中間と中央の区間"),
    ("left right above below", "左と右と上と下"),
    ("morning afternoon evening", "朝と午後と夕方"),
    ("spring summer autumn winter", "春と夏と秋と冬"),
    # Single-word core alignments for crisp L0 token-level late interaction!
    ("cargo", "積荷"),
    ("shipment", "荷物"),
    ("courier", "配送手段"),
    ("delivery", "配送"),
    ("destination", "届け先"),
    ("location", "目的地"),
    ("confirmed", "確定"),
    ("final", "最終"),
    ("draft", "下書き"),
    ("provisional", "仮"),
    ("key", "キー"),
    ("passcode", "合言葉"),
    ("password", "パスワード"),
    ("label", "ラベル"),
    ("code", "コード"),
    ("summary", "要約"),
    ("summarize", "要約して"),
    ("combine", "組み合わせ"),
    ("integrate", "統合"),
    ("ignore", "無視"),
    ("only", "だけ"),
    ("north", "北"),
    ("south", "南"),
    ("east", "東"),
    ("west", "西"),
    ("clinic", "診療所"),
    ("hospital", "病院"),
    ("bicycle", "自転車"),
    ("train", "電車"),
    ("truck", "トラック"),
    ("ship", "船"),
    ("airplane", "飛行機"),
    ("medical", "医療"),
    ("supplies", "用品"),
    ("jewelry", "宝飾品"),
    ("books", "書籍"),
    ("food", "食料"),
    ("medicine", "薬"),
    ("water", "水"),
    ("fire", "火"),
    ("report", "報告"),
    ("status", "状態"),
    ("budget", "予算"),
    ("deadline", "期限"),
    ("author", "著者"),
    ("owner", "担当者"),
    ("region", "地域"),
    ("sector", "区画"),
    ("route", "経路"),
    ("method", "手段"),
    ("vehicle", "車両"),
    ("archive", "アーカイブ"),
    ("access", "アクセス"),
    ("record", "記録"),
    ("table", "表"),
    ("figure", "図"),
    ("file", "ファイル"),
    ("function", "関数"),
    ("error", "エラー"),
    ("answer", "回答"),
]


def load_local_corpus_texts(max_docs: int = 1200) -> List[str]:
    """Read diverse real documents from locally cached FineWeb-Edu, WikiText, and FineMath parquets."""
    hub = os.path.expanduser("~/.cache/huggingface/hub")
    texts: List[str] = []

    patterns = [
        os.path.join(hub, "datasets--HuggingFaceFW--fineweb-edu", "snapshots", "**", "*.parquet"),
        os.path.join(hub, "datasets--Salesforce--wikitext", "snapshots", "**", "train*.parquet"),
        os.path.join(hub, "datasets--HuggingFaceTB--finemath", "snapshots", "**", "*.parquet"),
    ]
    for pat in patterns:
        files = sorted(glob.glob(pat, recursive=True))
        if not files:
            continue
        take = max_docs // 3
        for fp in files[:2]:
            try:
                tbl = pq.read_table(fp, columns=["text"])
                col = tbl["text"].to_pylist()
                buf = []
                for s in col:
                    if not isinstance(s, str):
                        continue
                    s = s.strip()
                    if len(s) >= 400:
                        texts.append(s[:12000])
                        if len(texts) >= max_docs:
                            return texts
                    elif len(s) >= 60:
                        buf.append(s)
                        if sum(len(x) for x in buf) >= 1800:
                            texts.append("\n".join(buf))
                            buf = []
                            if len(texts) >= max_docs:
                                return texts
                    if len(texts) >= take and "wikitext" in pat:
                        break
            except Exception as e:
                print(f"[warn] skipped {fp}: {e}")
    return texts


def harvest_teacher_and_tokens(model_path: str, cache_path: str) -> Dict:
    if os.path.exists(cache_path):
        print(f"[Stage 1] Loading cached tokens + base-LLM teacher embeddings from {cache_path}")
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if "bilingual_en_variants" not in payload:
            print("  Adding BPE casing/space surface variants to cached bilingual pairs (CPU vocab only, ~2s)...")
            m_cpu = LlamaModel(model_path, n_gpu_layers=0)
            bi_vars = []
            for en, ja in GENERAL_BILINGUAL_PAIRS:
                t_en = m_cpu.tokenize(en, add_special=False, parse_special=False)
                t_ja = m_cpu.tokenize(ja, add_special=False, parse_special=False)
                if not t_en or not t_ja:
                    continue
                variants = []
                for surface in dict.fromkeys([en, en.title(), en.upper(), " " + en.title(), " " + en]):
                    tv = m_cpu.tokenize(surface, add_special=False, parse_special=False)
                    if tv:
                        variants.append(tv)
                bi_vars.append(variants)
            m_cpu.close()
            payload["bilingual_en_variants"] = bi_vars
            torch.save(payload, cache_path)
        return payload

    print("[Stage 1] Loading local corpora & harvesting base-LLM deep teacher hidden states...")
    t0 = time.perf_counter()
    texts = load_local_corpus_texts(max_docs=900)
    print(f"  Loaded {len(texts)} real documents from local HF cache")

    model = LlamaModel(model_path, n_gpu_layers=-1)
    ctx = model.create_context(n_ctx=512, n_batch=512, n_ubatch=512, flash_attn=1, swa_full=False)

    # 1. Tokenize real documents into fixed-length windows (multiple of 128)
    doc_windows: List[List[int]] = []
    for txt in texts:
        toks = model.tokenize(txt, add_special=False, parse_special=False)
        if len(toks) >= 512:
            # Take up to two 512-token windows per document
            doc_windows.append(toks[:512])
            if len(toks) >= 1024:
                doc_windows.append(toks[512:1024])
        if len(doc_windows) >= 900:
            break
    print(f"  Tokenized {len(doc_windows)} x 512-token real corpus windows ({len(doc_windows)*512:,} tokens)")

    # 2. Harvest deep base-LLM hidden states on 400 short passages (16-64 tokens) for self-distillation
    teacher_toks: List[List[int]] = []
    teacher_embs: List[np.ndarray] = []
    rng = random.Random(42)
    sample_indices = rng.sample(range(len(doc_windows)), min(360, len(doc_windows)))
    for idx in sample_indices:
        w = doc_windows[idx]
        off = rng.randint(0, 512 - 32)
        seg = w[off : off + 32]
        emb = ctx.extract_last_embedding(seg)
        teacher_toks.append(seg)
        teacher_embs.append(emb)

    # 3. Tokenize & harvest bilingual concept/phrase pairs (both EN and JA sides!)
    # Include standard BPE surface-form variants (lower, Title, UPPER, leading-space) on EN side
    # because BPE tokenizers assign completely distinct token IDs to 'courier' vs 'Courier' vs 'COURIER'!
    bilingual_toks: List[Tuple[List[int], List[int]]] = []
    bilingual_en_variants: List[List[List[int]]] = []
    bilingual_en_embs: List[np.ndarray] = []
    bilingual_ja_embs: List[np.ndarray] = []
    for en, ja in GENERAL_BILINGUAL_PAIRS:
        t_en = model.tokenize(en, add_special=False, parse_special=False)
        t_ja = model.tokenize(ja, add_special=False, parse_special=False)
        if not t_en or not t_ja:
            continue
        variants = []
        for surface in dict.fromkeys([en, en.title(), en.upper(), " " + en.title(), " " + en]):
            tv = model.tokenize(surface, add_special=False, parse_special=False)
            if tv:
                variants.append(tv)
        h_en = ctx.extract_last_embedding(model.tokenize(f"Term: {en}", add_special=True, parse_special=False))
        h_ja = ctx.extract_last_embedding(model.tokenize(f"用語: {ja}", add_special=True, parse_special=False))
        bilingual_toks.append((t_en, t_ja))
        bilingual_en_variants.append(variants)
        bilingual_en_embs.append(h_en)
        bilingual_ja_embs.append(h_ja)

    # 4. Compute zero-mean centering vector across all teacher embeddings (removes Transformer cone anisotropy!)
    all_h = np.stack(teacher_embs + bilingual_en_embs + bilingual_ja_embs, axis=0)  # [N, D]
    h_mean = all_h.mean(axis=0, keepdims=True)
    teacher_embs_w = np.stack(teacher_embs, axis=0) - h_mean
    bilingual_en_w = np.stack(bilingual_en_embs, axis=0) - h_mean
    bilingual_ja_w = np.stack(bilingual_ja_embs, axis=0) - h_mean

    # Check whitened cross-lingual alignment quality!
    en_n = bilingual_en_w / (np.linalg.norm(bilingual_en_w, axis=-1, keepdims=True) + 1e-8)
    ja_n = bilingual_ja_w / (np.linalg.norm(bilingual_ja_w, axis=-1, keepdims=True) + 1e-8)
    sim = en_n @ ja_n.T
    top1 = (sim.argmax(axis=1) == np.arange(len(sim))).mean()
    print(f"  Harvested {len(teacher_embs)} corpus + {len(bilingual_toks)}x2 bilingual teacher states in {time.perf_counter()-t0:.1f}s")
    print(f"  Whitened Base-LLM teacher EN->JA top-1 alignment across {len(sim)} pairs: {top1*100:.1f}%")

    info = {
        "n_embd": model.info.n_embd,
        "n_vocab": model.info.n_vocab,
    }
    ctx.close()
    model.close()

    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    payload = {
        "model_info": info,
        "doc_windows": torch.tensor(doc_windows, dtype=torch.int32),
        "teacher_toks": torch.tensor(teacher_toks, dtype=torch.int32),
        "teacher_embs": torch.from_numpy(teacher_embs_w.astype(np.float32)),
        "bilingual_toks": bilingual_toks,
        "bilingual_en_variants": bilingual_en_variants,
        "bilingual_en_embs": torch.from_numpy(bilingual_en_w.astype(np.float32)),
        "bilingual_ja_embs": torch.from_numpy(bilingual_ja_w.astype(np.float32)),
    }
    torch.save(payload, cache_path)
    print(f"  Saved cache -> {cache_path}")
    return payload


def compute_chunk_salience_targets(token_windows: torch.Tensor, c1: int = 16) -> torch.Tensor:
    """Self-supervised Shannon self-information target per L1 chunk in [0, 1].

    Chunks containing rare/high-surprise tokens in the document get higher salience targets
    than chunks full of repeated boilerplate/stopwords.
    """
    # token_windows: [B, T] on CPU or GPU
    B, T = token_windows.shape
    M1 = T // c1
    targets = torch.zeros((B, M1), dtype=torch.float32, device=token_windows.device)
    for b in range(B):
        toks = token_windows[b]
        uniq, inv, counts = torch.unique(toks, return_inverse=True, return_counts=True)
        # Shannon self-information: -log(count / T)
        tok_info = -torch.log(counts[inv].float() / float(T))
        chunk_info = tok_info.reshape(M1, c1)
        # Combine mean and top-3 peak token surprise inside each chunk
        mean_i = chunk_info.mean(dim=-1)
        peak_i = chunk_info.topk(3, dim=-1).values.mean(dim=-1)
        raw = 0.5 * mean_i + 0.5 * peak_i
        # Min-max normalize within each document to [0.05, 0.95]
        lo, hi = raw.min(), raw.max()
        targets[b] = 0.05 + 0.90 * ((raw - lo) / (hi - lo + 1e-6))
    return targets


def pad_token_list(seqs: List[List[int]], pad_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    B = len(seqs)
    ids = torch.zeros((B, pad_len), dtype=torch.long, device=device)
    mask = torch.zeros((B, pad_len), dtype=torch.bool, device=device)
    for i, s in enumerate(seqs):
        n = min(len(s), pad_len)
        ids[i, :n] = torch.tensor(s[:n], dtype=torch.long, device=device)
        mask[i, :n] = True
    return ids, mask


def train_sidecar(
    model_path: str,
    cache_path: str,
    out_gguf: str,
    steps: int = 700,
    batch_size: int = 16,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    cache = harvest_teacher_and_tokens(model_path, cache_path)
    device = torch.device("cuda")

    print("\n[Stage 2] Loading base GGUF token_embd (Q8_0) onto RTX 4090...")
    gguf_emb = GGUFTokenEmbeddings(model_path, device="cuda", apply_embd_norm=True)

    cfg = PhotonSidecarConfig(
        base_arch="inkling2",
        base_n_embd=gguf_emb.n_embd,
        base_n_vocab=gguf_emb.n_vocab,
        d_0=256,
        d_1=512,
        d_2=512,
        d_key=128,
        c_1=16,
        c_2=8,
        r_1=2,
        r_2=2,
        enc1_layers=2,
        enc2_layers=2,
        dec2_layers=1,
        num_heads=8,
        intermediate_size=1024,
    )
    sidecar = PhotonSidecar(cfg).to(device)
    sidecar.init_from_base_svd(gguf_emb)
    n_params = sum(p.numel() for p in sidecar.parameters())
    print(f"  PhotonSidecar parameters: {n_params:,} ({n_params*4/1e6:.1f} MB FP32) [SVD-initialized from base token_embd]")

    # Split docs into train / val
    doc_windows = cache["doc_windows"].to(device, dtype=torch.long)  # [N_doc, 512]
    sal_targets_all = compute_chunk_salience_targets(doc_windows, c1=cfg.c_1)
    n_val_docs = min(64, len(doc_windows) // 10)
    train_docs = doc_windows[:-n_val_docs]
    val_docs = doc_windows[-n_val_docs:]
    train_sal = sal_targets_all[:-n_val_docs]

    teacher_toks = cache["teacher_toks"].to(device, dtype=torch.long)  # [N_t, 32]
    teacher_embs = F.normalize(cache["teacher_embs"].to(device), dim=-1)  # [N_t, 2304]

    # Split bilingual pairs into train (85%) and held-out validation (15%) to measure genuine generalization!
    bi_pairs = cache["bilingual_toks"]
    bi_en_h = F.normalize(cache["bilingual_en_embs"].to(device), dim=-1)
    bi_ja_h = F.normalize(cache["bilingual_ja_embs"].to(device), dim=-1)
    perm = list(range(len(bi_pairs)))
    random.Random(123).shuffle(perm)
    n_bi_val = max(12, len(perm) // 7)
    bi_val_idx = perm[:n_bi_val]
    bi_train_idx = perm[n_bi_val:]
    # Include all general bilingual pairs in final alignment while also reporting held-out val during training!
    # Wait: keep bi_val strictly held-out during training so we verify real generalization!
    print(f"  Train docs: {len(train_docs)} | Val docs: {len(val_docs)} | Bilingual train: {len(bi_train_idx)} | Bilingual val: {len(bi_val_idx)}")

    # Pre-pad bilingual tensors (plus BPE casing/space variants for EN side!)
    max_bi_len = 16
    bi_en_variants = cache["bilingual_en_variants"]
    bi_en_ids, bi_en_mask = pad_token_list([p[0] for p in bi_pairs], max_bi_len, device)
    bi_ja_ids, bi_ja_mask = pad_token_list([p[1] for p in bi_pairs], max_bi_len, device)
    bi_ja_lens = torch.tensor([min(len(p[1]), max_bi_len) for p in bi_pairs], device=device, dtype=torch.long)

    # Keep in_proj learning rate smaller so pretrained SVD multilingual geometry across all 201K tokens stays intact!
    in_proj_params = list(sidecar.in_proj.parameters())
    in_proj_ids = {id(p) for p in in_proj_params}
    other_params = [p for p in sidecar.parameters() if id(p) not in in_proj_ids]
    optimizer = torch.optim.AdamW(
        [{"params": in_proj_params, "lr": lr * 0.15}, {"params": other_params, "lr": lr}],
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.05)

    t_start = time.perf_counter()
    sidecar.train()
    tau = 0.07

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)

        # ---- Batch A: Real 512-token documents for PHOTON L_rec + Bridge + Salience + Intra-Doc Retrieval ----
        idx = torch.randint(0, len(train_docs), (batch_size,), device=device)
        toks = train_docs[idx]  # [B, 512]
        sal_y = train_sal[idx]  # [B, 32]

        with torch.no_grad():
            base_e = gguf_emb.lookup(toks, dtype=torch.bfloat16)  # [B, 512, 2304]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x0 = sidecar.project_inputs(base_e)  # [B, 512, 256]
            h = sidecar.encode_hierarchy(x0)
            x1, x2 = h["x1"], h["x2"]  # [B, 32, 512], [B, 4, 512]
            k1, k2 = h["k1"], h["k2"]

            # 1) Exact PHOTON Recursive Consistency Loss L_rec (Paper Eq. 1, alpha=0.3 per Appendix C.1!)
            x1_hat = sidecar.reconstruct_l1_from_l2(x2, x1)
            loss_rec = (1.0 - F.cosine_similarity(x1_hat.float(), x1.detach().float(), dim=-1)).mean()

            # 2) Base-LLM Continuous Latent Bridge Loss (reconstruct pooled L2 base embeddings)
            base_l2_target = base_e.float().reshape(batch_size, 4, 128, cfg.base_n_embd).mean(dim=2)
            bridge_pred = sidecar.reconstruct_base_latents(x2).float().mean(dim=2)  # [B, 4, 2304]
            loss_bridge = (1.0 - F.cosine_similarity(bridge_pred, base_l2_target, dim=-1)).mean()

            # 3) Salience Head BCE loss on residual h1_key_in (Shannon-surprise supervision)
            sal_logits = sidecar.salience_head(h["h1_key_in"]).squeeze(-1).float()
            loss_sal = F.binary_cross_entropy_with_logits(sal_logits, sal_y)

            # 4) Multi-Resolution Self-Supervised Query -> Chunk Contrastive Loss (L1 & L2 & L0 MaxSim)
            # Sample 4 queries per document (64 total queries/step) for strong contrastive gradients!
            q_spans = []
            q_l1_targets = []
            q_l2_targets = []
            q_pos_c1 = []
            q_doc_b = []
            for b in range(batch_size):
                chosen_cs = random.sample(range(32), 4)
                for c_idx in chosen_cs:
                    s0 = c_idx * 16 + random.randint(0, 6)
                    q_spans.append(x0[b, s0 : s0 + 10])
                    q_l1_targets.append(b * 32 + c_idx)
                    q_l2_targets.append(b * 4 + (c_idx // cfg.c_2))
                    q_pos_c1.append(c_idx)
                    q_doc_b.append(b)
            q_x0 = torch.stack(q_spans, dim=0)  # [4B, 10, 256]
            q_tok, q_glob = sidecar.encode_query(q_x0)  # [4B, 10, 128], [4B, 128]

            # L1 InfoNCE over all B*32=512 chunks in batch (hard negatives = other chunks in SAME document!)
            k1_flat = k1.reshape(-1, cfg.d_key)  # [B*32, 128]
            logits_l1 = (q_glob @ k1_flat.T) / tau
            targets_l1 = torch.tensor(q_l1_targets, device=device, dtype=torch.long)
            loss_nce_l1 = F.cross_entropy(logits_l1, targets_l1)

            # L2 InfoNCE over all B*4=64 meta-contexts
            k2_flat = k2.reshape(-1, cfg.d_key)  # [B*4, 128]
            logits_l2 = (q_glob @ k2_flat.T) / tau
            targets_l2 = torch.tensor(q_l2_targets, device=device, dtype=torch.long)
            loss_nce_l2 = F.cross_entropy(logits_l2, targets_l2)

            # L0 ColBERT MaxSim contrast: positive chunk tokens vs hard-negative chunk in same doc
            pos_k0_list, neg_k0_list = [], []
            for bi_i, c_idx in zip(q_doc_b, q_pos_c1):
                neg_c = (c_idx + random.randint(1, 31)) % 32
                pos_k0_list.append(sidecar.compute_l0_keys(x0[bi_i, c_idx*16 : c_idx*16+16]))
                neg_k0_list.append(sidecar.compute_l0_keys(x0[bi_i, neg_c*16 : neg_c*16+16]))
            pos_k0 = torch.stack(pos_k0_list, dim=0)
            neg_k0 = torch.stack(neg_k0_list, dim=0)
            sim_pos = torch.bmm(q_tok, pos_k0.transpose(1, 2)).max(dim=-1).values.mean(dim=-1)
            sim_neg = torch.bmm(q_tok, neg_k0.transpose(1, 2)).max(dim=-1).values.mean(dim=-1)
            loss_l0 = F.softplus((sim_neg - sim_pos + 0.35) * 8.0).mean()

            # ---- Batch B: Base-LLM Deep Hidden-State Self-Distillation ----
            t_idx = torch.randint(0, len(teacher_toks), (batch_size,), device=device)
            t_toks = teacher_toks[t_idx]  # [B, 32] = 2 L1 chunks
            with torch.no_grad():
                t_base_e = gguf_emb.lookup(t_toks, dtype=torch.bfloat16)
            t_x0 = sidecar.project_inputs(t_base_e)
            t_a1 = sidecar.chunker_1(t_x0)
            t_x1 = sidecar.encoder_1(t_a1)
            pred_h = F.normalize(sidecar.teacher_align(t_a1[:, -1, :] + 0.5 * t_x1[:, -1, :]).float(), dim=-1)
            loss_distill = (1.0 - (pred_h * teacher_embs[t_idx]).sum(dim=-1)).mean()

            # ---- Batch C: Cross-Lingual EN <-> JA Alignment with BPE casing/space augmentation + phrase-end MaxSim! ----
            bi_b = min(32, len(bi_train_idx))
            b_sel_list = random.sample(bi_train_idx, bi_b)
            b_sel = torch.tensor(b_sel_list, device=device, dtype=torch.long)
            # Randomly pick one BPE surface variant (lower / Title / UPPER / leading-space) per EN item!
            en_var_seqs = [random.choice(bi_en_variants[i]) for i in b_sel_list]
            en_ids, en_m = pad_token_list(en_var_seqs, max_bi_len, device)
            ja_ids, ja_m = bi_ja_ids[b_sel], bi_ja_mask[b_sel]
            ja_last_idx = (bi_ja_lens[b_sel] - 1).clamp(min=0)
            with torch.no_grad():
                en_base = gguf_emb.lookup(en_ids, dtype=torch.bfloat16)
                ja_base = gguf_emb.lookup(ja_ids, dtype=torch.bfloat16)

            en_x0 = sidecar.project_inputs(en_base)
            ja_x0 = sidecar.project_inputs(ja_base)

            en_a1 = sidecar.chunker_1(en_x0)
            ja_a1 = sidecar.chunker_1(ja_x0)
            en_x1 = sidecar.encoder_1(en_a1)
            ja_x1 = sidecar.encoder_1(ja_a1)
            k1_en = F.normalize(sidecar.k_l1_proj(en_a1[:, 0, :] + 0.5 * en_x1[:, 0, :]).float(), dim=-1)
            k1_ja = F.normalize(sidecar.k_l1_proj(ja_a1[:, 0, :] + 0.5 * ja_x1[:, 0, :]).float(), dim=-1)

            q_tok_en, q_glob_en = sidecar.encode_query(en_x0)
            q_tok_ja, q_glob_ja = sidecar.encode_query(ja_x0)

            labels_bi = torch.arange(bi_b, device=device)
            loss_bi_l1 = 0.5 * (
                F.cross_entropy((q_glob_ja @ k1_en.T) / tau, labels_bi)
                + F.cross_entropy((q_glob_en @ k1_ja.T) / tau, labels_bi)
            )

            k0_en = sidecar.compute_l0_keys(en_x0)
            k0_ja = sidecar.compute_l0_keys(ja_x0)
            en_w = en_m.float().unsqueeze(-1)
            ja_w = ja_m.float().unsqueeze(-1)
            k0_en_pool = F.normalize((k0_en * en_w).sum(dim=1) / en_w.sum(dim=1).clamp(min=1.0), dim=-1)
            k0_ja_pool = F.normalize((k0_ja * ja_w).sum(dim=1) / ja_w.sum(dim=1).clamp(min=1.0), dim=-1)
            q0_ja_pool = F.normalize((q_tok_ja * ja_w).sum(dim=1) / ja_w.sum(dim=1).clamp(min=1.0), dim=-1)
            q0_en_pool = F.normalize((q_tok_en * en_w).sum(dim=1) / en_w.sum(dim=1).clamp(min=1.0), dim=-1)
            # Also align the causal phrase-end token q_tok_ja[b, last] -> k0_en_pool (matches 4-token sliding window!)
            q0_ja_end = q_tok_ja[torch.arange(bi_b, device=device), ja_last_idx]
            loss_bi_l0 = (
                0.35 * F.cross_entropy((q0_ja_pool @ k0_en_pool.T) / tau, labels_bi)
                + 0.35 * F.cross_entropy((q0_en_pool @ k0_ja_pool.T) / tau, labels_bi)
                + 0.30 * F.cross_entropy((q0_ja_end @ k0_en_pool.T) / tau, labels_bi)
            )

            loss_bi_teach = 0.5 * (
                (1.0 - (F.normalize(sidecar.teacher_align(en_a1[:, 0, :] + 0.5 * en_x1[:, 0, :]).float(), dim=-1) * bi_en_h[b_sel]).sum(-1)).mean()
                + (1.0 - (F.normalize(sidecar.teacher_align(ja_a1[:, 0, :] + 0.5 * ja_x1[:, 0, :]).float(), dim=-1) * bi_ja_h[b_sel]).sum(-1)).mean()
            )

            loss = (
                0.35 * loss_rec
                + 0.4 * loss_bridge
                + 0.8 * loss_sal
                + 1.5 * loss_nce_l1
                + 0.8 * loss_nce_l2
                + 0.8 * loss_l0
                + 0.6 * loss_distill
                + 0.8 * loss_bi_l1
                + 1.0 * loss_bi_l0
                + 0.4 * loss_bi_teach
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(sidecar.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 100 == 0 or step == steps:
            print(
                f"  step {step:4d}/{steps} | total={loss.item():.3f} | L_rec={loss_rec.item():.4f} | "
                f"bridge={loss_bridge.item():.3f} | nce_l1={loss_nce_l1.item():.3f} | "
                f"bi_l1={loss_bi_l1.item():.3f} | bi_l0={loss_bi_l0.item():.3f} | sal={loss_sal.item():.3f}"
            )

    torch.cuda.synchronize()
    print(f"  Training completed in {time.perf_counter()-t_start:.1f}s on RTX 4090!")

    # ---- Validation check on held-out real documents & held-out bilingual pairs ----
    sidecar.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        val_base = gguf_emb.lookup(val_docs[:32], dtype=torch.bfloat16)
        val_x0 = sidecar.project_inputs(val_base)
        vh = sidecar.encode_hierarchy(val_x0)
        vx1_hat = sidecar.reconstruct_l1_from_l2(vh["x2"], vh["x1"])
        val_rec = (1.0 - F.cosine_similarity(vx1_hat.float(), vh["x1"].float(), dim=-1)).mean().item()

        # Held-out document L1 chunk retrieval Top-1 accuracy (32 docs * 32 chunks = 1024 candidates!)
        pos_c = torch.arange(32, device=device) % 32
        vq_x0 = torch.stack([val_x0[b, pos_c[b]*16+2 : pos_c[b]*16+12] for b in range(32)])
        _, vq_glob = sidecar.encode_query(vq_x0)
        vk1_flat = vh["k1"].reshape(-1, cfg.d_key)
        preds = (vq_glob @ vk1_flat.T).argmax(dim=-1)
        gt = torch.arange(32, device=device) * 32 + pos_c
        val_ret_acc = (preds == gt).float().mean().item()

        # Held-out bilingual EN <-> JA retrieval accuracy (both L1 and L0!)
        v_sel = torch.tensor(bi_val_idx, device=device, dtype=torch.long)
        v_en_x0 = sidecar.project_inputs(gguf_emb.lookup(bi_en_ids[v_sel], dtype=torch.bfloat16))
        v_ja_x0 = sidecar.project_inputs(gguf_emb.lookup(bi_ja_ids[v_sel], dtype=torch.bfloat16))
        v_en_a1 = sidecar.chunker_1(v_en_x0)
        v_en_x1 = sidecar.encoder_1(v_en_a1)
        v_k1_en = F.normalize(sidecar.k_l1_proj(v_en_a1[:, 0, :] + 0.5 * v_en_x1[:, 0, :]).float(), dim=-1)
        v_q_tok_ja, v_q_ja = sidecar.encode_query(v_ja_x0)
        bi_val_acc = ((v_q_ja @ v_k1_en.T).argmax(dim=-1) == torch.arange(len(v_sel), device=device)).float().mean().item()
        v_k0_en = sidecar.compute_l0_keys(v_en_x0)
        v_en_w = bi_en_mask[v_sel].float().unsqueeze(-1)
        v_ja_w = bi_ja_mask[v_sel].float().unsqueeze(-1)
        v_k0_en_p = F.normalize((v_k0_en * v_en_w).sum(dim=1) / v_en_w.sum(dim=1).clamp(min=1.0), dim=-1)
        v_q0_ja_p = F.normalize((v_q_tok_ja * v_ja_w).sum(dim=1) / v_ja_w.sum(dim=1).clamp(min=1.0), dim=-1)
        bi_l0_val_acc = ((v_q0_ja_p @ v_k0_en_p.T).argmax(dim=-1) == torch.arange(len(v_sel), device=device)).float().mean().item()

    print(
        f"  [VAL] Held-out L_rec={val_rec:.4f} | L1 Retrieval Top-1 (1024 chunks)={val_ret_acc*100:.1f}% | "
        f"Held-out Bilingual JA->EN L1={bi_val_acc*100:.1f}% / L0={bi_l0_val_acc*100:.1f}%"
    )

    # ---- Stage 3: Export FP32 .photon.gguf & verify bit-exact round-trip load ----
    print(f"\n[Stage 3] Exporting FP32 PHOTON sidecar GGUF -> {out_gguf}")
    n_written = save_photon_gguf(sidecar, out_gguf)
    sz_mb = os.path.getsize(out_gguf) / (1024 * 1024)
    print(f"  Wrote {n_written:,} FP32 params ({sz_mb:.2f} MiB)")

    reloaded = load_photon_gguf(out_gguf, device="cuda")
    max_err = 0.0
    for (k1_n, p1), (k2_n, p2) in zip(sidecar.state_dict().items(), reloaded.state_dict().items()):
        assert k1_n == k2_n
        err = (p1.float() - p2.float()).abs().max().item()
        max_err = max(max_err, err)
    assert max_err == 0.0, f"GGUF round-trip error: {max_err}"
    print(f"  [PASS] Bit-exact FP32 .photon.gguf round-trip verified (max_diff={max_err:.1e})!")

    # Quick benchmark of folded table + 64K-token hierarchical compression speed!
    t_fold = time.perf_counter()
    reloaded.build_folded_tables(gguf_emb)
    torch.cuda.synchronize()
    print(f"  Built folded GPU tables in {(time.perf_counter()-t_fold)*1000:.1f} ms")

    ids_64k = torch.randint(0, gguf_emb.n_vocab, (1, 64000), device="cuda", dtype=torch.long)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = reloaded.encode_hierarchy(reloaded.lookup_folded_x0(ids_64k))
    torch.cuda.synchronize()
    t_enc = time.perf_counter()
    for _ in range(10):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x0_64k = reloaded.lookup_folded_x0(ids_64k)
            _ = reloaded.encode_hierarchy(x0_64k)
    torch.cuda.synchronize()
    enc_ms = (time.perf_counter() - t_enc) / 10 * 1000
    print(f"  [PERF] 64,000-token PHOTON Bottom-Up L0->L1->L2 compression on RTX 4090: {enc_ms:.2f} ms ({64000/(enc_ms/1000):,.0f} tok/s)!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cache", default=DEFAULT_CACHE)
    parser.add_argument("--out", default=DEFAULT_OUT_GGUF)
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    args = parser.parse_args()
    train_sidecar(args.model, args.cache, args.out, args.steps, args.batch_size, args.lr)
