"""Quick probe of GGUFTokenEmbeddings speed + Inkling-2-Mini deep vs layer-0 cross-lingual alignment."""

import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from photon.bridge import LlamaModel
from photon.gguf_embd import GGUFTokenEmbeddings

MODEL_PATH = r"C:\Users\adyba\Downloads\Inkling-2-Mini-UD-Q4_K_XL.gguf"


def main():
    t0 = time.perf_counter()
    emb = GGUFTokenEmbeddings(MODEL_PATH, device="cuda")
    print(f"Loaded token_embd in {time.perf_counter()-t0:.2f}s | VRAM: {emb.vram_bytes/1e6:.1f} MB | shape=({emb.n_vocab}, {emb.n_embd})")

    # Speed benchmark for 64K token lookup on GPU
    ids_64k = torch.randint(0, emb.n_vocab, (64000,), device="cuda", dtype=torch.long)
    _ = emb.lookup(ids_64k)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(10):
        x = emb.lookup(ids_64k)
    torch.cuda.synchronize()
    print(f"64K token GPU Q8_0 lookup latency: {(time.perf_counter()-t1)/10*1000:.2f} ms | out={tuple(x.shape)} {x.dtype}")

    # Test cross-lingual cosine similarity (general domain concepts)
    m = LlamaModel(MODEL_PATH, n_gpu_layers=-1)
    ctx = m.create_context(n_ctx=512, n_batch=512, n_ubatch=512, flash_attn=1)
    pairs = [
        ("water", "水"),
        ("hospital", "病院"),
        ("train", "電車"),
        ("confirmed", "確定"),
        ("draft", "下書き"),
        ("destination", "目的地"),
        ("water", "train"),  # unrelated control
    ]
    print("\nCross-lingual cosine similarity (Layer-0 token_embd vs Layer-48 Inkling hidden state):")
    for en, ja in pairs:
        t_en = m.tokenize(en, add_special=False)
        t_ja = m.tokenize(ja, add_special=False)
        e0_en = emb.lookup(torch.tensor(t_en, device="cuda")).float().mean(0)
        e0_ja = emb.lookup(torch.tensor(t_ja, device="cuda")).float().mean(0)
        c0 = F.cosine_similarity(e0_en.unsqueeze(0), e0_ja.unsqueeze(0)).item()

        h_en = torch.from_numpy(ctx.extract_last_embedding(m.tokenize(f"Concept: {en}", add_special=True)))
        h_ja = torch.from_numpy(ctx.extract_last_embedding(m.tokenize(f"概念: {ja}", add_special=True)))
        c48 = F.cosine_similarity(h_en.unsqueeze(0), h_ja.unsqueeze(0)).item()
        print(f"  {en:12s} <-> {ja:8s} | L0 cos={c0:+.3f} | L48 deep cos={c48:+.3f}")

    ctx.close()
    m.close()


if __name__ == "__main__":
    main()
