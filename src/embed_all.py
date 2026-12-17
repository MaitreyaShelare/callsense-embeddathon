"""Embed every line (documents, no instruction, 2048-d) and FABRIC texts. Resumable.

Writes cache/emb/lines_<chunk>.npy (float16) per CHUNK lines, then merges them into
cache/lines_emb.npy. FABRIC: questions embedded twice (as queries with the instruction, and
as documents without it), answers as documents: cache/fabric_{q_query,q_doc,a_doc}.npy.
"""
import concurrent.futures as cf
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from param2 import QUERY_INSTRUCTION, embed  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
C = ROOT / "cache"
EMB = C / "emb"
import os
BATCH, CHUNK, WORKERS = 64, 4096, int(os.environ.get("EMB_WORKERS", "8"))


def embed_many(texts, instruction=None):
    batches = [texts[i:i + BATCH] for i in range(0, len(texts), BATCH)]
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        res = list(ex.map(lambda b: embed(b, instruction=instruction), batches))
    return np.asarray([v for r in res for v in r], dtype=np.float32)


def main():
    EMB.mkdir(parents=True, exist_ok=True)
    lines = pd.read_parquet(C / "lines.parquet")
    texts = lines.text.tolist()
    n_chunks = (len(texts) + CHUNK - 1) // CHUNK
    t0 = time.time()
    for k in range(n_chunks):
        p = EMB / f"lines_{k:04d}.npy"
        if p.exists():
            continue
        v = embed_many(texts[k * CHUNK:(k + 1) * CHUNK])
        np.save(p, v.astype(np.float16))
        done = (k + 1) * CHUNK
        el = time.time() - t0
        print(f"chunk {k + 1}/{n_chunks}  {min(done, len(texts))} lines  {el:.0f}s", flush=True)
    allv = np.concatenate([np.load(EMB / f"lines_{k:04d}.npy") for k in range(n_chunks)])
    assert len(allv) == len(texts), (len(allv), len(texts))
    np.save(C / "lines_emb.npy", allv)
    print("lines_emb:", allv.shape, flush=True)

    fb = pd.read_parquet(C / "fabric_texts.parquet")
    q = fb[fb.kind == "question"].text.tolist()
    a = fb[fb.kind == "answer"].text.tolist()
    np.save(C / "fabric_q_query.npy", embed_many(q, QUERY_INSTRUCTION).astype(np.float16))
    np.save(C / "fabric_q_doc.npy", embed_many(q).astype(np.float16))
    np.save(C / "fabric_a_doc.npy", embed_many(a).astype(np.float16))
    print("fabric done; total", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
