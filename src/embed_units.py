"""Embed one unit table as documents (no instruction, 2048-d, float16). Resumable.

Usage: python src/embed_units.py <name> [<name> ...]
Reads cache/units_<name>.parquet, writes chunks to cache/emb_<name>/ and cache/<name>_emb.npy.
"""
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from embed_all import CHUNK, embed_many  # noqa: E402

C = pathlib.Path(__file__).resolve().parent.parent / "cache"


def run(name):
    texts = pd.read_parquet(C / f"units_{name}.parquet").text.tolist()
    d = C / f"emb_{name}"
    d.mkdir(exist_ok=True)
    n = (len(texts) + CHUNK - 1) // CHUNK
    t0 = time.time()
    for k in range(n):
        p = d / f"{k:04d}.npy"
        if not p.exists():
            np.save(p, embed_many(texts[k * CHUNK:(k + 1) * CHUNK]).astype(np.float16))
            print(f"{name} chunk {k + 1}/{n} {time.time() - t0:.0f}s", flush=True)
    v = np.concatenate([np.load(d / f"{k:04d}.npy") for k in range(n)])
    assert len(v) == len(texts)
    np.save(C / f"{name}_emb.npy", v)
    print(f"{name} done {v.shape} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
