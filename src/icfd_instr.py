"""Does a classification instruction make the embedding a better judge? (ICFD subset)

Re-embeds the subset's lines with one task instruction (applied to index and query lines alike, the way
MTEB classification tasks use an instruction), saved as <OUT>/line_instr_emb.npy, then judge_eval can
compare UNITS=line,line_instr. Model calls: /v1/embeddings with the instruction below.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from embed_all import embed_many  # noqa: E402
from icfd_granularity import OUT  # noqa: E402

INSTR = "Classify whether this line from a phone call is part of a fraud or scam attempt"


def main():
    p = OUT / "line_instr_emb.npy"
    if not p.exists():
        texts = pd.read_parquet(OUT / "units_line.parquet").text.tolist()
        np.save(p, embed_many(texts, instruction=INSTR).astype(np.float16))
    print("saved", p, flush=True)


if __name__ == "__main__":
    main()
