"""Score the embedding judge on ICFD's own test split and cross-domain split, for comparison with
the paper's baselines (Gemma-2 zero-shot F1 35.8 on the test split).

The index is all calls of the 6k train subset (cache/icfd_6k). The threshold for the binary verdict is
picked on the 6k subset by a scenario-held-out fold (best F1), so nothing from test is used to tune.
Embeds the external calls' lines (documents, no instruction) into cache/icfd_ext/.
Model calls: /v1/embeddings.
"""
import json
import pathlib
import random
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from embed_all import embed_many  # noqa: E402
from icfd_granularity import ROOT, read_split  # noqa: E402
from judge_eval import line_scores  # noqa: E402

IDX = ROOT / "cache" / "icfd_6k"
EXT = ROOT / "cache" / "icfd_ext"
N_PER = 1000
K = 20


def build():
    EXT.mkdir(parents=True, exist_ok=True)
    if (EXT / "lines.parquet").exists():
        return
    rows, lines = [], []
    for split in ("test", "cross_domain"):
        calls = list(read_split(split))
        random.Random(0).shuffle(calls)
        for c in calls[:N_PER]:
            ci = len(rows)
            rows.append(dict(split=split, domain=c["release_metadata"].get("domain"), case_type=c["scenario"]["case_type"],
                             verdict=int(c["final_verdict"] == "YES")))
            for i, t in enumerate(c["transcript"]):
                lines.append(dict(ci=ci, turn=i, text=t["text"]))
    pd.DataFrame(rows).to_parquet(EXT / "calls.parquet", index=False)
    pd.DataFrame(lines).to_parquet(EXT / "lines.parquet", index=False)


def main():
    build()
    calls = pd.read_parquet(EXT / "calls.parquet")
    lines = pd.read_parquet(EXT / "lines.parquet")
    p = EXT / "line_emb.npy"
    if not p.exists():
        np.save(p, embed_many(lines.text.tolist()).astype(np.float16))
    E_ext = np.load(p).astype(np.float32)

    icalls = pd.read_parquet(IDX / "calls.parquet")
    ilines = pd.read_parquet(IDX / "lines.parquet")
    E_idx = np.load(IDX / "line_emb.npy").astype(np.float32)
    yc_i = icalls.verdict.to_numpy()

    # threshold from a scenario-held-out fold inside the 6k subset (best F1)
    rng = np.random.default_rng(7)
    scen = icalls.scenario.unique().copy(); rng.shuffle(scen)
    hold = icalls.scenario.isin(set(scen[: len(scen) // 3])).to_numpy()
    idx_c, q_c = np.where(~hold)[0], np.where(hold)[0]
    knn, _ = line_scores(E_idx, ilines.ci.to_numpy(), ilines.pos.to_numpy(), idx_c, q_c, K)
    cands = np.unique(np.quantile(knn, np.linspace(0, 1, 101)))

    def f1(y, s, t):
        pr = s >= t; tp = (pr & (y == 1)).sum(); fp = (pr & (y == 0)).sum(); fn = (~pr & (y == 1)).sum()
        return 2 * tp / max(1, 2 * tp + fp + fn)
    thr = max(cands, key=lambda t: f1(yc_i[q_c], knn, t))

    # score external calls against the full 6k index
    E_all = np.concatenate([E_idx, E_ext])
    ci_all = np.concatenate([ilines.ci.to_numpy(), lines.ci.to_numpy() + len(icalls)])
    y_all = np.concatenate([ilines.pos.to_numpy(), np.zeros(len(lines), dtype=int)])
    ext_ids = np.arange(len(calls)) + len(icalls)
    s_ext, _ = line_scores(E_all, ci_all, y_all, np.arange(len(icalls)), ext_ids, K)
    calls["score"] = s_ext
    calls["pred"] = (s_ext >= thr).astype(int)
    out = []
    for split, g in calls.groupby("split"):
        y, pr = g.verdict.to_numpy(), g.pred.to_numpy()
        tp = int(((pr == 1) & (y == 1)).sum()); fp = int(((pr == 1) & (y == 0)).sum()); fn = int(((pr == 0) & (y == 1)).sum())
        out.append(dict(split=split, n=len(g), fraud_share=round(y.mean(), 3), thr=round(float(thr), 3),
                        precision=round(tp / max(1, tp + fp), 3), recall=round(tp / max(1, tp + fn), 3),
                        f1=round(2 * tp / max(1, 2 * tp + fp + fn), 3), accuracy=round(float((pr == y).mean()), 3)))
    res = pd.DataFrame(out)
    res.to_csv(EXT / "results.csv", index=False)
    print(res.to_string(index=False))
    print(calls.groupby(["split", "case_type"]).pred.mean().round(3).to_string())
    print(calls[calls.split == "cross_domain"].groupby("domain").pred.mean().round(3).to_string())


if __name__ == "__main__":
    main()
