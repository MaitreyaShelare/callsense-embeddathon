"""Embedding-judge evaluation v2 on an ICFD subset (ICFD_TAG). No model calls.

Fixes from v1: calibration is done on scenarios that are held out from the index too, so thresholds
are picked under the same "new scenario" conditions they are tested in.

Protocol (scenario held out), repeated over FOLDS random scenario partitions:
  scenarios -> 50% index, 20% calibration, 30% test (disjoint).
  The index holds labelled lines (or calls). Calibration picks lo/hi for the three bands.
Scores per call:
  knn      fraction of fraud-positive lines among the k nearest index lines, max over the call's lines
  contrast mean sim to the k nearest fraud lines minus mean sim to the k nearest normal lines, max over lines
  call     kNN on whole-call vectors
  ens      rank average of the available line-level scores (+ rule text if present)
Also a learning curve: coverage at 95% accuracy as the index grows.
"""
import itertools
import os
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from icfd_granularity import OUT, auc  # noqa: E402

FOLDS = int(os.environ.get("FOLDS", "3"))
UNITS = [u for u in os.environ.get("UNITS", "line,window3,exchange").split(",") if (OUT / f"{u}_emb.npy").exists()]
K = int(os.environ.get("K", "20"))
AGENT_ONLY = os.environ.get("AGENT_ONLY", "0") == "1"
AGG = os.environ.get("AGG", "max")  # max | top2 | top3
TARGETS = (0.90, 0.95, 0.98)


def topk_sims(Q, X, k):
    sims = np.empty((len(Q), k), dtype=np.float32)
    idxs = np.empty((len(Q), k), dtype=np.int64)
    for s in range(0, len(Q), 4096):
        S = Q[s:s + 4096] @ X.T
        i = np.argpartition(-S, k, axis=1)[:, :k]
        idxs[s:s + 4096] = i
        sims[s:s + 4096] = np.take_along_axis(S, i, 1)
    return sims, idxs


def line_scores(E, ci, yl, idx_calls, query_calls, k):
    mi = np.isin(ci, idx_calls)
    X, y = E[mi], yl[mi]
    mq = np.isin(ci, query_calls)
    Q = E[mq]
    sims, idxs = topk_sims(Q, X, k)
    w = np.exp((sims - sims.max(1, keepdims=True)) / 0.05)
    knn = (w * y[idxs]).sum(1) / w.sum(1)
    Xp, Xn = X[y == 1], X[y == 0]
    sp, _ = topk_sims(Q, Xp, min(k, len(Xp) - 1))
    sn, _ = topk_sims(Q, Xn, min(k, len(Xn) - 1))
    contrast = sp.mean(1) - sn.mean(1)
    g = ci[mq]
    if AGG == "max":
        agg = lambda v: pd.Series(v).groupby(g).max().reindex(query_calls).to_numpy()
    else:
        n = int(AGG[3:])
        agg = lambda v: pd.Series(v).groupby(g).apply(lambda x: x.nlargest(n).mean()).reindex(query_calls).to_numpy()
    return agg(knn), agg(contrast)


def call_scores(C, yc, idx_calls, query_calls, k):
    sims, idxs = topk_sims(C[query_calls], C[idx_calls], k)
    w = np.exp((sims - sims.max(1, keepdims=True)) / 0.05)
    return (w * yc[idx_calls][idxs]).sum(1) / w.sum(1)


def pick_band(y, s, target):
    qs = np.unique(np.quantile(s, np.linspace(0, 1, 81)))
    qs = np.concatenate([[s.min() - 1], qs, [s.max() + 1]])
    best = (0.0, qs[0], qs[-1])
    for lo, hi in itertools.combinations_with_replacement(qs, 2):
        auto = (s <= lo) | (s >= hi)
        if not auto.any():
            continue
        acc = ((s >= hi)[auto] == y[auto]).mean()
        if acc >= target and auto.mean() > best[0]:
            best = (auto.mean(), lo, hi)
    return best[1], best[2]


def apply_band(y, s, lo, hi):
    auto = (s <= lo) | (s >= hi)
    acc = float(((s >= hi)[auto] == y[auto]).mean()) if auto.any() else float("nan")
    missed = float(((s <= lo) & (y == 1)).sum() / max(1, (y == 1).sum()))
    return float(auto.mean()), acc, missed


def rank(v):
    return pd.Series(v).rank(pct=True).to_numpy()


def evaluate(calls, lines, emb, C, rule, rng, index_frac=1.0):
    yc = calls.verdict.to_numpy()
    ci, yl = lines.ci.to_numpy(), lines.pos.to_numpy()
    scen = calls.scenario.unique().copy()
    rng.shuffle(scen)
    n = len(scen)
    s_idx, s_cal, s_te = set(scen[:n // 2]), set(scen[n // 2:n // 2 + n // 5]), set(scen[n // 2 + n // 5:])
    idx_c = np.where(calls.scenario.isin(s_idx))[0]
    if index_frac < 1.0:
        idx_c = rng.choice(idx_c, max(20, int(len(idx_c) * index_frac)), replace=False)
    cal_c = np.where(calls.scenario.isin(s_cal))[0]
    te_c = np.where(calls.scenario.isin(s_te))[0]
    both = np.concatenate([cal_c, te_c])
    sc = {}
    for u, E in emb.items():
        knn, con = line_scores(E, ci, yl, idx_c, both, K)
        sc[f"{u}.knn"], sc[f"{u}.contrast"] = knn, con
    if C is not None:
        sc["call.knn"] = call_scores(C, yc, idx_c, both, K)
    line_keys = [k for k in sc if not k.startswith("call")]
    sc["ens.lines"] = np.mean([rank(sc[k]) for k in line_keys], 0)
    if rule is not None:
        sc["ens.lines+rule"] = 0.75 * sc["ens.lines"] + 0.25 * rank(rule[both])
    out = []
    ncal = len(cal_c)
    for name, s in sc.items():
        r = dict(variant=name, auc=auc(yc[te_c], s[ncal:]), n_index=len(idx_c), n_test=len(te_c))
        for t in TARGETS:
            lo, hi = pick_band(yc[cal_c], s[:ncal], t)
            cov, acc, missed = apply_band(yc[te_c], s[ncal:], lo, hi)
            r[f"cov@{t}"], r[f"acc@{t}"], r[f"missed@{t}"] = cov, acc, missed
        out.append(r)
    return out


def main():
    calls = pd.read_parquet(OUT / "calls.parquet")
    lines = pd.read_parquet(OUT / "lines.parquet")
    emb = {u: np.load(OUT / f"{u}_emb.npy").astype(np.float32) for u in UNITS}
    if AGENT_ONLY:
        keep = (lines.speaker == "Agent").to_numpy()
        emb = {u: E[keep] for u, E in emb.items()}
        lines = lines[keep].reset_index(drop=True)
    C = np.load(OUT / "call_emb.npy").astype(np.float32) if (OUT / "call_emb.npy").exists() else None
    rp = OUT / "ruletext_exchange_callscore.npy"
    if not rp.exists():
        rp = OUT / "ruletext_line_callscore.npy"
    rule = np.load(rp) if rp.exists() else None
    print("tag", OUT.name, "agent_only", AGENT_ONLY, "agg", AGG, "units", UNITS, "call", C is not None, "rule", rule is not None, "K", K, flush=True)
    rows = []
    for f in range(FOLDS):
        for r in evaluate(calls, lines, emb, C, rule, np.random.default_rng(100 + f)):
            r["fold"] = f
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"judge_eval_K{K}_agent{int(AGENT_ONLY)}_{AGG}.csv", index=False)
    summ = df.groupby("variant").mean(numeric_only=True).drop(columns="fold").sort_values("cov@0.95", ascending=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(summ.to_string())

    if os.environ.get("CURVE", "1") == "1":
        best = summ.index[0]
        crows = []
        for frac in (0.02, 0.05, 0.1, 0.25, 0.5, 1.0):
            for f in range(FOLDS):
                for r in evaluate(calls, lines, emb, None, rule, np.random.default_rng(200 + f), index_frac=frac):
                    if r["variant"] in (best, "ens.lines", "ens.lines+rule", "line.knn"):
                        r["frac"] = frac
                        crows.append(r)
        cdf = pd.DataFrame(crows)
        cdf.to_csv(OUT / f"learning_curve_K{K}.csv", index=False)
        with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
            print(cdf.groupby(["variant", "frac"])[["n_index", "auc", "cov@0.95", "acc@0.95", "cov@0.9", "acc@0.9"]].mean().to_string())


if __name__ == "__main__":
    main()
