"""Can the embedding judge replace the LLM judge on most calls? Triage analysis on the ICFD subset.

No model calls: reuses the embeddings from icfd_granularity.py.
For each scoring variant, a call's score s in [0,1]. Two thresholds lo < hi split calls into
CLEAR (s <= lo), FLAG (s >= hi) and UNSURE (send to LLM). Thresholds are picked on a calibration
part of the labelled half so that the auto-decided calls reach a target accuracy, then applied to
the test half. Reports coverage (share decided without an LLM) and accuracy on those calls.

Variants: unit in {line, exchange, window3, call}, k in {5,10,20,50}, plain or similarity-weighted
votes, and ensembles that average the line, exchange and window3 call scores.
"""
import itertools
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from icfd_granularity import OUT, SEED, auc  # noqa: E402

TARGETS = (0.90, 0.95, 0.98)
import os
K_LIST = tuple(int(x) for x in os.environ.get("K_LIST", "5,10,20,50").split(","))


def knn_score(Q, X, y, k, weighted):
    out = np.empty(len(Q), dtype=np.float32)
    for s in range(0, len(Q), 2048):
        S = Q[s:s + 2048] @ X.T
        idx = np.argpartition(-S, k, axis=1)[:, :k]
        if weighted:
            w = np.take_along_axis(S, idx, 1)
            w = np.exp((w - w.max(1, keepdims=True)) / 0.05)
            out[s:s + 2048] = (w * y[idx]).sum(1) / w.sum(1)
        else:
            out[s:s + 2048] = y[idx].mean(1)
    return out


def triage(y_cal, s_cal, y_te, s_te, target):
    """Pick lo/hi on calibration to maximise coverage with auto-decided accuracy >= target."""
    qs = np.unique(np.concatenate([[-1, 2], np.quantile(s_cal, np.linspace(0, 1, 41))]))
    best = None
    for lo, hi in itertools.combinations_with_replacement(qs, 2):
        auto = (s_cal <= lo) | (s_cal >= hi)
        if auto.sum() == 0:
            continue
        pred = s_cal >= hi
        acc = (pred[auto] == y_cal[auto]).mean()
        cov = auto.mean()
        if acc >= target and (best is None or cov > best[0]):
            best = (cov, lo, hi)
    if best is None:
        return dict(cov=0.0, acc=np.nan, lo=np.nan, hi=np.nan, clear=0.0, flag=0.0)
    _, lo, hi = best
    auto = (s_te <= lo) | (s_te >= hi)
    pred = s_te >= hi
    acc = float((pred[auto] == y_te[auto]).mean()) if auto.any() else np.nan
    return dict(cov=float(auto.mean()), acc=acc, lo=float(lo), hi=float(hi),
                clear=float((s_te <= lo).mean()), flag=float((s_te >= hi).mean()),
                missed_fraud=float(((s_te <= lo) & (y_te == 1)).sum() / max(1, (y_te == 1).sum())))


def main():
    calls = pd.read_parquet(OUT / "calls.parquet")
    lines = pd.read_parquet(OUT / "lines.parquet")
    yc = calls.verdict.to_numpy()
    ci, yl = lines.ci.to_numpy(), lines.pos.to_numpy()
    rng = np.random.default_rng(SEED)
    splits = {"random": rng.random(len(calls)) < 0.5}
    scen = calls.scenario.unique(); rng.shuffle(scen)
    splits["scenario_held_out"] = calls.scenario.isin(set(scen[: len(scen) // 2])).to_numpy()
    E = {u: np.load(OUT / f"{u}_emb.npy").astype(np.float32) for u in ("line", "exchange", "window3", "call")}
    rows = []
    for sname, is_test in splits.items():
        tr_c, te_c = np.where(~is_test)[0], np.where(is_test)[0]
        cal = rng.random(len(tr_c)) < 0.3
        idx_c, cal_c = tr_c[~cal], tr_c[cal]
        for k, weighted in itertools.product(K_LIST, (False, True)):
            sc = {}
            for u, M in E.items():
                if u == "call":
                    X, y = M[idx_c], yc[idx_c]
                    sc[u] = (knn_score(M[cal_c], X, y, k, weighted), knn_score(M[te_c], X, y, k, weighted))
                else:
                    m_idx = np.isin(ci, idx_c)
                    X, y = M[m_idx], yl[m_idx]

                    def per_call(cset):
                        m = np.isin(ci, cset)
                        ls = knn_score(M[m], X, y, k, weighted)
                        return pd.Series(ls).groupby(ci[m]).max().reindex(cset).to_numpy()
                    sc[u] = (per_call(cal_c), per_call(te_c))
            sc["line+exchange"] = tuple((sc["line"][i] + sc["exchange"][i]) / 2 for i in (0, 1))
            sc["line+exch+win"] = tuple((sc["line"][i] + sc["exchange"][i] + sc["window3"][i]) / 3 for i in (0, 1))
            rt_path = OUT / "ruletext_exchange_callscore.npy"
            if rt_path.exists():
                rt = np.load(rt_path)
                rk = pd.Series(rt).rank(pct=True).to_numpy()  # unsupervised rank over all calls
                ens = sc["line+exch+win"]
                sc["ens+ruletext"] = (0.7 * ens[0] + 0.3 * rk[cal_c], 0.7 * ens[1] + 0.3 * rk[te_c])
                sc["ruletext_only"] = (rk[cal_c], rk[te_c])
            for name, (s_cal, s_te) in sc.items():
                r = dict(split=sname, variant=name, k=k, weighted=weighted, auc=round(auc(yc[te_c], s_te), 4))
                for t in TARGETS:
                    tr = triage(yc[cal_c], s_cal, yc[te_c], s_te, t)
                    r[f"cov@{t}"] = round(tr["cov"], 3)
                    r[f"acc@{t}"] = round(tr["acc"], 3) if tr["acc"] == tr["acc"] else None
                    r[f"missed@{t}"] = round(tr.get("missed_fraud", 0), 3)
                rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "triage.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
        for sname in splits:
            d = df[df.split == sname].sort_values("cov@0.95", ascending=False)
            print(f"\n=== {sname}: top 12 by coverage at 95% accuracy ===")
            print(d.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
