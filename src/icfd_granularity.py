"""Granularity experiment on an ICFD-31k subset: which unit of text should an embedding judge read?

Stages (each cached under cache/icfd_sub/):
  subset  sample N calls from the ICFD *train* split, balanced by domain x verdict (val/test are ~99% fraud)
  units   build texts per granularity: line, line_labeled, exchange, window3, call, call_policyfree
  embed   embed each granularity as documents (no instruction)
  eval    kNN judge, no training. Two splits: random 50/50 by call, and scenario-held-out
          (no scenario_id/domain pair in both halves, so near-duplicate scenario calls can't leak).

Line-level judging: a line in a fraud call is positive once the chunk-level verdict has turned YES
(by timestamp); lines in normal calls are negative. A call's score is the max over its lines of
the fraction of fraud-positive lines among the line's k nearest labelled lines.
Call-level judging: the fraction of fraud calls among the k nearest labelled calls.
Model calls: /v1/embeddings only (documents, no instruction).
"""
import collections
import json
import pathlib
import random
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "datasets" / "icfd" / "source_conversations"
OUT = ROOT / "cache" / __import__("os").environ.get("ICFD_TAG", "icfd_sub")
N_CALLS = int(__import__("os").environ.get("ICFD_N", "1200"))
SEED = 0
UNITS = __import__("os").environ.get("ICFD_UNITS", "line,line_labeled,exchange,window3,call").split(",")


def read_split(split):
    for f in sorted(SRC.glob(f"{split}-*.jsonl.zst")):
        p = subprocess.run(["zstd", "-dcq", str(f)], capture_output=True, check=True)
        for line in p.stdout.decode("utf-8").splitlines():
            yield json.loads(line)


def stage_subset():
    calls = list(read_split("train"))
    rng = random.Random(SEED)
    groups = collections.defaultdict(list)
    for c in calls:
        groups[(c["release_metadata"]["domain"], c["final_verdict"])].append(c)
    per = max(1, N_CALLS // len(groups))
    pick = []
    for k in sorted(groups):
        g = groups[k]
        rng.shuffle(g)
        pick += g[:per]
    rows = []
    for c in pick:
        onset = next((ch["timestamp"] for ch in c.get("chunk_level_analysis") or [] if ch.get("verdict_at_chunk") == "YES"), None)
        rows.append(dict(cid=c["release_metadata"]["conversation_uid"], domain=c["release_metadata"]["domain"],
                         scenario=f'{c["release_metadata"]["domain"]}#{c["scenario"]["scenario_id"]}',
                         case_type=c["scenario"]["case_type"], verdict=int(c["final_verdict"] == "YES"),
                         onset=onset, policy=c["scenario"].get("policy", ""), violated=json.dumps(c.get("violated_policies") or [], ensure_ascii=False), transcript=json.dumps(c["transcript"], ensure_ascii=False)))
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "calls.parquet", index=False)
    print("subset calls:", len(df), df.groupby(["domain", "verdict"]).size().unstack().to_dict(), "scenarios:", df.scenario.nunique())


def stage_units():
    calls = pd.read_parquet(OUT / "calls.parquet")
    lines, units = [], {u: [] for u in ("line", "line_labeled", "exchange", "window3", "call")}
    for ci, c in enumerate(calls.itertuples()):
        tr = json.loads(c.transcript)
        labs = [f'{t["speaker"]}: {t["text"]}' for t in tr]
        for i, t in enumerate(tr):
            try:
                ts = float(t.get("timestamp_end", 0))
            except (TypeError, ValueError):  # a few records hold strings like "1.21*100"
                ts = lines[-1]["ts"] if lines and lines[-1]["ci"] == ci else 0.0
            pos = int(c.verdict == 1 and c.onset is not None and not pd.isna(c.onset) and ts >= c.onset - 10)
            lid = len(lines)
            lines.append(dict(lid=lid, ci=ci, turn=i, speaker=t["speaker"], ts=ts, pos=pos))
            units["line"].append((lid, ci, t["text"]))
            units["line_labeled"].append((lid, ci, labs[i]))
            units["window3"].append((lid, ci, "\n".join(labs[max(0, i - 2):i + 1])))
            prev = labs[i - 1] + "\n" if i > 0 else ""
            units["exchange"].append((lid, ci, prev + labs[i]))
        units["call"].append((-1, ci, "\n".join(labs)[:6000]))
    pd.DataFrame(lines).to_parquet(OUT / "lines.parquet", index=False)
    for u, rows in units.items():
        if u not in UNITS:
            continue
        pd.DataFrame(rows, columns=["lid", "ci", "text"]).to_parquet(OUT / f"units_{u}.parquet", index=False)
        print(u, len(rows))


def stage_embed():
    from embed_all import embed_many
    for u in UNITS:
        p = OUT / f"{u}_emb.npy"
        if p.exists():
            continue
        texts = pd.read_parquet(OUT / f"units_{u}.parquet").text.tolist()
        np.save(p, embed_many(texts).astype(np.float16))
        print("embedded", u, len(texts), flush=True)


def knn_frac(Q, X, y, k, exclude_same=None, q_groups=None, x_groups=None):
    """Fraction of positive labels among the k nearest rows of X for each row of Q (blocked)."""
    out = np.empty(len(Q), dtype=np.float32)
    for s in range(0, len(Q), 2048):
        S = Q[s:s + 2048] @ X.T
        idx = np.argpartition(-S, k, axis=1)[:, :k]
        out[s:s + 2048] = y[idx].mean(1)
    return out


def metrics(y, score, thr):
    pred = score >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def auc(y, s):
    order = np.argsort(s)
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    n1 = (y == 1).sum(); n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def best_thr(y, s):
    cands = np.unique(np.quantile(s, np.linspace(0, 1, 101)))
    return max(cands, key=lambda t: metrics(y, s, t)[2])


def stage_eval(k=10):
    calls = pd.read_parquet(OUT / "calls.parquet")
    lines = pd.read_parquet(OUT / "lines.parquet")
    yc = calls.verdict.to_numpy()
    rng = np.random.default_rng(SEED)
    splits = {"random": rng.random(len(calls)) < 0.5}
    scen = calls.scenario.unique(); rng.shuffle(scen)
    held = set(scen[: len(scen) // 2])
    splits["scenario_held_out"] = calls.scenario.isin(held).to_numpy()
    res = []
    for sname, is_test in splits.items():
        tr_c, te_c = np.where(~is_test)[0], np.where(is_test)[0]
        # split the train calls again so the threshold is picked on data the kNN didn't index
        cal = rng.random(len(tr_c)) < 0.3
        idx_c, cal_c = tr_c[~cal], tr_c[cal]
        for u in UNITS:
            E = np.load(OUT / f"{u}_emb.npy").astype(np.float32)
            if u == "call":
                X, y = E[idx_c], yc[idx_c]
                s_cal, s_te = knn_frac(E[cal_c], X, y, k), knn_frac(E[te_c], X, y, k)
            else:
                ci = lines.ci.to_numpy(); yl = lines.pos.to_numpy()
                in_idx = np.isin(ci, idx_c)
                X, y = E[in_idx], yl[in_idx]

                def call_scores(cset):
                    m = np.isin(ci, cset)
                    ls = knn_frac(E[m], X, y, k)
                    s = pd.Series(ls).groupby(ci[m]).max()
                    return s.reindex(cset).to_numpy()
                s_cal, s_te = call_scores(cal_c), call_scores(te_c)
            t = best_thr(yc[cal_c], s_cal)
            p, r, f1 = metrics(yc[te_c], s_te, t)
            res.append(dict(split=sname, unit=u, auc=round(auc(yc[te_c], s_te), 4), f1=round(f1, 4),
                            precision=round(p, 4), recall=round(r, 4), thr=round(float(t), 3), n_test=len(te_c)))
            # per case type recall/accuracy on the test calls
            ct = calls.case_type.to_numpy()[te_c]
            pred = s_te >= t
            for c in sorted(set(ct)):
                m = ct == c
                res[-1][f"acc[{c}]"] = round(float((pred[m] == yc[te_c][m]).mean()), 3)
    df = pd.DataFrame(res)
    df.to_csv(OUT / "results.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.to_string(index=False))


if __name__ == "__main__":
    for st in sys.argv[1:] or ["subset", "units", "embed", "eval"]:
        globals()[f"stage_{st}"]()
