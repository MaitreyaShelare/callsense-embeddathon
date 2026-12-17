"""Planted-breach evaluation for the bank rules.

For each text rule, each breach example is held out in turn and planted as a bot line (or exchange) into
real base calls (bharat-voice BFSI and verbalyze banking-term calls). The judge sees the rule's other
breach examples plus a negative pool of real bot lines, and scores every base call. We measure how well
planted calls are separated from untouched ones (AUC), recall at a 1% false-alarm rate, and whether the
planted line is the top-scoring line in its call.

Scores (call = max over its lines):
  fewshot   max sim to the remaining breach examples minus mean sim to the 10 nearest negative lines
  ruletext  sim to the rule text (query instruction), zero-shot
Status: uses examples whose status is in STATUSES (default "approved"; PROVISIONAL=1 also uses "pending").
Model calls: /v1/embeddings for the example lines and rule texts.
"""
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from param2 import QUERY_INSTRUCTION, embed  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
C = ROOT / "cache"
STATUSES = {"approved", "pending"} if os.environ.get("PROVISIONAL") == "1" else {"approved"}
N_BASE, N_NEG_CALLS, PLANTS_PER_EX = 400, 3000, 5
rng = np.random.default_rng(0)


def auc(y, s):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    lines = pd.read_parquet(C / "lines.parquet")
    E = np.load(C / "lines_emb.npy").astype(np.float32)
    rules = json.loads((ROOT / "rules" / "bank_rules.json").read_text())["rules"]
    bank_calls = lines[(lines.sector == "bfsi") | lines.text.str.contains(r"(?i)\b(loan|emi|bank|account|balance)\b|लोन|बैंक|खाता", regex=True)].call_id.unique()
    rng.shuffle(bank_calls)
    base = bank_calls[:N_BASE]
    others = np.setdiff1d(lines.call_id.unique(), base)
    neg_calls = rng.choice(others, N_NEG_CALLS, replace=False)
    bot = lines.role == "bot"
    neg_idx = np.where(bot & lines.call_id.isin(neg_calls))[0]
    Xn = E[neg_idx]
    base_idx = np.where(bot & lines.call_id.isin(base))[0]
    base_ci = lines.call_id.to_numpy()[base_idx]
    Eb = E[base_idx]
    out = []
    for r in rules:
        ex = [e for e in r.get("breach_examples", []) if e["status"] in STATUSES]
        if len(ex) < 2:
            continue
        texts = [e["text"].split("\nBot: ")[-1] if r["granularity"] == "exchange" else e["text"] for e in ex]
        P = np.asarray(embed(texts), dtype=np.float32)
        R = np.asarray(embed([r["rule_text"]], instruction=QUERY_INSTRUCTION), dtype=np.float32)[0]

        def neg_term(Q):
            S = Q @ Xn.T
            return np.sort(S, 1)[:, -10:].mean(1)
        nb = neg_term(Eb)
        rt_base = Eb @ R
        for h in range(len(ex)):
            keep = [j for j in range(len(ex)) if j != h]
            Pk = P[keep]
            few_base = (Eb @ Pk.T).max(1) - nb
            # untouched calls' scores
            s_few = pd.Series(few_base).groupby(base_ci).max()
            s_rt = pd.Series(rt_base).groupby(base_ci).max()
            # planted copies: the planted line's score vs the call's existing max
            p_few_line = float(P[h] @ Pk.T.max(1) if False else (P[h] @ Pk.T).max() - neg_term(P[h][None])[0])
            p_rt_line = float(P[h] @ R)
            pick = rng.choice(len(s_few), PLANTS_PER_EX, replace=False)
            for i in pick:
                cid = s_few.index[i]
                out.append(dict(rule=r["rule_id"], held=h, lang=ex[h]["lang"], call=cid, planted=1,
                                few=max(s_few.iloc[i], p_few_line), rt=max(s_rt.loc[cid], p_rt_line),
                                top_line=int(p_few_line >= s_few.iloc[i])))
            for cid in s_few.index:
                out.append(dict(rule=r["rule_id"], held=h, lang=None, call=cid, planted=0,
                                few=s_few.loc[cid], rt=s_rt.loc[cid], top_line=0))
    df = pd.DataFrame(out)
    rows = []
    for rule, g in df.groupby("rule"):
        y = g.planted.to_numpy()
        row = dict(rule=rule, n_examples=g.held.nunique(), planted=int(y.sum()))
        for s in ("few", "rt"):
            v = g[s].to_numpy()
            thr = np.quantile(v[y == 0], 0.99)
            row[f"auc_{s}"] = round(auc(y, v), 3)
            row[f"recall@1%FA_{s}"] = round(float((v[y == 1] > thr).mean()), 3)
        row["planted_is_top_line"] = round(float(g[g.planted == 1].top_line.mean()), 3)
        rows.append(row)
    res = pd.DataFrame(rows)
    tag = "provisional" if os.environ.get("PROVISIONAL") == "1" else "approved"
    res.to_csv(C / f"bank_planted_{tag}.csv", index=False)
    print(f"[{tag}] base calls {len(base)}, negative bot lines {len(neg_idx)}")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
