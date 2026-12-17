"""Scam-alert timelines for the dashboard: per-line live scores on ICFD calls the judge never saw.

No model calls: reuses cache/icfd_6k line embeddings and the exact setup of src/icfd_early.py (scenario held out,
50% index / 20% calibration / 30% test, causal per-line kNN score, threshold for a 10% false-alarm target).
Writes text-free data only (ICFD licence: the public site shows no transcript text and no company names):
  - a few test calls: fraud type, case type, call length, labelled fraud onset, alert time, and per line
    (time, speaker, score); chosen to include caught frauds, a miss and a false alarm, so the demo is honest;
  - recall by fraud type at the 10% target, pooled over 3 folds.
Output: cache/icfd_6k/timelines.json
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from judge_eval import topk_sims  # noqa: E402

C = pathlib.Path(__file__).resolve().parent.parent / "cache" / "icfd_6k"
K, FAR = 20, 0.10


def main():
    calls = pd.read_parquet(C / "calls.parquet")
    lines = pd.read_parquet(C / "lines.parquet")
    E = np.load(C / "line_emb.npy").astype(np.float32)
    ci, yl, ts = lines.ci.to_numpy(), lines.pos.to_numpy(), lines.ts.to_numpy().astype(float)
    spk = lines.speaker.to_numpy()
    yc = calls.verdict.to_numpy().astype(int)
    onset = pd.to_numeric(calls.onset, errors="coerce").to_numpy()
    rng = np.random.default_rng(0)
    by_domain, examples = [], []
    for fold in range(3):
        scen = calls.scenario.unique().copy()
        rng.shuffle(scen)
        n = len(scen)
        s_idx, s_cal = set(scen[:n // 2]), set(scen[n // 2:n // 2 + n // 5])
        role = np.where(calls.scenario.isin(s_idx), 0, np.where(calls.scenario.isin(s_cal), 1, 2))
        mi, mq = role[ci] == 0, role[ci] > 0
        sims, idxs = topk_sims(E[mq], E[mi], K)
        w = np.exp((sims - sims.max(1, keepdims=True)) / 0.05)
        s = (w * yl[mi][idxs]).sum(1) / w.sum(1)
        q = pd.DataFrame(dict(ci=ci[mq], ts=ts[mq], s=s, spk=spk[mq]))
        cmax = q.groupby("ci").s.max()
        cal = cmax[role[cmax.index] == 1]
        thr = float(np.quantile(cal[yc[cal.index] == 0], 1 - FAR))
        alert = q[q.s > thr].groupby("ci").ts.min()
        te = cmax.index[role[cmax.index] == 2]
        fr = te[yc[te] == 1]
        by_domain.append(pd.DataFrame(dict(domain=calls.domain.to_numpy()[fr], caught=alert.reindex(fr).notna().to_numpy())))
        if fold:
            continue
        # pick examples from fold 0: 3 caught frauds (different types, typical delay), 1 missed fraud,
        # 1 normal call that stays quiet, 1 normal call that raises a false alarm
        dom = calls.domain.to_numpy()
        caught = [c for c in fr if c in alert.index and np.isfinite(onset[c]) and 0 <= alert[c] - onset[c] <= 25]
        pick, seen = [], set()
        for c in rng.permutation(caught):
            if dom[c] not in seen:
                pick.append(("caught", c))
                seen.add(dom[c])
            if len(pick) == 3:
                break
        missed = [c for c in fr if c not in alert.index]
        nm = te[yc[te] == 0]
        quiet = [c for c in nm if c not in alert.index]
        false = [c for c in nm if c in alert.index]
        pick += [("missed", rng.choice(missed)), ("quiet", rng.choice(quiet)), ("false_alarm", rng.choice(false))]
        for kind, c in pick:
            g = q[q.ci == c].sort_values("ts")
            examples.append(dict(id=f"call-{len(examples) + 1}", kind=kind, fraud_type=dom[c].replace("_", " "),
                                 case_type=calls.case_type.iloc[c], fraud=bool(yc[c]),
                                 onset=None if not np.isfinite(onset[c]) else float(onset[c]),
                                 alert=None if c not in alert.index else float(alert[c]),
                                 length=float(g.ts.max()), threshold=round(thr, 3),
                                 lines=[dict(t=float(t), who=w_, s=round(float(v), 3)) for t, w_, v in zip(g.ts, g.spk, g.s)]))
    d = pd.concat(by_domain).groupby("domain").caught.agg(["mean", "size"]).reset_index()
    out = dict(target_false_alarm=FAR, examples=examples,
               recall_by_type=[dict(fraud_type=r.domain.replace("_", " "), recall=round(float(r["mean"]), 3), n=int(r["size"]))
                               for _, r in d.sort_values("mean").iterrows()])
    (C / "timelines.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["recall_by_type"], indent=1))
    for e in examples:
        print(e["id"], e["kind"], e["fraud_type"], e["case_type"], e["onset"], e["alert"], e["length"], len(e["lines"]))


if __name__ == "__main__":
    main()
