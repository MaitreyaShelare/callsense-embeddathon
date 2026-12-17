"""Live detection: which line label should the kNN read? (variant of src/icfd_early.py; no model calls)

pos   = ICFD's own line label (1 from the moment the chunk verdict turns to fraud)
call  = the line's call verdict (1 for every line of a fraud call)
max   = max of the two scores, mix = their mean
Same 3 scenario-held-out folds, causal scoring, threshold from calibration calls at a 10% / 5% false-alarm target.
Output: cache/icfd_6k/early_label.csv
"""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from judge_eval import topk_sims  # noqa: E402

C = pathlib.Path(__file__).resolve().parent.parent / "cache" / "icfd_6k"
K = 20


def main():
    calls = pd.read_parquet(C / "calls.parquet")
    lines = pd.read_parquet(C / "lines.parquet")
    E = np.load(C / "line_emb.npy").astype(np.float32)
    ci, ts = lines.ci.to_numpy(), lines.ts.to_numpy().astype(float)
    yc = calls.verdict.to_numpy().astype(int)
    labels = dict(pos=lines.pos.to_numpy().astype(float), call=yc[ci].astype(float))
    onset = pd.to_numeric(calls.onset, errors="coerce").to_numpy()
    rows, rng = [], np.random.default_rng(0)
    for fold in range(3):
        scen = calls.scenario.unique().copy()
        rng.shuffle(scen)
        n = len(scen)
        s_idx, s_cal = set(scen[:n // 2]), set(scen[n // 2:n // 2 + n // 5])
        role = np.where(calls.scenario.isin(s_idx), 0, np.where(calls.scenario.isin(s_cal), 1, 2))
        mi, mq = role[ci] == 0, role[ci] > 0
        sims, idxs = topk_sims(E[mq], E[mi], K)
        w = np.exp((sims - sims.max(1, keepdims=True)) / 0.05)
        sc = {k: (w * y[mi][idxs]).sum(1) / w.sum(1) for k, y in labels.items()}
        sc["max"] = np.maximum(sc["pos"], sc["call"])
        sc["mix"] = (sc["pos"] + sc["call"]) / 2
        for name, s in sc.items():
            q = pd.DataFrame(dict(ci=ci[mq], ts=ts[mq], s=s))
            cmax = q.groupby("ci").s.max()
            for far in (0.05, 0.10):
                cal = cmax[role[cmax.index] == 1]
                thr = float(np.quantile(cal[yc[cal.index] == 0], 1 - far))
                hit = q[q.s > thr].groupby("ci").ts.min()
                te = cmax.index[role[cmax.index] == 2]
                fr, nm = te[yc[te] == 1], te[yc[te] == 0]
                det = hit.reindex(fr)
                ok = det.notna()
                d = det[ok].to_numpy() - onset[fr[ok]]
                rows.append(dict(label=name, fold=fold, target=far, thr=thr, recall=float(ok.mean()),
                                 false_alarm=float(hit.reindex(nm).notna().mean()),
                                 median_delay_s=float(np.nanmedian(d)), before_onset=float(np.nanmean(d < 0))))
    df = pd.DataFrame(rows)
    df.to_csv(C / "early_label.csv", index=False)
    print(df.groupby(["target", "label"]).mean(numeric_only=True).drop(columns="fold").round(3).to_string())


if __name__ == "__main__":
    main()
