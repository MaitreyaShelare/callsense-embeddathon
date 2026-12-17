"""Live (mid-call) detection on ICFD: how early can the embedding judge raise an alert?

No model calls: reuses cache/icfd_6k line embeddings. Scenario held out (50% index / 20% calibration / 30% test),
3 folds. Each line is scored on arrival from its own vector only (kNN over labelled index lines), so the score
at time t uses nothing said after t. A call alerts at the first line whose score passes the threshold.
Threshold chosen on calibration calls for a target false-alarm rate on normal calls (5%, 10%).
Reports: recall, false-alarm rate on test, median alert time (seconds from call start), median delay after the
labelled fraud onset, share of frauds alerted before the call's midpoint.
Published comparison: RoBERTa fine-tuned in streaming mode, median detection about 30 s (ICFD paper).
Output: cache/icfd_6k/early.csv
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
    ci, yl, ts = lines.ci.to_numpy(), lines.pos.to_numpy(), lines.ts.to_numpy().astype(float)
    yc = calls.verdict.to_numpy().astype(int)
    onset = pd.to_numeric(calls.onset, errors="coerce").to_numpy()
    end = pd.Series(ts).groupby(ci).max().reindex(range(len(calls))).to_numpy()
    rows = []
    rng = np.random.default_rng(0)
    for fold in range(3):
        scen = calls.scenario.unique().copy()
        rng.shuffle(scen)
        n = len(scen)
        s_idx, s_cal = set(scen[:n // 2]), set(scen[n // 2:n // 2 + n // 5])
        role = np.where(calls.scenario.isin(s_idx), 0, np.where(calls.scenario.isin(s_cal), 1, 2))
        mi = role[ci] == 0
        X, y = E[mi], yl[mi]
        mq = role[ci] > 0
        sims, idxs = topk_sims(E[mq], X, K)
        w = np.exp((sims - sims.max(1, keepdims=True)) / 0.05)
        s = (w * y[idxs]).sum(1) / w.sum(1)
        q = pd.DataFrame(dict(ci=ci[mq], ts=ts[mq], s=s))
        cmax = q.groupby("ci").s.max()
        for far in (0.05, 0.10):
            cal = cmax[role[cmax.index] == 1]
            thr = np.quantile(cal[yc[cal.index] == 0], 1 - far)
            hit = q[q.s > thr].groupby("ci").ts.min()
            te = cmax.index[role[cmax.index] == 2]
            fr = te[yc[te] == 1]
            nm = te[yc[te] == 0]
            det = hit.reindex(fr)
            caught = det.notna()
            t_alert = det[caught].to_numpy()
            delay = t_alert - onset[fr[caught]]
            rows.append(dict(fold=fold, target_false_alarm=far, n_fraud=len(fr), n_normal=len(nm),
                             recall=float(caught.mean()), false_alarm=float(hit.reindex(nm).notna().mean()),
                             median_alert_s=float(np.median(t_alert)),
                             median_call_len_s=float(np.median(end[fr])),
                             median_delay_after_onset_s=float(np.nanmedian(delay)),
                             alert_before_midpoint=float((t_alert <= end[fr[caught]] / 2).mean())))
    df = pd.DataFrame(rows)
    df.to_csv(C / "early.csv", index=False)
    print(df.round(3).to_string(index=False))
    print(df.groupby("target_false_alarm").mean(numeric_only=True).round(3).to_string())


if __name__ == "__main__":
    main()
