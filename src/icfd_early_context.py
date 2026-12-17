"""Live scam alerts with context: score each line alone, as a 3-line window (the line plus the two before it), or both.

No model calls: reuses cache/icfd_6k line and window3 embeddings. Same protocol as src/icfd_early.py: scenario held out
(50% index / 20% calibration / 30% test), 3 folds, causal (a window holds only lines already spoken), threshold set on
calibration normal calls for a target false-alarm rate.
Outputs: cache/icfd_6k/early_context.csv (all units), cache/icfd_6k/live_bars.json (the mean of line and window score,
used by /api/live: fold-0 bars for 5/10/15% false alarms plus a 25% review bar for the UNSURE band, with 3-fold recall, false alarms and delay).
"""
import json, sys, pathlib, numpy as np, pandas as pd
R = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(R / "src"))
from judge_eval import topk_sims
C = R / "cache" / "icfd_6k"
calls = pd.read_parquet(C / "calls.parquet"); lines = pd.read_parquet(C / "lines.parquet")
u = pd.read_parquet(C / "units_window3.parquet"); assert (u.lid.to_numpy() == lines.lid.to_numpy()).all()
EL = np.load(C / "line_emb.npy").astype(np.float32); EW = np.load(C / "window3_emb.npy").astype(np.float32)
ci, yl, ts = lines.ci.to_numpy(), lines.pos.to_numpy(), lines.ts.to_numpy().astype(float)
yc = calls.verdict.to_numpy().astype(int); onset = pd.to_numeric(calls.onset, errors="coerce").to_numpy()
rng = np.random.default_rng(0); rows = []
def knn(E, mi, mq):
    sims, idxs = topk_sims(E[mq], E[mi], 20); w = np.exp((sims - sims.max(1, keepdims=True)) / 0.05)
    return (w * yl[mi][idxs]).sum(1) / w.sum(1)
for fold in range(3):
    scen = calls.scenario.unique().copy(); rng.shuffle(scen); n = len(scen)
    s_idx, s_cal = set(scen[:n // 2]), set(scen[n // 2:n // 2 + n // 5])
    role = np.where(calls.scenario.isin(s_idx), 0, np.where(calls.scenario.isin(s_cal), 1, 2))
    mi, mq = role[ci] == 0, role[ci] > 0
    sl, sw = knn(EL, mi, mq), knn(EW, mi, mq)
    for name, s in dict(line=sl, window3=sw, max_both=np.maximum(sl, sw), mean_both=(sl + sw) / 2).items():
        q = pd.DataFrame(dict(ci=ci[mq], ts=ts[mq], s=s)); cmax = q.groupby("ci").s.max()
        for far in (0.05, 0.10, 0.15, 0.25):
            cal = cmax[role[cmax.index] == 1]; thr = np.quantile(cal[yc[cal.index] == 0], 1 - far)
            hit = q[q.s > thr].groupby("ci").ts.min(); te = cmax.index[role[cmax.index] == 2]
            fr, nm = te[yc[te] == 1], te[yc[te] == 0]; det = hit.reindex(fr); c = det.notna()
            rows.append(dict(fold=fold, unit=name, far=far, thr=thr, recall=c.mean(), false_alarm=hit.reindex(nm).notna().mean(),
                             delay=np.median(det[c].to_numpy() - onset[fr[c]]) if c.any() else np.nan))
d = pd.DataFrame(rows); print(d.groupby(["far", "unit"])[["recall", "false_alarm", "delay", "thr"]].mean().round(3))
d.to_csv(C / "early_context.csv", index=False)
m = d[d.unit == "mean_both"]
out = {name: dict(target_false_alarm=far, bar=round(float(m[(m.fold == 0) & (m.far == far)].thr.iloc[0]), 3),
                  recall=round(float(m[m.far == far].recall.mean()), 3), false_alarm=round(float(m[m.far == far].false_alarm.mean()), 3),
                  delay_s=round(float(m[m.far == far].delay.mean()), 1))
       for name, far in (("careful", 0.05), ("balanced", 0.10), ("sensitive", 0.15), ("review", 0.25))}
# "review" is not an alert: between it and the chosen alert bar a line is UNSURE (a person or an LLM takes a closer look)
(C / "live_bars.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
