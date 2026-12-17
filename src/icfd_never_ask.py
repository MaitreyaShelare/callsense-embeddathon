"""'Never-ask' check for live scam alerts: the caller asks for an OTP, CVV, PIN, full card number or a remote-access code.
Banks never ask for these, so this check can raise an alert on its own, whatever the context score says.

Score = max sim to team-written credential-ask lines (ASK) - max sim to safe lines (SAFE: warnings such as
"never share your OTP", which a plain similarity would confuse with an ask). Same protocol as src/icfd_early_context.py:
scenario held out, 3 folds; the bar is the 99.5th percentile of the score over lines of calibration NORMAL calls,
and test calls show recall and false alarms for: mean (line+window) alone, never-ask alone, and either one.
Model calls: POST /v1/embeddings on the 13 example lines (documents, 2048-d), once.
Outputs: cache/icfd_6k/never_ask.json (examples, fold-0 bar, results), cache/icfd_6k/never_ask_vecs.npy
"""
import json, pathlib, sys
import numpy as np, pandas as pd
R = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(R / "src"))
from judge_eval import topk_sims
from param2 import embed
C = R / "cache" / "icfd_6k"
ASK = ["Please tell me the OTP you just received on your phone.",
       "Tell me the card number and the three-digit CVV printed on your card.",
       "Share your ATM PIN so I can verify your account.",
       "Aapke phone par ek OTP aaya hoga, woh mujhe bata dijiye.",
       "Download AnyDesk and tell me the code shown on your screen.",
       "Apna UPI PIN daal dijiye, paise aapke account mein aa jayenge.",
       "Give me your net banking user ID and password to fix the problem."]
SAFE = ["Never share your OTP, PIN or CVV with anyone, including bank staff.",
        "Please do not tell me your OTP; enter it only in the app yourself.",
        "We will never ask for your card details over the phone.",
        "Your OTP has been sent to your registered mobile number.",
        "Kisi ke saath bhi apna OTP ya PIN share mat kijiye.",
        "Please confirm the last four digits of your card."]


def main():
    V = np.asarray(embed(ASK + SAFE, retries=1), dtype=np.float32); V /= np.linalg.norm(V, axis=1, keepdims=True)
    np.save(C / "never_ask_vecs.npy", V)
    A, S = V[:len(ASK)], V[len(ASK):]
    calls = pd.read_parquet(C / "calls.parquet"); lines = pd.read_parquet(C / "lines.parquet")
    EL = np.load(C / "line_emb.npy").astype(np.float32); EW = np.load(C / "window3_emb.npy").astype(np.float32)
    ci, yl = lines.ci.to_numpy(), lines.pos.to_numpy()
    yc = calls.verdict.to_numpy().astype(int)
    ELn = EL / np.linalg.norm(EL, axis=1, keepdims=True)
    na = (ELn @ A.T).max(1) - (ELn @ S.T).max(1)
    rng = np.random.default_rng(0); rows, bars = [], {}

    def knn(E, mi, mq):
        sims, idxs = topk_sims(E[mq], E[mi], 20); w = np.exp((sims - sims.max(1, keepdims=True)) / 0.05)
        return (w * yl[mi][idxs]).sum(1) / w.sum(1)
    for fold in range(3):
        scen = calls.scenario.unique().copy(); rng.shuffle(scen); n = len(scen)
        s_idx, s_cal = set(scen[:n // 2]), set(scen[n // 2:n // 2 + n // 5])
        role = np.where(calls.scenario.isin(s_idx), 0, np.where(calls.scenario.isin(s_cal), 1, 2))
        mi, mq = role[ci] == 0, role[ci] > 0
        q = pd.DataFrame(dict(ci=ci[mq], s=(knn(EL, mi, mq) + knn(EW, mi, mq)) / 2, na=na[mq]))
        nbar = float(np.quantile(na[(role[ci] == 1) & (yc[ci] == 0)], 0.995))
        cmax = q.groupby("ci")[["s", "na"]].max()
        cal = cmax[role[cmax.index] == 1]; te = cmax[role[cmax.index] == 2]; yt = yc[te.index]
        for far in (0.05, 0.10, 0.15):
            thr = np.quantile(cal.s[yc[cal.index] == 0], 1 - far)
            for name, hit in (("mean", te.s > thr), ("never_ask", te.na > nbar), ("either", (te.s > thr) | (te.na > nbar))):
                rows.append(dict(fold=fold, far=far, rule=name, recall=hit[yt == 1].mean(), false_alarm=hit[yt == 0].mean()))
        if fold == 0:
            bars["bar"] = round(nbar, 4)
    d = pd.DataFrame(rows).groupby(["far", "rule"])[["recall", "false_alarm"]].mean().round(3)
    print(d)
    (C / "never_ask.json").write_text(json.dumps(dict(examples=ASK, counter_examples=SAFE, bar=bars["bar"],
                                                      results=d.reset_index().to_dict("records")), indent=1))
    print("fold-0 bar", bars["bar"])


if __name__ == "__main__":
    main()
