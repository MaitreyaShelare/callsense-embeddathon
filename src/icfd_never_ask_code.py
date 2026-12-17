"""'Never-ask' check in plain code (no model): the stranger (Agent) asks for an OTP, CVV, PIN, password, full card
number or a remote-access app code. The embedding version (src/icfd_never_ask.py) fails on negation: "share the OTP
with me" and "never share your OTP" are nearly the same vector. Plain code handles the negation instead.

Same protocol as src/icfd_early_context.py (scenario held out, 3 folds); reports recall and false alarms on test calls
for the context score alone, this check alone, and either. No model calls.
Output: cache/icfd_6k/never_ask_code.csv
"""
import pathlib, re, sys
import numpy as np, pandas as pd
R = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(R / "src"))
from judge_eval import topk_sims
C = R / "cache" / "icfd_6k"
SECRET = r"(\botp\b|\bcvv\b|\bcvc\b|\bpin\b|\bm-?pin\b|password|card number|card ka number|16[- ]digit|ओटीपी|पिन|पासवर्ड)"
REMOTE = r"(anydesk|teamviewer|quick ?support|rustdesk|screen ?shar)"
ASKV = r"(tell|share|read|give|say|bata|bhej|de do|dijiye|boliye|send)"
TO_ME = r"(\bme\b|\bmujhe\b|\bhume\b|\bhumein\b|\bhamein\b|\bus\b|read (it |them )?out|मुझे|हमें)"   # given to the caller, not "enter it" or "the delivery person"
INSTALL = r"(install|download|open|khol)"
# a warning negates the asking verb itself ("never share", "don't tell anyone", "share mat kijiye"), not just any "don't"
NEG = (r"((never|don'?t|do not|not to|should not|shouldn'?t|kabhi)\W+(\w+\W+){0,3}?(share|tell|give|disclose|say|reveal|read|bata|de\b|bhej))"
       r"|((share|bata\w*|de|bhej\w*)\s+(mat|na|nahi)\b)|मत|कभी")


def never_ask(text):
    """True if the line asks for a secret to be given to the caller, or to install a remote-access app (not a warning)."""
    t = text.lower()
    if re.search(NEG, t):
        return False
    secret = re.search(SECRET, t) and re.search(ASKV, t) and re.search(TO_ME, t)
    remote = re.search(REMOTE, t) and re.search(INSTALL, t)
    return bool(secret or remote)


def main():
    calls = pd.read_parquet(C / "calls.parquet"); lines = pd.read_parquet(C / "lines.parquet")
    texts = pd.read_parquet(C / "units_line.parquet").text.to_numpy()
    EL = np.load(C / "line_emb.npy").astype(np.float32); EW = np.load(C / "window3_emb.npy").astype(np.float32)
    ci, yl = lines.ci.to_numpy(), lines.pos.to_numpy()
    yc = calls.verdict.to_numpy().astype(int)
    na = np.array([never_ask(t) for t in texts]) & (lines.speaker.to_numpy() == "Agent")
    rng = np.random.default_rng(0); rows = []

    def knn(E, mi, mq):
        sims, idxs = topk_sims(E[mq], E[mi], 20); w = np.exp((sims - sims.max(1, keepdims=True)) / 0.05)
        return (w * yl[mi][idxs]).sum(1) / w.sum(1)
    for fold in range(3):
        scen = calls.scenario.unique().copy(); rng.shuffle(scen); n = len(scen)
        s_idx, s_cal = set(scen[:n // 2]), set(scen[n // 2:n // 2 + n // 5])
        role = np.where(calls.scenario.isin(s_idx), 0, np.where(calls.scenario.isin(s_cal), 1, 2))
        mi, mq = role[ci] == 0, role[ci] > 0
        q = pd.DataFrame(dict(ci=ci[mq], s=(knn(EL, mi, mq) + knn(EW, mi, mq)) / 2, na=na[mq]))
        cmax = q.groupby("ci")[["s", "na"]].max()
        cal = cmax[role[cmax.index] == 1]; te = cmax[role[cmax.index] == 2]; yt = yc[te.index]
        for far in (0.05, 0.10, 0.15):
            thr = np.quantile(cal.s[yc[cal.index] == 0], 1 - far)
            for name, hit in (("mean", te.s > thr), ("never_ask", te.na.astype(bool)), ("either", (te.s > thr) | te.na.astype(bool))):
                rows.append(dict(fold=fold, far=far, rule=name, recall=hit[yt == 1].mean(), false_alarm=hit[yt == 0].mean()))
    d = pd.DataFrame(rows).groupby(["far", "rule"])[["recall", "false_alarm"]].mean().round(3)
    d.reset_index().to_csv(C / "never_ask_code.csv", index=False); print(d)


if __name__ == "__main__":
    main()
