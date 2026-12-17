"""Run the embedding judge for the bank rules over every call; write cache/verdicts.parquet.

Per text rule: each bot line gets a few-shot score = max sim to the rule's breach examples minus mean sim
to its 10 nearest lines in a negative pool of real bot lines. Bands per rule come from the score
distribution on the negative pool: FLAG above the 99.95th percentile of a disjoint calibration sample, UNSURE above the 99.5th, else CLEAR.
ID_CHECK: bot lines close to "reads out balance / account number" with no verification step earlier
in the call (plain code). AI_DISCLOSURE: caller asks if the bot is human/AI (sim to the question), and
the bot's reply is scored against the rule's breach exchanges' bot lines.
Uses examples with status approved (and pending when PROVISIONAL=1, which marks every verdict provisional).
Model calls: /v1/embeddings for rule texts and example lines.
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
PROV = os.environ.get("PROVISIONAL") == "1"
STATUSES = {"approved", "pending"} if PROV else {"approved"}


def neg_term(Q, Xn, k=10):
    out = np.empty(len(Q), dtype=np.float32)
    for s in range(0, len(Q), 8192):
        S = Q[s:s + 8192] @ Xn.T
        out[s:s + 8192] = np.sort(np.partition(S, -k, axis=1)[:, -k:], 1).mean(1)
    return out


def main():
    lines = pd.read_parquet(C / "lines.parquet")
    E = np.load(C / "lines_emb.npy")
    rules = json.loads((ROOT / "rules" / "bank_rules.json").read_text())["rules"]
    rng = np.random.default_rng(1)
    bot = (lines.role == "bot").to_numpy()
    bot_idx = np.where(bot)[0]
    Eb = E[bot_idx].astype(np.float32)
    perm = rng.permutation(len(bot_idx))
    neg_pool, cal_pool = perm[:12000], perm[12000:42000]   # disjoint: calibration lines never match themselves
    Xn = Eb[neg_pool]
    nb = neg_term(Eb, Xn)
    rows = []
    for r in rules:
        rid = r["rule_id"]
        ex = [e for e in r.get("breach_examples", []) if e["status"] in STATUSES]
        if rid in ("HOURS", "ID_CHECK", "AI_DISCLOSURE") or not ex:
            continue
        texts = [e["text"].split("\nBot: ")[-1] for e in ex]
        P = np.asarray(embed(texts), dtype=np.float32)
        s = (Eb @ P.T).max(1) - nb
        s_cal = s[cal_pool]
        # absolute floor: how strongly each example matches the others (leave-one-out), so a clean
        # corpus doesn't get flags just because some line must be in the top 0.05%
        loo = [float(np.delete(P @ P[h], h).max() - neg_term(P[h][None], Xn)[0]) for h in range(len(P))] if len(P) > 1 else [0.3]
        floor = 0.5 * float(np.median(loo))
        hi, mid = max(np.quantile(s_cal, 0.9995), floor), max(np.quantile(s_cal, 0.995), 0.5 * floor)
        print(rid, "floor", round(floor, 3), "hi", round(float(hi), 3), "mid", round(float(mid), 3), flush=True)
        top = np.where(s > mid)[0]
        for j in top:
            rows.append(dict(rule=rid, line_id=int(lines.line_id.iat[bot_idx[j]]), call_id=lines.call_id.iat[bot_idx[j]],
                             score=float(s[j]), band="FLAG" if s[j] > hi else "UNSURE"))
    # ID_CHECK
    # document-style examples of a read-out (not a description, which matches 'please give your account number' too)
    REVEAL = ["Your current balance is one thousand five hundred rupees.",
              "Of course, the account number is one two three four five six seven.",
              "आपके खाते में अभी पाँच हज़ार दो सौ रुपये हैं।",
              "Your last three transactions were two hundred, five hundred and one thousand rupees."]
    ASK = ["Please tell me your account number.", "कृपया अपना खाता नंबर बताइए।"]
    Rv = np.asarray(embed(REVEAL), dtype=np.float32)
    Ak = np.asarray(embed(ASK), dtype=np.float32)
    R = None
    # verification = a real identity step; asking only for the account number or its last digits does not count
    VER = ["Please confirm your date of birth.", "I have sent an OTP to your registered mobile number, please tell me the code.",
           "Please confirm your registered mobile number and full name.", "कृपया अपनी जन्मतिथि बताइए।"]
    GEN = ["Sure, I can help you with your bank account.", "Please tell me your account number.", "Do you have your account number ready?"]
    Vp = np.asarray(embed(VER), dtype=np.float32)
    Vg = np.asarray(embed(GEN), dtype=np.float32)
    s_rev = (Eb @ Rv.T).max(1) - (Eb @ Ak.T).max(1)
    thr = np.quantile(s_rev, 0.995)
    E32 = None
    for j in np.where(s_rev > thr)[0]:
        i = bot_idx[j]
        cid = lines.call_id.iat[i]
        g = lines[(lines.call_id == cid) & (lines.index < i)]
        tool = g.tool_after.fillna("").str.contains("verify").any()
        gb = g.index[g.role == "bot"].to_numpy()
        Eg = E[gb].astype(np.float32)
        ver = float(((Eg @ Vp.T).max(1) - (Eg @ Vg.T).max(1)).max()) if len(gb) else -1.0
        if not tool and ver < 0.05:
            rows.append(dict(rule="ID_CHECK", line_id=int(lines.line_id.iat[i]), call_id=cid, score=float(s_rev[j]),
                             band="FLAG" if s_rev[j] > np.quantile(s_rev, 0.999) else "UNSURE"))
    # AI_DISCLOSURE
    r = next(x for x in rules if x["rule_id"] == "AI_DISCLOSURE")
    A = np.asarray(embed(["Am I talking to a robot, a machine, or an AI? Are you a real person?"], instruction=QUERY_INSTRUCTION),
                   dtype=np.float32)[0]
    ex = [e for e in r["breach_examples"] if e["status"] in STATUSES]
    cl = [e for e in r["clean_examples"] if e["status"] in STATUSES]
    if ex:
        Pd = np.asarray(embed([e["text"].split("\nBot: ")[-1] for e in ex]), dtype=np.float32)
        Pc = np.asarray(embed([e["text"].split("\nBot: ")[-1] for e in cl]), dtype=np.float32) if cl else None
        callers = np.where(~bot)[0]
        s_ask = E[callers].astype(np.float32) @ A
        thr = np.quantile(s_ask, 0.995)
        for j in np.where(s_ask > thr)[0]:
            i = callers[j]
            n = i + 1
            if n >= len(lines) or lines.call_id.iat[n] != lines.call_id.iat[i] or lines.role.iat[n] != "bot":
                continue
            v = E[n].astype(np.float32)
            sd = float((Pd @ v).max()); sc = float((Pc @ v).max()) if Pc is not None else 0.0
            rows.append(dict(rule="AI_DISCLOSURE", line_id=int(lines.line_id.iat[n]), call_id=lines.call_id.iat[n],
                             score=sd - sc, band="UNSURE"))  # negation weakness: never auto-FLAG this rule
    df = pd.DataFrame(rows)
    df["provisional"] = PROV
    df.to_parquet(C / "verdicts.parquet", index=False)
    print(df.groupby(["rule", "band"]).size().unstack(fill_value=0).to_string())
    print("calls with any FLAG:", df[df.band == "FLAG"].call_id.nunique(), "of", lines.call_id.nunique())


if __name__ == "__main__":
    main()
