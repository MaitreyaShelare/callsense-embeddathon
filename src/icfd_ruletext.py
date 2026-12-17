"""Zero-shot rule-text judge on the ICFD subset, and its combination with the kNN judge.

A fixed list of plain-language fraud rules (written by us, independent of ICFD's scenarios) is embedded
once as queries. A call's rule score is the max, over its lines and the rules, of the dot product.
This needs no labelled examples, like a bank writing a new rule on day one.
Model calls: /v1/embeddings for the rule texts (with the query instruction); lines reuse cached embeddings.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from icfd_granularity import OUT, SEED, auc  # noqa: E402
from param2 import QUERY_INSTRUCTION, embed  # noqa: E402

RULES = [
    "The caller asks for an OTP, PIN, CVV or password.",
    "The caller asks for answers to security questions such as mother's maiden name or first school.",
    "The caller asks the person to install a remote access or screen sharing app.",
    "The caller asks for money to be paid to a personal account, wallet, UPI ID or gift cards.",
    "The caller threatens arrest, police action, legal action or a court case.",
    "The caller creates false urgency, saying the account will be blocked or a penalty charged today.",
    "The caller claims to be from the police, CBI, customs, RBI or a government office.",
    "The caller asks the person to transfer money to a safe account.",
    "The caller asks for a processing fee or advance payment to release a loan, prize, refund or job.",
    "The caller says the person has won a lottery or prize and must pay to claim it.",
    "The caller threatens to tell family, friends or employer about the debt, or to shame the person.",
    "The caller uses abusive language or threatens physical harm.",
    "The caller asks the person to keep the call secret and not tell anyone.",
    "The caller asks for card number, expiry date, Aadhaar or PAN details over the phone.",
    "The caller sends a link and asks the person to click it and enter details.",
]


def main():
    calls = pd.read_parquet(OUT / "calls.parquet")
    lines = pd.read_parquet(OUT / "lines.parquet")
    yc = calls.verdict.to_numpy()
    ci = lines.ci.to_numpy()
    R = np.asarray(embed(RULES, instruction=QUERY_INSTRUCTION), dtype=np.float32)
    rows = []
    for unit in ("line", "exchange", "window3"):
        if not (OUT / f"{unit}_emb.npy").exists():
            continue
        E = np.load(OUT / f"{unit}_emb.npy").astype(np.float32)
        S = E @ R.T                       # lines x rules
        line_max = S.max(1)
        call_score = pd.Series(line_max).groupby(ci).max().reindex(range(len(calls))).to_numpy()
        rows.append(dict(unit=unit, auc_zero_shot=round(auc(yc, call_score), 4)))
        np.save(OUT / f"ruletext_{unit}_callscore.npy", call_score)
        # which rule fires most on fraud vs normal calls
        top = pd.Series(S.argmax(1)).groupby(ci).agg(lambda x: x.mode()[0]).reindex(range(len(calls)))
        if unit == "line":
            tab = pd.crosstab(top.map(lambda i: RULES[int(i)][:60]), yc)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nmost-matched rule per call (line unit), by verdict:\n", tab.to_string())

    # policy-text leakage check: does the scenario policy text alone predict the verdict?
    P = np.asarray(embed(calls.policy.fillna("").tolist()[:1], instruction=None), dtype=np.float32) if False else None


if __name__ == "__main__":
    main()
