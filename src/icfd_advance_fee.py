"""Advance-fee check for live scam alerts: 'pay a small fee first to get the job / prize / loan / parcel'.

Team-written example lines (ADV) and ordinary-payment counter-examples (OK). Score = max sim to ADV - max sim to OK.
Bar = 99.5th percentile of the score over lines of ICFD normal calls (verdict NO), so about 1 in 200 normal lines passes.
Reports how many ICFD fraud and normal calls have any line above the bar, overall and by fraud type.
Model calls: POST /v1/embeddings on the 13 example lines (documents, 2048-d), once.
Output: cache/icfd_6k/advance_fee.json (examples, bar, rates).
"""
import json, pathlib, sys
import numpy as np, pandas as pd
R = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(R / "src"))
from param2 import embed
C = R / "cache" / "icfd_6k"
ADV = ["You need to pay a small registration fee to book your interview slot.",
       "Pay 2,000 rupees processing fee and the job offer letter will be sent to you.",
       "Your gift parcel is stuck at customs, pay the clearance charge to release it.",
       "You have won a prize, just pay the delivery charges to claim it.",
       "Aapka loan approve ho gaya hai, bas processing fee 5,000 rupaye pehle bhejiye.",
       "Interview ke liye registration charge 1,500 rupaye online bhejna hoga.",
       "To receive your refund you first have to pay a small verification amount."]
OK = ["Your EMI of 5,000 rupees is due on the 5th.",
      "The consultation fee is 500 rupees, you can pay at the clinic.",
      "Your electricity bill of 1,200 rupees is due next week.",
      "Your order total is 850 rupees, cash on delivery.",
      "There is no fee for the interview, please bring your documents.",
      "Your premium of 12,000 rupees will be auto-debited on the 10th."]


def main():
    V = np.asarray(embed(ADV + OK, retries=1), dtype=np.float32); V /= np.linalg.norm(V, axis=1, keepdims=True)
    A, O = V[:len(ADV)], V[len(ADV):]
    calls = pd.read_parquet(C / "calls.parquet"); lines = pd.read_parquet(C / "lines.parquet")
    E = np.load(C / "line_emb.npy").astype(np.float32); E /= np.linalg.norm(E, axis=1, keepdims=True)
    s = (E @ A.T).max(1) - (E @ O.T).max(1)
    ci = lines.ci.to_numpy(); yc = calls.verdict.to_numpy().astype(int)
    bar = float(np.quantile(s[yc[ci] == 0], 0.995))
    hit = pd.Series(s > bar).groupby(ci).any()
    by = pd.DataFrame(dict(dom=calls.domain, fraud=yc, hit=hit.reindex(range(len(calls))).fillna(False).to_numpy()))
    out = dict(examples=ADV, counter_examples=OK, bar=round(bar, 4),
               fraud_calls_hit=round(float(by[by.fraud == 1].hit.mean()), 3), normal_calls_hit=round(float(by[by.fraud == 0].hit.mean()), 3),
               by_type=by.groupby(["dom", "fraud"]).hit.mean().round(3).unstack().rename(columns={0: "normal", 1: "fraud"}).reset_index().to_dict("records"))
    (C / "advance_fee.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("examples", "counter_examples")}, indent=1))
    np.save(C / "advance_fee_vecs.npy", V)


if __name__ == "__main__":
    main()
