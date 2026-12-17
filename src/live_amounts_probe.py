"""Probe: does the single-line scam score grow with the amount asked? 6 team-written fee-ask sentences x 9 amounts
(500 to 2 lakh), digits and words, scored by the running local server (POST /api/live, single-line score).
Model calls: one embedding per sentence variant (108), cached."""
import json, urllib.request, itertools
import numpy as np
from scipy.stats import spearmanr
T = ["For booking the slot, you need to pay {a}.",
     "To release your parcel from customs, please pay {a}.",
     "Sir, to unblock your account you must transfer {a} right now.",
     "Your loan is approved, just send a processing fee of {a} first.",
     "Slot book karne ke liye aapko {a} bhejne honge.",
     "Please send {a} to this UPI ID to confirm your registration."]
A = [(500, "500 rupees", "five hundred rupees"), (1000, "1,000 rupees", "one thousand rupees"), (2000, "2,000 rupees", "two thousand rupees"),
     (5000, "5,000 rupees", "five thousand rupees"), (10000, "10,000 rupees", "ten thousand rupees"), (25000, "25,000 rupees", "twenty-five thousand rupees"),
     (50000, "50,000 rupees", "fifty thousand rupees"), (100000, "1 lakh rupees", "one lakh rupees"), (200000, "2 lakh rupees", "two lakh rupees")]
def score(t):
    r = urllib.request.Request("http://localhost:8765/api/live", data=json.dumps({"mode": "scam", "text": t, "who": "Agent", "prev": []}).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=120))["line"]
rows = []
for ti, t in enumerate(T):
    for amt, dig, wrd in A:
        rows.append((ti, amt, "digits", score(t.format(a=dig)))); rows.append((ti, amt, "words", score(t.format(a=wrd))))
json.dump(rows, open("cache/live_amounts_probe.json", "w"))
import pandas as pd
d = pd.DataFrame(rows, columns=["t", "amt", "form", "s"])
print(d.pivot_table(index=["t", "form"], columns="amt", values="s").round(2).to_string())
for f in ("digits", "words"):
    x = d[d.form == f]; print(f, "Spearman amount vs score:", round(spearmanr(x.amt, x.s)[0], 3), "p=", round(spearmanr(x.amt, x.s)[1], 3))
    print("  per sentence:", [round(spearmanr(g.amt, g.s)[0], 2) for _, g in x.groupby("t")])
print("mean by amount:", d.groupby("amt").s.mean().round(3).to_dict())
