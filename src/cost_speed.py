"""Cost, speed and efficiency: CallSense against an LLM judge and a fine-tuned classifier. Writes evaluation/cost/.

1. Speed, measured now on the running local server (src/app/server.py) and the event API:
   - live scoring of new, never-cached lines (scam alert: line + 3-line window in one request; Voice AI compliance:
     one line), split into the embedding round trip and our scoring;
   - a new-rule audit over every stored line (the preset audits, embeddings cached, so this is pure scoring time).
   Model calls: one embedding request per new line measured (20 lines).
2. Cost model, the same as the dashboard's Cost page: tokens per call measured on our data, compute about
   2 x parameters x tokens (this understates an LLM, which also writes). No prices: they vary by provider and are
   left to the reader (the dashboard takes them as optional inputs).
"""
import json
import pathlib
import time
import urllib.request

import pandas as pd

R = pathlib.Path(__file__).resolve().parent.parent
OUT = R / "evaluation" / "cost"
B = "http://localhost:8765"


def post(p, d):
    r = urllib.request.Request(B + p, data=json.dumps(d).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    j = json.load(urllib.request.urlopen(r, timeout=120))
    return j, (time.time() - t) * 1000


def speed():
    stamp = time.strftime("%H%M%S")
    rows = []
    for i in range(10):   # new lines, never seen before, so the API is really called
        j, wall = post("/api/live", {"mode": "scam", "text": f"Sir, this is call {stamp}-{i}: please confirm your details to continue.", "who": "Agent", "prev": []})
        rows.append(dict(product="Scam call alert", step="one new line (line + window, 1 request)", cached=j["cached"], embed_ms=j["embed_ms"], score_ms=j["score_ms"], total_ms=round(wall, 1)))
        j, wall = post("/api/live", {"mode": "judge", "text": f"Thank you, your request {stamp}-{i} has been noted.", "role": "bot", "state": {}})
        rows.append(dict(product="Voice AI compliance", step="one new bot line", cached=j["cached"], embed_ms=j["embed_ms"], score_ms=j["score_ms"], total_ms=round(wall, 1)))
    html = (R / "src/app/static/index.html").read_text()
    import re
    blk = html[html.index("const PRESETS = ["):]
    blk = blk[:blk.index("];") + 1]
    for t, ex, role in re.findall(r'\{title: "(.*?)", examples: (\[.*?\]), role: "(\w*)"\}', blk):
        j, wall = post("/api/audit", {"title": t, "examples": json.loads(ex), "role": role or None, "k": 40})
        rows.append(dict(product="Voice AI compliance", step=f"new rule audit over {j['lines_scanned']:,} lines in {j['calls_scanned']:,} calls",
                         cached=j["cached"], embed_ms=j["embed_ms"], score_ms=j["score_ms"], total_ms=round(wall, 1)))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "speed_measured.csv", index=False)
    return d


def cost():
    ov = json.load(urllib.request.urlopen(B + "/api/overview"))
    tok = ov["tokens_per_call"]                  # measured: about 525 embedding tokens per call
    calls_m, rule_changes, back_months = 1_000_000, 6, 12
    prompt, verdict, llm_b, enc_b = 900, 250, 27, 1.4   # LLM prompt with the rules, written verdict, model sizes
    year = calls_m * 12
    backlog = rule_changes * back_months * calls_m        # past calls an LLM must re-read when rules change
    rows = []
    llm_in, llm_out = (year + backlog) * (tok + prompt), (year + backlog) * verdict
    llm_flop = 2 * llm_b * 1e9 * (llm_in + llm_out)
    rows.append(dict(setup="LLM judge on every call (27B)", llm_tokens_read=llm_in, llm_tokens_written=llm_out, embedding_tokens=0,
                     past_calls_reread=backlog, compute_flop=llm_flop))
    emb = year * tok + rule_changes * 4 * 55
    for share, name in ((0.0, "CallSense alone (full replacement)"), (0.2, "CallSense + LLM on 20% (decides 80% at ~91% accuracy)"),
                        (0.5, "CallSense + LLM on 50% (decides 50% at ~95% accuracy)")):
        hi, ho = share * year * (tok + prompt), share * year * verdict
        f = 2 * enc_b * 1e9 * emb + 2 * llm_b * 1e9 * (hi + ho)
        rows.append(dict(setup=name, llm_tokens_read=hi, llm_tokens_written=ho, embedding_tokens=emb, past_calls_reread=0, compute_flop=f))
    d = pd.DataFrame(rows)
    d["compute_vs_llm_judge"] = (llm_flop / d.compute_flop).round(1)
    d.attrs = {}
    d.to_csv(OUT / "cost_model.csv", index=False)
    json.dump(dict(calls_per_month=calls_m, rule_changes_per_year=rule_changes, months_reaudited_per_change=back_months,
                   tokens_per_call=tok, llm_prompt_tokens=prompt, llm_verdict_tokens=verdict, llm_params_b=llm_b, encoder_params_b=enc_b,
                   compute="2 x parameters x tokens"), open(OUT / "cost_assumptions.json", "w"), indent=1)
    return d


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    s = speed()
    print(s.groupby(["product", "step"])[["embed_ms", "score_ms", "total_ms"]].median().round(1).to_string())
    c = cost()
    pd.set_option("display.float_format", "{:.3g}".format)
    print(c.to_string(index=False))
