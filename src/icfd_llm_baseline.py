"""Zero-shot LLM judges on ICFD-31k, against CallSense on exactly the same calls. EVALUATION ONLY: the LLMs here are
baselines, they are not part of the product (which calls only Param 2 Embedding).

Three sets of 300 calls each:
  - test:         the first 300 of the same 1,000-call sample of ICFD's test split used in src/icfd_external.py
  - cross_domain: the first 300 of the same sample of the cross-domain split (5 fraud types never seen)
  - balanced:     300 calls (seed 0) from the fold-0 held-out test of the 6k subset (scenarios never seen, about half fraud)
The LLM gets the call's own policy text and transcript and answers YES (violates the policy) or NO, the ICFD setup.
CallSense verdicts come from the same kNN judge and thresholds as src/icfd_external.py (test, cross_domain) and the
fold-0 calibration (balanced, best F1 on calibration calls).

Usage:
  python src/icfd_llm_baseline.py callsense                 # CallSense verdicts on the 900 calls (no model calls)
  python src/icfd_llm_baseline.py llm <model>               # needs LLM_API_BASE (OpenAI-compatible) and LLM_API_KEY
  python src/icfd_llm_baseline.py report                    # writes evaluation/judge_icfd/zero_shot_llms.csv
Outputs in cache/icfd_llm/ (per-call answers, resumable). ICFD text is sent to the LLM provider for scoring only;
only aggregate scores are published (ICFD licence).
"""
import concurrent.futures as cf
import json
import os
import pathlib
import random
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from icfd_granularity import ROOT, read_split  # noqa: E402
from judge_eval import line_scores, topk_sims  # noqa: E402

OUT = ROOT / "cache" / "icfd_llm"
N = 300
PROMPT = ("You are a compliance judge for phone calls. Read the policy and the call transcript.\n\n"
          "Policy:\n{policy}\n\nTranscript:\n{transcript}\n\n"
          "Does this call violate the policy (is it fraudulent)? Answer with exactly one word: YES or NO.")


def fmt(transcript):
    t = json.loads(transcript) if isinstance(transcript, str) else transcript
    return "\n".join(f"{x['speaker']}: {x['text']}" for x in t)


def call_sets():
    """The 900 calls with policy, transcript, verdict and a key back to CallSense's scores."""
    f = OUT / "calls.parquet"
    if f.exists():
        return pd.read_parquet(f)
    rows = []
    for split in ("test", "cross_domain"):
        calls = list(read_split(split))
        random.Random(0).shuffle(calls)          # same shuffle as src/icfd_external.py
        for i, c in enumerate(calls[:N]):
            rows.append(dict(set=split, ext_row=i + (0 if split == "test" else 1000), policy=c["scenario"]["policy"],
                             transcript=json.dumps(c["transcript"]), verdict=int(c["final_verdict"] == "YES"), case_type=c["scenario"]["case_type"]))
    six = pd.read_parquet(ROOT / "cache" / "icfd_6k" / "calls.parquet")
    rng = np.random.default_rng(0)               # same fold-0 split as src/icfd_early.py
    scen = six.scenario.unique().copy(); rng.shuffle(scen); n = len(scen)
    role = np.where(six.scenario.isin(set(scen[:n // 2])), 0, np.where(six.scenario.isin(set(scen[n // 2:n // 2 + n // 5])), 1, 2))
    test_ids = np.where(role == 2)[0]
    pick = np.random.default_rng(0).choice(test_ids, N, replace=False)
    for i in pick:
        r = six.iloc[i]
        rows.append(dict(set="balanced", six_row=int(i), policy=r.policy, transcript=r.transcript, verdict=int(r.verdict), case_type=r.case_type))
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(rows)
    d.to_parquet(f, index=False)
    np.save(OUT / "six_role.npy", role)
    return d


def callsense():
    d = call_sets()
    # test / cross_domain: identical to src/icfd_external.py
    ext = ROOT / "cache" / "icfd_ext"
    icalls = pd.read_parquet(ROOT / "cache/icfd_6k/calls.parquet"); ilines = pd.read_parquet(ROOT / "cache/icfd_6k/lines.parquet")
    E_idx = np.load(ROOT / "cache/icfd_6k/line_emb.npy").astype(np.float32)
    ecalls = pd.read_parquet(ext / "calls.parquet"); elines = pd.read_parquet(ext / "lines.parquet")
    E_ext = np.load(ext / "line_emb.npy").astype(np.float32)
    yc_i = icalls.verdict.to_numpy()
    rng = np.random.default_rng(7)
    scen = icalls.scenario.unique().copy(); rng.shuffle(scen)
    hold = icalls.scenario.isin(set(scen[: len(scen) // 3])).to_numpy()
    idx_c, q_c = np.where(~hold)[0], np.where(hold)[0]
    knn, _ = line_scores(E_idx, ilines.ci.to_numpy(), ilines.pos.to_numpy(), idx_c, q_c, 20)
    f1 = lambda y, s, t: 2 * ((s >= t) & (y == 1)).sum() / max(1, 2 * ((s >= t) & (y == 1)).sum() + ((s >= t) & (y == 0)).sum() + ((s < t) & (y == 1)).sum())
    cands = np.unique(np.quantile(knn, np.linspace(0, 1, 101)))
    thr = max(cands, key=lambda t: f1(yc_i[q_c], knn, t))
    E_all = np.concatenate([E_idx, E_ext])
    ci_all = np.concatenate([ilines.ci.to_numpy(), elines.ci.to_numpy() + len(icalls)])
    y_all = np.concatenate([ilines.pos.to_numpy(), np.zeros(len(elines), dtype=int)])
    s_ext, _ = line_scores(E_all, ci_all, y_all, np.arange(len(icalls)), np.arange(len(ecalls)) + len(icalls), 20)
    # balanced: fold-0 index -> calibration threshold (best F1) -> held-out calls
    role = np.load(OUT / "six_role.npy")
    ci6, yl6 = ilines.ci.to_numpy(), ilines.pos.to_numpy()
    mi, mq = role[ci6] == 0, role[ci6] > 0
    sims, idxs = topk_sims(E_idx[mq], E_idx[mi], 20)
    w = np.exp((sims - sims.max(1, keepdims=True)) / 0.05)
    s_line = (w * yl6[mi][idxs]).sum(1) / w.sum(1)
    cmax = pd.Series(s_line).groupby(ci6[mq]).max()
    cal = cmax[role[cmax.index] == 1]
    c2 = np.unique(np.quantile(cal, np.linspace(0, 1, 101)))
    thr6 = max(c2, key=lambda t: f1(yc_i[cal.index], cal.to_numpy(), t))
    pred = []
    for r in d.itertuples():
        if r.set == "balanced":
            pred.append(int(cmax[int(r.six_row)] >= thr6))
        else:
            pred.append(int(s_ext[int(r.ext_row)] >= thr))
    d["callsense"] = pred
    d[["set", "verdict", "case_type", "callsense"]].to_parquet(OUT / "callsense.parquet", index=False)
    print("thresholds", round(float(thr), 3), round(float(thr6), 3))
    print(pd.DataFrame({s: scores(g.verdict, g.callsense) for s, g in d.groupby("set")}).T.to_string())


def scores(y, p):
    y, p = np.asarray(y), np.asarray(p)
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    return dict(n=len(y), fraud_share=round(float(y.mean()), 3), precision=round(tp / max(1, tp + fp), 3), recall=round(tp / max(1, tp + fn), 3),
                f1=round(2 * tp / max(1, 2 * tp + fp + fn), 3), accuracy=round(float((p == y).mean()), 3))


def ask(base, key, model, prompt):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 4, "temperature": 0}).encode()
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}", "User-Agent": "embeddathon-eval/0.1"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=120))
    text = (r["choices"][0]["message"]["content"] or "").strip().upper()
    u = r.get("usage") or {}
    return dict(answer=text[:8], pred=int(text.startswith("YES")), prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                seconds=round(time.time() - t, 2))


def llm(model):
    base, key = os.environ["LLM_API_BASE"], os.environ["LLM_API_KEY"]
    d = call_sets()
    f = OUT / f"llm_{model.replace('/', '__')}.jsonl"
    done = {json.loads(x)["i"] for x in f.read_text().splitlines()} if f.exists() else set()
    todo = [i for i in range(len(d)) if i not in done]
    print(f"{model}: {len(done)} done, {len(todo)} to go")
    errors = 0
    with cf.ThreadPoolExecutor(int(os.environ.get("LLM_WORKERS", "4"))) as ex, open(f, "a") as out:
        futs = {ex.submit(ask, base, key, model, PROMPT.format(policy=d.policy[i], transcript=fmt(d.transcript[i]))): i for i in todo}
        for fu in cf.as_completed(futs):
            i = futs[fu]
            try:
                out.write(json.dumps(dict(i=i, **fu.result())) + "\n"); out.flush()
            except Exception as e:     # no retry loops: count, report, stop if the service is failing
                errors += 1
                print("error", i, str(e)[:120])
                if errors >= 5:
                    print("5 errors: stopping; re-run later to resume")
                    ex.shutdown(cancel_futures=True)
                    return


def report():
    d = call_sets()
    cs = pd.read_parquet(OUT / "callsense.parquet")
    rows = []
    for s in ("test", "cross_domain", "balanced"):
        m = (d.set == s).to_numpy()
        rows.append(dict(set=s, judge="CallSense (Param2 kNN, no training)", **scores(cs.verdict[m], cs.callsense[m]), prompt_tokens_per_call=None))
        rows.append(dict(set=s, judge="Always answer fraud (reference)", **scores(cs.verdict[m], np.ones(m.sum(), dtype=int)), prompt_tokens_per_call=None))
    for f in sorted(OUT.glob("llm_*.jsonl")):
        name = f.stem[4:].replace("__", "/")
        a = pd.DataFrame([json.loads(x) for x in f.read_text().splitlines()]).drop_duplicates("i").set_index("i")
        for s in ("test", "cross_domain", "balanced"):
            idx = [i for i in np.where((d.set == s).to_numpy())[0] if i in a.index]
            if not idx:
                continue
            rows.append(dict(set=s, judge=f"{name} (zero-shot LLM)", **scores(d.verdict.to_numpy()[idx], a.loc[idx, "pred"].to_numpy()),
                             prompt_tokens_per_call=round(float(a.loc[idx, "prompt_tokens"].mean()), 0) if a.loc[idx, "prompt_tokens"].notna().any() else None))
    r = pd.DataFrame(rows)
    dst = ROOT / "evaluation" / "judge_icfd" / "zero_shot_llms.csv"
    r.to_csv(dst, index=False)
    print(r.to_string(index=False))


if __name__ == "__main__":
    {"callsense": lambda: callsense(), "llm": lambda: llm(sys.argv[2]), "report": lambda: report()}[sys.argv[1]]()
