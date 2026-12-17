"""Does the embedding judge work beyond ICFD? Call-QA labels from the two call datasets.

No new model calls: reuses cache/lines_emb.npy (line vectors, no instruction).
Labels come from the datasets themselves (set by their generators), not from an LLM we ran.

Tasks (each a typical LLM-judge QA question):
  bharat-voice (Telugu, 2,500 calls):
    outcome        "How did the call end?" resolved / callback / escalated / declined / unresolved
    escalated      "Was the caller handed to a human?" (binary)
    upset          "Was the caller upset?" angry/frustrated/irritated/annoyed/panicked vs rest (binary)
    call_type      inbound support / reminder / verification / sales / survey / collections
  verbalyze (12 languages, 16,370 calls):
    style          normal / code_switch / emotional / stt_garbled / barge_in / correction / interruption / wrong_lang
    wrong_lang     "Did the bot answer in the wrong language?" (binary)
Splits:
  random       calls split 60/40 (index/test)
  cross-script bharat-voice: index = Telugu script, test = romanised Telugu (and the reverse)
  cross-lang   verbalyze: index = 11 languages, test = the held-out one (looped over all 12)
Judge: kNN (k=20, similarity-weighted, temperature 0.05) on a call vector. Call vector = mean of its line
vectors ("call"), or mean of the last 3 lines ("end") for outcome-type questions.
Baselines (plain code, no model): majority class; character 3-5-gram TF-IDF kNN with the same k.
Triage: confidence = winning vote share; threshold chosen on half the test calls for 95% accuracy,
reported on the other half (coverage = share of calls decided without an LLM).
Output: cache/qa_labels/results.csv
"""
import pathlib

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score

ROOT = pathlib.Path(__file__).resolve().parent.parent
C = ROOT / "cache"
OUT = C / "qa_labels"
OUT.mkdir(exist_ok=True)
K, T = 20, 0.05
UPSET = {"angry", "frustrated", "irritated", "annoyed", "panicked"}
STYLES = ["normal", "code_switch", "emotional", "stt_garbled", "barge_in", "correction", "interruption", "wrong_lang_response"]


def call_vectors(lines, E, last=None):
    out = {}
    for cid, g in lines.groupby("call_id", sort=False):
        idx = g.index.to_numpy()
        if last:
            idx = idx[-last:]
        v = E[idx].astype(np.float32).mean(0)
        out[cid] = v / np.linalg.norm(v)
    return out


def knn_predict(S, ytr, classes):
    """S: test x index similarity. Returns predicted class and vote share."""
    top = np.argpartition(-S, K, axis=1)[:, :K]
    w = np.exp(np.take_along_axis(S, top, 1) / T)
    votes = np.zeros((len(S), len(classes)))
    yi = np.searchsorted(classes, ytr)
    for c in range(len(classes)):
        votes[:, c] = (w * (yi[top] == c)).sum(1)
    votes /= votes.sum(1, keepdims=True)
    return classes[votes.argmax(1)], votes.max(1)


def triage(y, pred, conf, rng, target=0.95):
    n = len(y)
    perm = rng.permutation(n)
    a, b = perm[: n // 2], perm[n // 2:]
    thr = 1.01
    for t in np.unique(conf[a])[::-1]:  # lowest threshold that still meets the target on half a
        m = conf[a] >= t
        if m.sum() >= 10 and (pred[a][m] == y[a][m]).mean() >= target:
            thr = t
    m = conf[b] >= thr
    return float(m.mean()), float((pred[b][m] == y[b][m]).mean()) if m.any() else float("nan")


def evaluate(task, split, ytr, yte, Vtr, Vte, Ttr, Tte, rng):
    classes = np.unique(np.concatenate([ytr, yte]))
    rows = []
    maj = pd.Series(ytr).mode()[0]
    pm = np.full(len(yte), maj)
    rows.append(dict(method="majority", pred=pm, conf=np.ones(len(yte))))
    for name, (A, B) in {"param2_knn": (Vtr, Vte), "tfidf_knn": (Ttr, Tte)}.items():
        S = B @ A.T
        S = S.toarray() if hasattr(S, "toarray") else S
        p, c = knn_predict(np.asarray(S, dtype=np.float32), ytr, classes)
        rows.append(dict(method=name, pred=p, conf=c))
    out = []
    for r in rows:
        cov, acc95 = triage(yte, r["pred"], r["conf"], rng) if r["method"] != "majority" else (np.nan, np.nan)
        out.append(dict(task=task, split=split, method=r["method"], n_index=len(ytr), n_test=len(yte),
                        n_classes=len(classes), accuracy=accuracy_score(yte, r["pred"]),
                        macro_f1=f1_score(yte, r["pred"], average="macro", zero_division=0),
                        coverage_at_95=cov, acc_on_covered=acc95))
    return out


def main():
    rng = np.random.default_rng(0)
    lines = pd.read_parquet(C / "lines.parquet")
    E = np.load(C / "lines_emb.npy", mmap_mode="r")
    res = []

    # ---------- bharat-voice ----------
    bv = pd.concat([pd.read_parquet(ROOT / "datasets/bharat-voice/telugu" / f) for f in ("train.parquet", "test.parquet")])
    bv["call_id"] = "bv_" + bv.id
    bv = bv.set_index("call_id")
    L = lines[lines.source == "bharat_voice"]
    txt = L.groupby("call_id", sort=False).text.apply(" \n ".join)
    vc, ve = call_vectors(L, E), call_vectors(L, E, last=3)
    cids = np.array([c for c in txt.index if c in bv.index])
    lab = {"outcome": bv.outcome, "escalated": (bv.outcome == "escalated_to_human").map({True: "yes", False: "no"}),
           "upset": bv.user_emotion.isin(UPSET).map({True: "yes", False: "no"}), "call_type": bv.call_type}
    script = bv.loc[cids, "script"].to_numpy()
    tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True).fit(txt.loc[cids])
    TF = tf.transform(txt.loc[cids])
    perm = rng.permutation(len(cids))
    splits = {"random": (perm[: int(.6 * len(cids))], perm[int(.6 * len(cids)):]),
              "cross_script native->latin": (np.where(script == "native")[0], np.where(script == "latin")[0]),
              "cross_script latin->native": (np.where(script == "latin")[0], np.where(script == "native")[0])}
    for task, s in lab.items():
        y = s.loc[cids].to_numpy().astype(str)
        for vname, vd in (("call", vc), ("end3", ve)):
            if vname == "end3" and task not in ("outcome", "escalated"):
                continue
            V = np.stack([vd[c] for c in cids])
            for sp, (a, b) in splits.items():
                for r in evaluate(task, sp, y[a], y[b], V[a], V[b], TF[a], TF[b], rng):
                    if vname == "end3" and r["method"] != "param2_knn":
                        continue
                    r["dataset"], r["unit"] = "bharat-voice", vname
                    res.append(r)
                print(task, vname, sp, "done", flush=True)

    # ---------- verbalyze ----------
    L = lines[lines.source == "verbalyze"]
    meta = L.groupby("call_id", sort=False).agg(scenario=("scenario", "first"), lang=("lang", "first"))
    meta["style"] = meta.scenario.str.replace(r"^[a-z]+_", "", regex=True)
    meta = meta[meta["style"].isin(STYLES)]
    cids = meta.index.to_numpy()
    txt = L[L.call_id.isin(cids)].groupby("call_id", sort=False).text.apply(" \n ".join).loc[cids]
    vc = call_vectors(L[L.call_id.isin(cids)], E)
    V = np.stack([vc[c] for c in cids])
    TF = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=300000).fit_transform(txt)
    lang = meta.lang.to_numpy()
    lab = {"style": meta["style"].to_numpy(), "wrong_lang": np.where(meta["style"] == "wrong_lang_response", "yes", "no")}
    perm = rng.permutation(len(cids))
    for task, y in lab.items():
        y = y.astype(str)
        a, b = perm[: int(.6 * len(cids))], perm[int(.6 * len(cids)):]
        for r in evaluate(task, "random", y[a], y[b], V[a], V[b], TF[a], TF[b], rng):
            r["dataset"], r["unit"] = "verbalyze", "call"
            res.append(r)
        # cross-language: hold out each language, pool the test predictions
        agg = {}
        for lg in np.unique(lang):
            a, b = np.where(lang != lg)[0], np.where(lang == lg)[0]
            for r in evaluate(task, "cross_lang", y[a], y[b], V[a], V[b], TF[a], TF[b], rng):
                agg.setdefault(r["method"], []).append((r, len(b)))
        for m, lst in agg.items():
            w = np.array([n for _, n in lst], float)
            r = dict(lst[0][0])
            for col in ("accuracy", "macro_f1", "coverage_at_95", "acc_on_covered"):
                r[col] = float(np.nansum([x[col] * n for x, n in lst]) / w.sum())
            r["n_test"], r["dataset"], r["unit"], r["split"] = int(w.sum()), "verbalyze", "call", "cross_lang (12 held out, pooled)"
            res.append(r)
        print(task, "done", flush=True)

    df = pd.DataFrame(res)[["dataset", "task", "split", "unit", "method", "n_classes", "n_index", "n_test", "accuracy",
                            "macro_f1", "coverage_at_95", "acc_on_covered"]]
    df.to_csv(OUT / "results.csv", index=False)
    with pd.option_context("display.width", 250):
        print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
