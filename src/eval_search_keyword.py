"""Search evaluation for the submission's evaluation/ folder: Param2 Embedding against keyword search, on FABRIC.

FABRIC (CC BY 4.0): 204 Indian finance questions, each written in English, Hindi, Hinglish, Telugu, Bengali and Tamil,
with one English answer each. Two tasks, every question used as a test query:
  - question -> English answer: a question in any of the 6 languages must find its own answer among the 204 answers;
  - question -> same question in another language (30 language pairs, 204 candidates each).
Param2: query vectors (instruction "Retrieve text based on user query.") against document vectors, all cached in
cache/fabric_*.npy, so this script makes NO model calls. Keyword baselines (plain code, scikit-learn): TF-IDF on words,
and TF-IDF on character 3-5-grams (more forgiving of spelling and inflection).
Outputs, in evaluation/search/:
  results.csv          top-1 / top-5 accuracy and MRR per task, query language and method
  answers_outputs.csv  every query (1,224): its text, the right answer id, each method's top-5 answer ids, hit or miss,
                       and the start of Param2's top answer, so anyone can check what the product returned
"""
import pathlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

R = pathlib.Path(__file__).resolve().parent.parent
C, OUT = R / "cache", R / "evaluation" / "search"
fb = pd.read_parquet(C / "fabric_texts.parquet")
q = fb[fb.kind == "question"].reset_index(drop=True)
a = fb[fb.kind == "answer"].reset_index(drop=True)
Qq = np.load(C / "fabric_q_query.npy").astype(np.float32)
Qd = np.load(C / "fabric_q_doc.npy").astype(np.float32)
Ad = np.load(C / "fabric_a_doc.npy").astype(np.float32)
LANGS = ["en", "hi", "hinglish", "te", "bn", "ta"]
KW = {"keyword_words": dict(analyzer="word", token_pattern=r"(?u)\b\w+\b", sublinear_tf=True),
      "keyword_chars": dict(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)}


def kw_sims(queries, docs, cfg):
    v = TfidfVectorizer(**cfg).fit(list(docs) + list(queries))
    return (v.transform(queries) @ v.transform(docs).T).toarray()


def ranks(S, gold):
    return (S > S[np.arange(len(S)), gold][:, None]).sum(1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, out = [], []
    fid_a = a.fid.tolist()
    for lx in LANGS:
        mx = (q.lang == lx).to_numpy()
        qt = q.text[mx].tolist()
        gold = np.array([fid_a.index(f) for f in q.fid[mx]])
        sims = {"param2": Qq[mx] @ Ad.T, **{k: kw_sims(qt, a.text, cfg) for k, cfg in KW.items()}}
        for m, S in sims.items():
            rk = ranks(S, gold)
            rows.append(dict(task="question -> English answer", query_lang=lx, method=m, n=len(rk),
                             top1=(rk == 0).mean(), top5=(rk < 5).mean(), mrr=(1 / (rk + 1)).mean()))
        top = {m: np.argsort(-S, 1)[:, :5] for m, S in sims.items()}
        for i, (fid, text) in enumerate(zip(q.fid[mx], qt)):
            r = dict(query_lang=lx, question_id=fid, query=text, right_answer=fid)
            for m in sims:
                ids = [fid_a[j] for j in top[m][i]]
                r[f"{m}_top5"] = " ".join(ids); r[f"{m}_top1_hit"] = ids[0] == fid; r[f"{m}_top5_hit"] = fid in ids
            r["param2_top1_answer_start"] = a.text.iloc[top["param2"][i][0]][:160].replace("\n", " ")
            out.append(r)
        for ly in LANGS:
            if ly == lx:
                continue
            my = (q.lang == ly).to_numpy()
            fid_y = q.fid[my].tolist()
            g2 = np.array([fid_y.index(f) for f in q.fid[mx]])
            for m, S in {"param2": Qq[mx] @ Qd[my].T, **{k: kw_sims(qt, q.text[my], cfg) for k, cfg in KW.items()}}.items():
                rk = ranks(S, g2)
                rows.append(dict(task="question -> same question in another language", query_lang=f"{lx} -> {ly}", method=m, n=len(rk),
                                 top1=(rk == 0).mean(), top5=(rk < 5).mean(), mrr=(1 / (rk + 1)).mean()))
    d = pd.DataFrame(rows).round(3)
    d.to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(out).to_csv(OUT / "answers_outputs.csv", index=False)
    print(d[d.task.str.startswith("question -> E")].pivot_table(index="query_lang", columns="method", values=["top1", "top5"]).round(3).to_string())
    x = d[d.task.str.contains("same")]
    print(x.groupby("method")[["top1", "top5"]].mean().round(3).to_string())
    same = x[x.query_lang.isin(["hi -> hinglish", "hinglish -> hi", "en -> hinglish", "hinglish -> en"])]
    print(same.pivot_table(index="query_lang", columns="method", values="top1").to_string())


if __name__ == "__main__":
    main()
