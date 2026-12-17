"""FABRIC cross-lingual test (no model calls; uses cache/fabric_*.npy).
Q->Q: a question in language X (as a query, with instruction) must retrieve the same question in language Y
(as a document) among the 204 questions of language Y. Q->A: a question in any language must retrieve its
English answer among the 204 answers. Reports top-1 and top-5 accuracy, and MRR.
"""
import pathlib
import numpy as np
import pandas as pd

C = pathlib.Path(__file__).resolve().parent.parent / "cache"
fb = pd.read_parquet(C / "fabric_texts.parquet")
q = fb[fb.kind == "question"].reset_index(drop=True)
a = fb[fb.kind == "answer"].reset_index(drop=True)
Qq = np.load(C / "fabric_q_query.npy").astype(np.float32)
Qd = np.load(C / "fabric_q_doc.npy").astype(np.float32)
Ad = np.load(C / "fabric_a_doc.npy").astype(np.float32)
langs = ["en", "hi", "hinglish", "te", "bn", "ta"]


def score(S, gold):
    rank = (S > S[np.arange(len(S)), gold][:, None]).sum(1)
    return (rank == 0).mean(), (rank < 5).mean(), (1 / (rank + 1)).mean()


rows = []
for lx in langs:
    mx = (q.lang == lx).to_numpy()
    for ly in langs:
        if lx == ly:
            continue
        my = (q.lang == ly).to_numpy()
        S = Qq[mx] @ Qd[my].T
        fid_y = q.fid[my].tolist()
        gold = np.array([fid_y.index(f) for f in q.fid[mx]])
        t1, t5, mrr = score(S, gold)
        rows.append(dict(task="Q->Q", query=lx, target=ly, top1=t1, top5=t5, mrr=mrr))
    S = Qq[mx] @ Ad.T
    fid_a = a.fid.tolist()
    gold = np.array([fid_a.index(f) for f in q.fid[mx]])
    t1, t5, mrr = score(S, gold)
    rows.append(dict(task="Q->A(en)", query=lx, target="en answer", top1=t1, top5=t5, mrr=mrr))
df = pd.DataFrame(rows)
df.to_csv(C / "fabric_results.csv", index=False)
pd.set_option("display.float_format", "{:.3f}".format)
print(df.pivot_table(index="query", columns="target", values="top1").to_string())
print("\nQ->Q mean top1 %.3f top5 %.3f" % (df[df.task == "Q->Q"].top1.mean(), df[df.task == "Q->Q"].top5.mean()))
print(df[df.task == "Q->A(en)"][["query", "top1", "top5", "mrr"]].to_string(index=False))
