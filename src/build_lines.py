"""Flatten all datasets into one line table: cache/lines.parquet. No model calls.

One row per caller or bot line (system and tool messages dropped), with call id, turn index,
role, text and metadata. FABRIC goes to cache/fabric_texts.parquet (questions and answers).
"""
import ast
import json
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
DS = ROOT / "datasets"
OUT = ROOT / "cache"


def verbalyze():
    rows = []
    for split in ("train", "val", "test"):
        for line in (DS / "verbalyze" / f"{split}.jsonl").open(encoding="utf-8"):
            c = json.loads(line)
            md = c["metadata"]
            turn = 0
            for m in c["messages"]:
                if m["role"] not in ("user", "assistant"):
                    continue
                text = (m.get("content") or "").strip()
                if text:
                    rows.append(dict(source="verbalyze", split=split, call_id=c["id"], turn=turn,
                                     role="bot" if m["role"] == "assistant" else "caller", text=text,
                                     lang=md["primary_language"], scenario=md.get("scenario"),
                                     sector=None, call_type=None, script=None,
                                     tool_after=",".join(t.get("function", t).get("name", "") for t in (m.get("tool_calls") or []))))
                turn += 1
    return rows


def bharat_voice():
    rows = []
    for split in ("train", "test"):
        d = pd.read_parquet(DS / "bharat-voice" / "telugu" / f"{split}.parquet")
        for r in d.itertuples():
            msgs = ast.literal_eval(r.messages) if isinstance(r.messages, str) else list(r.messages)
            turn = 0
            for m in msgs:
                if m["role"] not in ("user", "assistant"):
                    continue
                text = (m.get("content") or "").strip()
                tc = m.get("tool_calls")
                tc = list(tc) if tc is not None else []
                names = ",".join((t.get("function") or {}).get("name", "") for t in tc)
                if text:
                    rows.append(dict(source="bharat_voice", split=split, call_id="bv_" + r.id, turn=turn,
                                     role="bot" if m["role"] == "assistant" else "caller", text=text,
                                     lang="te", scenario=r.subdomain, sector=r.sector, call_type=r.call_type,
                                     script=r.script, tool_after=names))
                turn += 1
    return rows


def fabric():
    f = pd.read_parquet(DS / "fabric" / "data" / "train-00000-of-00001.parquet")
    rows = []
    for r in f.itertuples():
        for lang in ("en", "hi", "hinglish", "te", "bn", "ta"):
            rows.append(dict(fid=r.id, kind="question", lang=lang, category=r.category, text=getattr(r, f"question_{lang}")))
        rows.append(dict(fid=r.id, kind="answer", lang="en", category=r.category, text=r.answer))
    return pd.DataFrame(rows)


def unique_call_ids(lines):
    """Some dataset IDs are reused by different conversations (across and within splits; 650 in verbalyze).
    Each contiguous run of rows is one conversation; later runs of a reused ID get a suffix (~2, ~3...).
    Row order (and so line_id and the embedding rows) is unchanged."""
    run = (lines.call_id != lines.call_id.shift()).cumsum()
    first = lines.groupby(run).call_id.first()
    k = first.groupby(first).cumcount() + 1
    new = first.where(k == 1, first + "~" + k.astype(str))
    lines = lines.copy()
    lines["call_id"] = run.map(new).to_numpy()
    return lines


def main():
    OUT.mkdir(exist_ok=True)
    lines = pd.DataFrame(verbalyze() + bharat_voice())
    lines.insert(0, "line_id", range(len(lines)))
    lines = unique_call_ids(lines)
    lines.to_parquet(OUT / "lines.parquet", index=False)
    print("lines:", len(lines), lines.groupby(["source", "role"]).size().to_dict())
    fb = fabric()
    fb.to_parquet(OUT / "fabric_texts.parquet", index=False)
    print("fabric texts:", len(fb))


if __name__ == "__main__":
    main()
