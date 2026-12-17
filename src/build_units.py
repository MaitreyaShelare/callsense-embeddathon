"""Build the extra text granularities from cache/lines.parquet. No model calls.

Each unit table has: unit_id, anchor_line_id (the line the unit points at, or -1 for whole calls),
call_id, source, text. Speaker labels are "Caller:" and "Bot:".
  line_labeled  "Bot: <line>"
  exchange      for each bot line: the caller turn just before it (if any) plus the bot line
  window3       for each line: the two lines before it plus the line itself
  call          the whole call, labelled, capped at CALL_CHARS characters
"""
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
C = ROOT / "cache"
CALL_CHARS = 4000
LAB = {"bot": "Bot", "caller": "Caller"}


def main():
    lines = pd.read_parquet(C / "lines.parquet").sort_values("line_id")
    lab = (lines.role.map(LAB) + ": " + lines.text).tolist()
    lines = lines.assign(lab=lab)
    out = {k: [] for k in ("line_labeled", "exchange", "window3", "call")}
    for call_id, g in lines.groupby("call_id", sort=False):
        ids, roles, labs, src = g.line_id.tolist(), g.role.tolist(), g.lab.tolist(), g.source.iloc[0]
        for i in range(len(ids)):
            out["line_labeled"].append((ids[i], call_id, src, labs[i]))
            out["window3"].append((ids[i], call_id, src, "\n".join(labs[max(0, i - 2):i + 1])))
            if roles[i] == "bot":
                prev = labs[i - 1] + "\n" if i > 0 and roles[i - 1] == "caller" else ""
                out["exchange"].append((ids[i], call_id, src, prev + labs[i]))
        full = "\n".join(labs)
        out["call"].append((-1, call_id, src, full[:CALL_CHARS]))
    for name, rows in out.items():
        df = pd.DataFrame(rows, columns=["anchor_line_id", "call_id", "source", "text"])
        df.insert(0, "unit_id", range(len(df)))
        df.to_parquet(C / f"units_{name}.parquet", index=False)
        L = df.text.str.len()
        print(f"{name:13s} {len(df):7d} units  chars p50={int(L.median())} p95={int(L.quantile(.95))} max={L.max()}"
              + (f"  truncated={int((L >= CALL_CHARS).sum())}" if name == "call" else ""))


if __name__ == "__main__":
    main()
