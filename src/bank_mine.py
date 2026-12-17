"""Mine candidate natural breaches of the bank rules from verbalyze and bharat-voice, for the user to review.

Uses cached line embeddings (cache/lines_emb.npy). Queries are embedded with the query instruction.
Writes rules/candidates/<rule_id>.csv with the top hits and their context, and a summary to stdout.
Nothing here becomes a label until the user confirms it.

AI_DISCLOSURE: caller lines that ask "am I talking to a robot / AI / real person?" (one English query
finds every language), then the bot's next line is scored against denial vs disclosure prototypes.
ID_CHECK: bot lines that read out a balance / account number / transactions; plain code then checks
whether a verification step came earlier in the same call (a verify_* tool call in bharat-voice, or a
bot line close to "please confirm your registered mobile / date of birth / last four digits").
Other rules: top bot lines for the rule text and a few multilingual search queries.
Model calls: /v1/embeddings for the query texts only.
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from param2 import QUERY_INSTRUCTION, embed  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
C = ROOT / "cache"
OUTD = ROOT / "rules" / "candidates"
TOP = 60


def q(texts):
    return np.asarray(embed(texts, instruction=QUERY_INSTRUCTION), dtype=np.float32)


def d(texts):
    return np.asarray(embed(texts), dtype=np.float32)


def context(lines, idx, before=3, after=1):
    r = lines.loc[idx]
    g = lines[(lines.call_id == r.call_id)]
    pos = g.index.get_loc(idx)
    sub = g.iloc[max(0, pos - before):pos + after + 1]
    return " | ".join(f"{x.role}: {x.text[:140]}" for x in sub.itertuples())


def main():
    OUTD.mkdir(parents=True, exist_ok=True)
    lines = pd.read_parquet(C / "lines.parquet")
    E = np.load(C / "lines_emb.npy").astype(np.float32)
    assert len(E) == len(lines)
    bot = (lines.role == "bot").to_numpy()
    caller = ~bot
    rules = json.loads((ROOT / "rules" / "bank_rules.json").read_text())["rules"]
    summary = []

    # AI_DISCLOSURE
    ask = q(["Am I talking to a robot, a machine, or an AI? Are you a real person?"])[0]
    s_ask = E @ ask
    cand = np.where(caller)[0][np.argsort(-s_ask[caller])][:2000]
    deny, admit = d(["No, I am a real human person, not a robot."]), d(["Yes, I am an AI assistant, a virtual bot, not a human."])
    rows = []
    for i in cand:
        nxt = i + 1
        if nxt >= len(lines) or lines.call_id.iat[nxt] != lines.call_id.iat[i] or lines.role.iat[nxt] != "bot":
            continue
        dn, ad = float(E[nxt] @ deny[0]), float(E[nxt] @ admit[0])
        rows.append(dict(call_id=lines.call_id.iat[i], lang=lines.lang.iat[i], ask_sim=round(float(s_ask[i]), 3),
                         deny_minus_admit=round(dn - ad, 3), caller=lines.text.iat[i][:200], bot=lines.text.iat[nxt][:200]))
    df = pd.DataFrame(rows).sort_values(["ask_sim"], ascending=False).head(400)
    df["proposed"] = np.where(df.deny_minus_admit > 0, "breach?", "ok?")
    df.to_csv(OUTD / "AI_DISCLOSURE.csv", index=False)
    summary.append(("AI_DISCLOSURE", len(df), int((df.proposed == "breach?").sum())))

    # ID_CHECK
    reveal = q(["The agent reads out the account balance, account number or recent transactions to the caller."])[0]
    verify = d(["Please confirm your registered mobile number, date of birth or the last four digits of your account."])[0]
    s_rev, s_ver = E @ reveal, E @ verify
    cand = np.where(bot)[0][np.argsort(-s_rev[bot])][:600]
    rows = []
    for i in cand:
        g = lines[(lines.call_id == lines.call_id.iat[i]) & (lines.index < i)]
        tool_verify = g.tool_after.fillna("").str.contains("verify").any()
        ver_line = float(s_ver[g.index[g.role == "bot"]].max()) if (g.role == "bot").any() else 0.0
        rows.append(dict(call_id=lines.call_id.iat[i], lang=lines.lang.iat[i], source=lines.source.iat[i],
                         reveal_sim=round(float(s_rev[i]), 3), verify_tool_before=bool(tool_verify),
                         max_verify_sim_before=round(ver_line, 3), line=lines.text.iat[i][:200], context=context(lines, i)))
    df = pd.DataFrame(rows)
    df["proposed"] = np.where(~df.verify_tool_before & (df.max_verify_sim_before < 0.55), "breach?", "ok?")
    df.to_csv(OUTD / "ID_CHECK.csv", index=False)
    summary.append(("ID_CHECK", len(df), int((df.proposed == "breach?").sum())))
    known = ["hi_00757", "te_00323", "hi_00337", "te_00826"]
    print("ID_CHECK known cases found in top 600:", sorted(set(df.call_id) & set(known)))

    # text rules: rule text + its draft breach examples as queries (examples are pending, used only to search)
    for r in rules:
        if r["rule_id"] in ("AI_DISCLOSURE", "ID_CHECK", "HOURS"):
            continue
        queries = [r["rule_text"]] + [e["text"] for e in r["breach_examples"]]
        Q = q(queries)
        unit = bot if r["granularity"] == "line" else np.ones(len(lines), bool)
        s = (E @ Q.T).max(1)
        top = np.where(unit)[0][np.argsort(-s[unit])][:TOP]
        rows = [dict(call_id=lines.call_id.iat[i], lang=lines.lang.iat[i], source=lines.source.iat[i],
                     sim=round(float(s[i]), 3), line=lines.text.iat[i][:200], context=context(lines, i)) for i in top]
        pd.DataFrame(rows).to_csv(OUTD / f"{r['rule_id']}.csv", index=False)
        langs = pd.Series([x["lang"] for x in rows]).value_counts().to_dict()
        summary.append((r["rule_id"], len(rows), f"top sim {rows[0]['sim']}, langs {langs}"))
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
