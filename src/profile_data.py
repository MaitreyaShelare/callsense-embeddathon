"""Step 2: load verbalyze, drop system messages, split calls into lines, and profile them. No model calls."""
import collections
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
D = ROOT / "datasets" / "verbalyze"

# Banking / collections terms in several scripts. Rough keyword counts only, for profiling.
TERMS = {
    "latin": r"\b(bank|loan|emi|account|balance|repay|overdue|due|credit|debit|kyc|otp|upi|interest|instal?ment|recovery|collection|nbfc|muthoot)\b",
    "hi_mr": r"(बैंक|लोन|ऋण|कर्ज|ईएमआई|खाता|खाते|बैलेंस|शिल्लक|किस्त|हप्ता|हफ्ता|ब्याज|व्याज|बकाया|थकबाकी|वसूली|ओटीपी|मुथूट)",
    "bn_as": r"(ব্যাংক|ব্যাঙ্ক|বেংক|ঋণ|লোন|ইএমআই|অ্যাকাউন্ট|কিস্তি|সুদ|বকেয়া)",
    "ta": r"(வங்கி|கடன்|லோன்|இஎம்ஐ|கணக்கு|தவணை|வட்டி|பாக்கி)",
    "te": r"(బ్యాంక్|బ్యాంకు|రుణం|లోన్|ఈఎంఐ|ఖాతా|అకౌంట్|వాయిదా|వడ్డీ|బకాయి)",
    "kn": r"(ಬ್ಯಾಂಕ್|ಸಾಲ|ಲೋನ್|ಇಎಂಐ|ಖಾತೆ|ಕಂತು|ಬಡ್ಡಿ|ಬಾಕಿ)",
    "ml": r"(ബാങ്ക്|വായ്പ|ലോൺ|ഇഎംഐ|അക്കൗണ്ട്|തവണ|പലിശ|കുടിശ്ശിക)",
    "gu": r"(બેંક|લોન|ઋણ|ઇએમઆઇ|ખાતું|ખાતા|હપ્તો|વ્યાજ|બાકી)",
    "pa": r"(ਬੈਂਕ|ਲੋਨ|ਕਰਜ਼|ਈਐਮਆਈ|ਖਾਤਾ|ਕਿਸ਼ਤ|ਵਿਆਜ|ਬਕਾਇਆ)",
    "or": r"(ବ୍ୟାଙ୍କ|ଋଣ|ଲୋନ|ଇଏମଆଇ|ଖାତା|କିସ୍ତି|ସୁଧ|ବକେୟା)",
}
RX = {k: re.compile(v, re.I) for k, v in TERMS.items()}


def load():
    calls = []
    for split in ("train", "val", "test"):
        for line in (D / f"{split}.jsonl").open(encoding="utf-8"):
            c = json.loads(line)
            c["split"] = split
            calls.append(c)
    return calls


def main():
    calls = load()
    print("calls:", len(calls))
    lang = collections.Counter(c["metadata"]["primary_language"] for c in calls)
    print("languages:", dict(lang.most_common()))
    scen = collections.Counter(c["metadata"].get("scenario") for c in calls)
    print("scenarios (%d distinct), top 40:" % len(scen))
    for s, n in scen.most_common(40):
        print(f"  {n:5d}  {s}")
    print("meta keys:", sorted({k for c in calls for k in c["metadata"]}))
    roles = collections.Counter(m["role"] for c in calls for m in c["messages"])
    print("roles:", dict(roles))
    lines = [(c["id"], m["role"], m.get("content") or "") for c in calls for m in c["messages"] if m["role"] in ("user", "assistant")]
    lens = sorted(len(t) for _, _, t in lines)
    print("lines (user+assistant):", len(lines), "chars p50/p95/max:", lens[len(lens) // 2], lens[int(len(lens) * .95)], lens[-1])
    print("total chars:", sum(lens), "approx tokens (chars/3):", sum(lens) // 3)
    tool = sum(1 for c in calls for m in c["messages"] if m.get("tool_calls"))
    print("messages with tool_calls:", tool)
    sysp = collections.Counter()
    for c in calls:
        for m in c["messages"]:
            if m["role"] == "system":
                t = m["content"]
                sysp["NEVER say you are an AI" in t or "never reveal" in t.lower()] += 1
    print("system prompts telling bot to hide AI:", dict(sysp))

    # Banking calls per script family and per language.
    hits = collections.Counter()
    bank_by_lang = collections.Counter()
    bank_ids = []
    for c in calls:
        text = " ".join(m.get("content") or "" for m in c["messages"] if m["role"] != "system")
        found = [k for k, rx in RX.items() if rx.search(text)]
        for k in found:
            hits[k] += 1
        if found:
            bank_by_lang[c["metadata"]["primary_language"]] += 1
            bank_ids.append(c["id"])
    print("calls with a banking term, by script family:", dict(hits))
    print("calls with any banking term, by language:", dict(bank_by_lang.most_common()), "total", len(bank_ids))
    bscen = collections.Counter(c["metadata"].get("scenario") for c in calls if c["id"] in set(bank_ids))
    print("top scenarios among banking-term calls:")
    for s, n in bscen.most_common(25):
        print(f"  {n:5d}  {s}")


if __name__ == "__main__":
    main()
