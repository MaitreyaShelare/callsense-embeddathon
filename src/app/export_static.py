"""Export the dashboard as a static site (site/) for Cloudflare Workers static assets.

Reads from the running local server (src/app/server.py on :8765), so the public site shows exactly what the app
computed. No model calls happen here: searches and audits come from the server's cache (cache/query_cache.json).
The public site therefore serves precomputed results only; the API key never leaves the team's machine.

Run: /mnt/data/research/envs/ml/bin/python -I src/app/export_static.py
"""
import json
import pathlib
import re
import shutil
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
SITE = ROOT / "site"
B = "http://localhost:8765"


def get(p):
    return json.load(urllib.request.urlopen(B + p, timeout=120))


def post(p, d):
    r = urllib.request.Request(B + p, data=json.dumps(d).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=120))


def save(rel, obj):
    f = SITE / "data" / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))


def main():
    if SITE.exists():
        shutil.rmtree(SITE)
    (SITE / "data").mkdir(parents=True)
    calls = set()
    for name in ("overview", "stats", "rules", "eval", "demo_calls", "audits", "scam_timelines", "live_samples"):
        obj = get(f"/api/{name}")
        save(f"{name}.json", obj)
        if name == "demo_calls":
            calls |= {d["call_id"] for d in obj}
    for r in get("/api/rules"):
        for band in ("FLAG", "UNSURE"):
            xs = get(f"/api/rule/{r['rule_id']}?band={band}&limit=25")
            save(f"rule/{r['rule_id']}_{band}.json", xs)
            calls |= {x["call_id"] for x in xs}
    # searches: every query in src/app/demo_queries.json (all cached, so no model calls)
    qs = json.loads((ROOT / "src" / "app" / "demo_queries.json").read_text())["searches"]
    searches = {}
    for q in qs:
        r = post("/api/search", {"q": q, "k": 25})
        assert r["cached"], f"not cached: {q}"
        searches[q.strip()] = r
        calls |= {x["call_id"] for x in r["results"]}
    save("search.json", searches)
    # audits: the presets in index.html plus the audit history
    html = (ROOT / "src" / "app" / "static" / "index.html").read_text()
    blk = html[html.index("const PRESETS = ["):]
    blk = blk[:blk.index("];") + 1]
    presets = [(t, json.loads(ex), role) for t, ex, role in re.findall(r'\{title: "(.*?)", examples: (\[.*?\]), role: "(\w*)"\}', blk)]
    audits = {}
    for t, ex, role in presets:
        r = post("/api/audit", {"title": t, "examples": ex, "role": role or None, "k": 40})
        assert r["cached"], f"audit not cached: {t}"
        audits["\n".join(ex) + "|" + (role or "")] = r
        calls |= {x["call_id"] for x in r["results"]}
    save("audit.json", audits)
    # live demo: the sample transcripts, line by line (all cached, so no model calls)
    live = {}
    for smp in get("/api/live_samples"):
        state, hist, first = {}, [], None
        for ln in smp["text"].splitlines():
            who, txt = ln.split(":", 1)
            txt, first = txt.strip(), first or who.strip()
            if smp["mode"] == "scam":   # same as the page: first speaker is the stranger; context = the two lines before
                prev = hist[-2:]
                r = post("/api/live", {"mode": "scam", "text": txt, "role": None, "who": "Agent" if who.strip() == first else "Customer", "prev": prev})
                hist.append(["Agent" if who.strip() == first else "Customer", txt])
                key = f"scam|null|{txt}|" + "\n".join(p[1] for p in prev)
            else:
                role = "bot" if who.strip().lower() in ("bot", "agent") else "caller"
                r = post("/api/live", {"mode": "judge", "text": txt, "role": role, "state": state})
                state = r.get("state", state)
                key = f"judge|{role}|{txt}"
            assert r["cached"], f"live line not cached: {txt[:40]}"
            live[key] = r
    save("live.json", live)
    # address of the live-scoring tunnel (src/app/tunnel.sh); without it the public page replays samples only
    la = ROOT / "src" / "app" / "live_api.json"
    if la.exists():
        save("live_api.json", json.loads(la.read_text()))
    save("audits.json", get("/api/audits"))   # history after re-running presets
    for cid in sorted(calls):
        save(f"call/{urllib.parse.quote(cid, safe='')}.json", get(f"/api/call/{urllib.parse.quote(cid, safe='')}"))
    page = html.replace("<script>\nconst ICON", "<script>\nwindow.STATIC_SITE = true;\nconst ICON", 1)
    assert "STATIC_SITE = true" in page
    (SITE / "index.html").write_text(page)
    (SITE / "_headers").write_text("/data/*\n  Cache-Control: public, max-age=300\n/*\n  X-Content-Type-Options: nosniff\n  Referrer-Policy: strict-origin-when-cross-origin\n")
    size = sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file())
    print(f"site/: {sum(1 for f in SITE.rglob('*') if f.is_file())} files, {size / 1e6:.1f} MB, {len(calls)} calls, "
          f"{len(searches)} searches, {len(audits)} audits")


if __name__ == "__main__":
    main()
