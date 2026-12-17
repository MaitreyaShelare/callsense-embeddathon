"""CallSense: search and judge bank voice-bot calls with Param2 Embedding only.

Run: python src/app/server.py  (http://localhost:8765; port from CALLSENSE_PORT).
Works without an API key: with no embedded data in cache/ it serves the saved demo in site/; with data but no key,
saved searches, audits and sample lines work and new ones explain that a key is needed.
The only model call is POST /v1/embeddings to embed a search query (src/param2.py logs every call).
Query embeddings are cached in cache/query_cache.json so cached searches work with no API access.
Line vectors (cache/lines_emb.npy, 2048-d) are cut to 1024-d and re-normalised at load time.
"""
import json
import os
import pathlib
import re
import sys
import threading
import time

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
C = ROOT / "cache"
DIM = 1024
QCACHE = C / "query_cache.json"
from param2 import HAS_KEY, NO_KEY_MSG  # noqa: E402
PORT = int(os.environ.get("CALLSENSE_PORT", "8765"))

# Demo mode: a fresh clone has no embedded data (cache/ is not in the repo). Then serve the exported demo in site/,
# which holds every saved result and replays the sample transcripts, so the app runs with no key and no downloads.
if not ((C / "lines.parquet").exists() and (C / "lines_emb.npy").exists()):
    from fastapi.staticfiles import StaticFiles
    app = FastAPI()
    app.mount("/", StaticFiles(directory=ROOT / "site", html=True), name="site")
    if __name__ == "__main__":
        print(f"demo mode (no embedded data in cache/): serving the saved demo from site/. ready at http://localhost:{PORT}", flush=True)
        uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
        raise SystemExit(0)

print("loading lines...", flush=True)
if not HAS_KEY:
    print("no Param2 API key: saved searches, audits and sample lines work; new ones explain that a key is needed", flush=True)
LINES = pd.read_parquet(C / "lines.parquet")
LINES["call_pos"] = LINES.groupby("call_id").cumcount()
_E = np.load(C / "lines_emb.npy", mmap_mode="r")
E = np.empty((len(_E), DIM), dtype=np.float32)
for s in range(0, len(_E), 20000):
    blk = np.asarray(_E[s:s + 20000, :DIM], dtype=np.float32)
    E[s:s + 20000] = blk / np.linalg.norm(blk, axis=1, keepdims=True)
del _E
CALL_START = LINES.groupby("call_id").line_id.min().to_dict()
CALL_LEN = LINES.groupby("call_id").size().to_dict()
TEXT = LINES.text.to_numpy()
ROLE = LINES.role.to_numpy()
LANG = LINES.lang.to_numpy()
SRC = LINES.source.to_numpy()
CALLID = LINES.call_id.to_numpy()
LOWER = LINES.text.str.lower().to_numpy()
RULES = {r["rule_id"]: r for r in json.loads((ROOT / "rules" / "bank_rules.json").read_text())["rules"]}
VERD = pd.read_parquet(C / "verdicts.parquet") if (C / "verdicts.parquet").exists() else pd.DataFrame(
    columns=["rule", "line_id", "call_id", "score", "band", "provisional"])
VERD_BY_LINE = {}
for r in VERD.itertuples():
    VERD_BY_LINE.setdefault(int(r.line_id), []).append(dict(rule=r.rule, band=r.band, score=round(float(r.score), 3)))
# negative term for ad-hoc rule audits: mean sim of each line to its 10 nearest lines in a random pool
_rng = np.random.default_rng(1)
_perm = _rng.permutation(len(E))
NEG_POOL, CAL_POOL = _perm[:12000], _perm[12000:42000]   # disjoint, so calibration lines never match themselves
_nbp = C / "nb1024.npy"
if _nbp.exists() and len(np.load(_nbp, mmap_mode="r")) == len(E):
    NB = np.load(_nbp)
else:
    print("computing negative term (once)...", flush=True)
    NB = np.empty(len(E), dtype=np.float32)
    Xn = E[NEG_POOL]
    for s0 in range(0, len(E), 8192):
        S = E[s0:s0 + 8192] @ Xn.T
        NB[s0:s0 + 8192] = np.partition(S, -10, axis=1)[:, -10:].mean(1)
    np.save(_nbp, NB)
TOK_PER_LINE = 55.1   # measured mean prompt tokens per line on the event API (cache/model_calls.log)
AUDITS = C / "audits.json"
print("ready:", len(LINES), "lines", flush=True)

_lock = threading.Lock()
try:
    QC = json.loads(QCACHE.read_text())
except Exception:
    QC = {}
API_CALLS = {"n": 0}


def embed_query(q):
    key = q.strip()
    if key in QC:
        return np.asarray(QC[key], dtype=np.float32), True
    from param2 import QUERY_INSTRUCTION, embed
    v = np.asarray(embed([key], instruction=QUERY_INSTRUCTION)[0][:DIM], dtype=np.float32)
    v /= np.linalg.norm(v)
    with _lock:
        API_CALLS["n"] += 1
        QC[key] = [round(float(x), 6) for x in v]
        QCACHE.write_text(json.dumps(QC))
    return v, False


def embed_docs(texts):
    """Embed example lines as documents (no instruction). Cached under 'doc::' keys so audits replay offline."""
    out, miss = [None] * len(texts), []
    for i, t in enumerate(texts):
        k = "doc::" + t.strip()
        if k in QC:
            out[i] = np.asarray(QC[k], dtype=np.float32)
        else:
            miss.append(i)
    if miss:
        from param2 import embed
        vs = embed([texts[i].strip() for i in miss])
        with _lock:
            API_CALLS["n"] += 1
            for i, v in zip(miss, vs):
                v = np.asarray(v[:DIM], dtype=np.float32)
                v /= np.linalg.norm(v)
                out[i] = v
                QC["doc::" + texts[i].strip()] = [round(float(x), 6) for x in v]
            QCACHE.write_text(json.dumps(QC))
    return np.stack(out), len(miss) == 0


def ctx(i, before=2, after=2):
    cid = CALLID[i]
    lo, hi = CALL_START[cid], CALL_START[cid] + CALL_LEN[cid] - 1
    return [dict(line_id=j, role=ROLE[j], text=TEXT[j], hit=j == i) for j in range(max(lo, i - before), min(hi, i + after) + 1)]


app = FastAPI()

# Public live demo. The public site reaches this server through a Cloudflare tunnel (src/app/tunnel.sh). Requests that come
# through the tunnel (they carry cf-connecting-ip, or a non-local Host) may only call POST /api/live, one line at a time,
# under a per-visitor and a global rate limit. Everything else (search, audit, data) stays local-only.
SITE_ORIGIN = "https://callsense.maitreyashelare.workers.dev"
PUBLIC_PATHS = {"/api/live", "/api/ping"}
RATE_IP, RATE_ALL, WINDOW = 60, 400, 60.0   # lines per minute
_hits: dict = {}
_hits_lock = threading.Lock()


def _is_public(request):
    host = request.headers.get("host", "").split(":")[0]
    return "cf-connecting-ip" in request.headers or host not in ("localhost", "127.0.0.1")


def _rate_ok(ip):
    now = time.time()
    with _hits_lock:
        for k in (ip, "*"):
            _hits[k] = [t for t in _hits.get(k, []) if now - t < WINDOW]
        if len(_hits[ip]) >= RATE_IP or len(_hits["*"]) >= RATE_ALL:
            return False
        _hits[ip].append(now)
        _hits["*"].append(now)
        if len(_hits) > 5000:
            for k in [k for k, v in _hits.items() if not v]:
                del _hits[k]
    return True


@app.middleware("http")
async def public_gate(request, call_next):
    if not _is_public(request):
        return await call_next(request)
    cors = {"Access-Control-Allow-Origin": SITE_ORIGIN, "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type", "Access-Control-Max-Age": "600", "Vary": "Origin"}
    if request.url.path not in PUBLIC_PATHS:
        return JSONResponse({"detail": "Not found."}, status_code=404)
    if request.method == "OPTIONS":
        return Response(status_code=204, headers=cors)
    if request.url.path == "/api/live":
        if request.method != "POST":
            return JSONResponse({"detail": "POST only."}, status_code=405, headers=cors)
        ip = request.headers.get("cf-connecting-ip", "?")
        if not _rate_ok(ip):
            return JSONResponse({"detail": "Too many lines in the last minute. Please wait a moment and try again."},
                                status_code=429, headers=cors)
    resp = await call_next(request)
    resp.headers.update(cors)
    return resp


API_STATE = {"ok": HAS_KEY, "t": 0.0}   # last outcome of a live embedding call; after a failure, retried at most every 2 minutes


@app.get("/api/ping")
def ping():
    """Tells the page whether new lines can be scored (the event API is up) or only saved lines (cache)."""
    return {"ok": True, "api": HAS_KEY and (API_STATE["ok"] or time.time() - API_STATE["t"] > 120)}


class SearchReq(BaseModel):
    q: str
    lang: str | None = None
    role: str | None = None
    source: str | None = None
    k: int = 25


@app.get("/")
def index():
    return FileResponse(ROOT / "src" / "app" / "static" / "index.html")


@app.get("/api/stats")
def stats():
    return dict(lines=len(LINES), calls=int(LINES.call_id.nunique()),
                languages=LINES.lang.value_counts().to_dict(), sources=LINES.source.value_counts().to_dict(),
                cached_queries=len(QC), api_calls_this_session=API_CALLS["n"],
                provisional=bool(VERD.provisional.any()) if len(VERD) else False)


@app.post("/api/search")
def search(req: SearchReq):
    if not req.q.strip():
        raise HTTPException(400, "Type something to search for.")
    t0 = time.time()
    try:
        v, cached = embed_query(req.q)
    except Exception as e:  # API closed or unreachable
        raise HTTPException(503, NO_KEY_MSG if not HAS_KEY else f"This search isn't cached and the embedding API is unavailable ({str(e)[:80]}).")
    t1 = time.time()
    s = E @ v
    m = np.ones(len(s), bool)
    if req.lang:
        m &= LANG == req.lang
    if req.role:
        m &= ROLE == req.role
    if req.source:
        m &= SRC == req.source
    s = np.where(m, s, -9)
    top = np.argpartition(-s, req.k)[:req.k]
    top = top[np.argsort(-s[top])]
    t2 = time.time()
    words = [w for w in re.findall(r"\w+", req.q.lower()) if len(w) > 1]
    kw = int(np.fromiter((all(w in t for w in words) for t in LOWER), bool, len(LOWER)).sum()) if words else 0
    res = [dict(line_id=int(i), call_id=CALLID[i], lang=LANG[i], role=ROLE[i], source=SRC[i], score=round(float(s[i]), 3),
                text=TEXT[i], context=ctx(int(i)), verdicts=VERD_BY_LINE.get(int(i), [])) for i in top]
    langs = pd.Series([r["lang"] for r in res]).value_counts().to_dict()
    return dict(q=req.q, cached=cached, embed_ms=round((t1 - t0) * 1000, 1), search_ms=round((t2 - t1) * 1000, 1),
                searched=int(m.sum()), keyword_hits=kw, result_languages=langs, results=res)


@app.get("/api/rules")
def rules():
    out = []
    for rid, r in RULES.items():
        g = VERD[VERD.rule == rid]
        out.append(dict(rule_id=rid, title=r["title"], reference=r["reference"], verified=r.get("verified", False),
                        plain_meaning=r["plain_meaning"], granularity=r["granularity"],
                        flag=int((g.band == "FLAG").sum()), unsure=int((g.band == "UNSURE").sum()),
                        flag_calls=int(g[g.band == "FLAG"].call_id.nunique()),
                        by_lang={k: int(v) for k, v in pd.Series(LANG[g.line_id.to_numpy()]).value_counts().items()} if len(g) else {},
                        n_examples=sum(1 for e in r.get("breach_examples", [])),
                        examples_pending=sum(1 for e in r.get("breach_examples", []) if e["status"] != "approved")))
    return out


@app.get("/api/rule/{rid}")
def rule(rid: str, band: str | None = None, limit: int = 50):
    g = VERD[VERD.rule == rid]
    if band:
        g = g[g.band == band]
    g = g.sort_values("score", ascending=False).head(limit)
    return [dict(call_id=r.call_id, line_id=int(r.line_id), band=r.band, score=round(float(r.score), 3), lang=LANG[int(r.line_id)],
                 text=TEXT[int(r.line_id)], context=ctx(int(r.line_id))) for r in g.itertuples()]


@app.get("/api/call/{cid}")
def call(cid: str):
    if cid not in CALL_START:
        raise HTTPException(404, "No call with that ID.")
    lo = CALL_START[cid]
    lines = [dict(line_id=j, role=ROLE[j], text=TEXT[j], verdicts=VERD_BY_LINE.get(j, [])) for j in range(lo, lo + CALL_LEN[cid])]
    meta = LINES.iloc[lo][["lang", "source", "scenario", "sector", "call_type", "script"]].to_dict()
    bands = [v["band"] for l in lines for v in l["verdicts"]]
    verdict = "FLAG" if "FLAG" in bands else "UNSURE" if "UNSURE" in bands else "CLEAR"
    return dict(call_id=cid, verdict=verdict, meta={k: (None if pd.isna(v) else v) for k, v in meta.items()}, lines=lines)


class AuditReq(BaseModel):
    title: str = "New rule"
    examples: list[str]
    role: str | None = None
    lang: str | None = None
    k: int = 40


@app.post("/api/audit")
def audit(req: AuditReq):
    """Audit every past line against a new rule given only 1-6 example lines. No re-reading of calls."""
    ex = [e for e in req.examples if e.strip()][:6]
    if not ex:
        raise HTTPException(400, "Give at least one example line.")
    t0 = time.time()
    try:
        P, cached = embed_docs(ex)
    except Exception as e:
        raise HTTPException(503, NO_KEY_MSG if not HAS_KEY else f"These examples aren't cached and the embedding API is unavailable ({str(e)[:80]}).")
    t1 = time.time()
    s = (E @ P.T).max(1) - NB
    if len(P) > 1:   # absolute floor from how strongly the examples match each other
        G = P @ P.T
        loo = [float(np.delete(G[h], h).max() - np.partition(E[NEG_POOL] @ P[h], -10)[-10:].mean()) for h in range(len(P))]
        floor = 0.5 * float(np.median(loo))
    else:
        floor = 0.15
    hi = max(float(np.quantile(s[CAL_POOL], 0.9995)), floor)
    mid = max(float(np.quantile(s[CAL_POOL], 0.995)), 0.5 * floor)
    m = np.ones(len(s), bool)
    if req.role:
        m &= ROLE == req.role
    if req.lang:
        m &= LANG == req.lang
    sm = np.where(m, s, -9)
    top = np.argpartition(-sm, req.k)[:req.k]
    top = top[np.argsort(-sm[top])]
    t2 = time.time()
    fl, un = (sm > hi), (sm > mid) & (sm <= hi)
    by_lang = {}
    for band, mask in (("FLAG", fl), ("UNSURE", un)):
        for lg, n in pd.Series(CALLID[mask]).groupby(LANG[mask]).nunique().items():
            by_lang.setdefault(lg, {"FLAG": 0, "UNSURE": 0})[band] = int(n)
    res = [dict(line_id=int(i), call_id=CALLID[i], lang=LANG[i], role=ROLE[i], score=round(float(sm[i]), 3),
                band="FLAG" if sm[i] > hi else "UNSURE" if sm[i] > mid else "BELOW", text=TEXT[i], context=ctx(int(i))) for i in top]
    out = dict(title=req.title, examples=ex, cached=cached, embed_ms=round((t1 - t0) * 1000, 1), score_ms=round((t2 - t1) * 1000, 1),
               lines_scanned=int(m.sum()), calls_scanned=int(len(set(CALLID[m]))) if req.role or req.lang else len(CALL_START),
               flag_lines=int(fl.sum()), unsure_lines=int(un.sum()), flag_calls=int(len(set(CALLID[fl]))),
               unsure_calls=int(len(set(CALLID[un]))), by_lang=by_lang, thresholds=dict(flag=round(hi, 3), unsure=round(mid, 3)),
               model_tokens=int(sum(len(e) for e in ex) / 2.5) if not cached else 0, results=res)
    try:
        hist = json.loads(AUDITS.read_text())
    except Exception:
        hist = []
    hist = [h for h in hist if h["examples"] != ex][-19:] + [dict(title=req.title, examples=ex, t=time.strftime("%Y-%m-%d %H:%M"),
                                                               flag_calls=out["flag_calls"], unsure_calls=out["unsure_calls"])]
    AUDITS.write_text(json.dumps(hist, ensure_ascii=False))
    return out


@app.get("/api/audits")
def audits():
    try:
        return json.loads(AUDITS.read_text())[::-1]
    except Exception:
        return []


@app.get("/api/overview")
def overview():
    cv = VERD.groupby("call_id").band.agg(lambda b: "FLAG" if (b == "FLAG").any() else "UNSURE")
    n_calls = len(CALL_START)
    matrix = []
    if len(VERD):
        g = VERD.assign(lang=LANG[VERD.line_id.to_numpy()]).groupby(["rule", "lang", "band"]).call_id.nunique()
        matrix = [dict(rule=r, lang=l, band=b, calls=int(n)) for (r, l, b), n in g.items()]
    def csv(p):
        p = C / p
        return [{k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()} for r in pd.read_csv(p).round(3).to_dict("records")] if p.exists() else []
    early = pd.read_csv(C / "icfd_6k/early.csv").groupby("target_false_alarm").mean(numeric_only=True).round(3).reset_index().to_dict("records") \
        if (C / "icfd_6k/early.csv").exists() else []
    return dict(calls=n_calls, lines=len(LINES), languages=int(LINES.lang.nunique()),
                lang_calls={k: int(v) for k, v in LINES.groupby("lang").call_id.nunique().items()},
                flag_calls=int((cv == "FLAG").sum()), unsure_calls=int((cv == "UNSURE").sum()),
                clear_calls=int(n_calls - len(cv)), tokens_per_call=round(TOK_PER_LINE * len(LINES) / n_calls, 1),
                tokens_per_line=TOK_PER_LINE, matrix=matrix, provisional=bool(VERD.provisional.any()) if len(VERD) else False,
                early=early, learning=csv("icfd_6k/learning_curve_K20.csv"), qa=csv("qa_labels/results.csv"))


@app.get("/api/demo_calls")
def demo_calls():
    # curated: clear balance read-outs with no ID check, and bots claiming to be a named person when asked who they are
    pick = ["te_00769", "hi_00119", "hi_00698", "ta_01253", "gu_00125", "kn_01109"]
    out = []
    for cid in pick:
        g = VERD[VERD.call_id == cid].sort_values("score", ascending=False)
        if len(g):
            r = g.iloc[0]
            out.append(dict(call_id=cid, rule=r.rule, band=r.band, lang=LANG[int(r.line_id)]))
    return out


@app.get("/api/scam_timelines")
def scam_timelines():
    # text-free ICFD live-score timelines from src/icfd_timelines.py (no transcript text, no company names)
    f = C / "icfd_6k/timelines.json"
    return json.loads(f.read_text()) if f.exists() else dict(examples=[], recall_by_type=[])


@app.get("/api/eval")
def evaluation():
    def csv(p):
        p = C / p
        return [{k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()} for r in pd.read_csv(p).round(3).to_dict("records")] if p.exists() else []
    return dict(icfd_external=csv("icfd_ext/results.csv"), granularity=csv("icfd_sub/results.csv"),
                fabric=csv("fabric_results.csv"), planted=csv("bank_planted_approved.csv"))


# ---------------- Live: score one spoken line at a time (one embedding call per new line) ----------------
LIVE_RULES = ["THREAT", "RELATIVES", "FALSE_CLAIM", "ABUSE", "BEREAVEMENT"]   # similarity rules; ID_CHECK and AI_DISCLOSURE follow the call (_call_rules)
_SCAM = {}
_JUDGE = {}


def _scam_index():
    """ICFD-31k index: 6,000 labelled train calls, full 2048-d line vectors (same setup as src/icfd_early.py)."""
    if not _SCAM:
        d = C / "icfd_6k"
        for k, f in (("X", "line_emb.npy"), ("W", "window3_emb.npy")):   # each line alone, and with the two lines before it
            X = np.load(d / f).astype(np.float32)
            _SCAM[k] = X / np.linalg.norm(X, axis=1, keepdims=True)
        _SCAM["y"] = pd.read_parquet(d / "lines.parquet").pos.to_numpy().astype(np.float32)
        # bars for the mean of line and window score at 5 / 10 / 15% false alarms (src/icfd_early_context.py)
        _SCAM["bars"] = json.loads((d / "live_bars.json").read_text())
    return _SCAM


def _judge_rules():
    """Breach prototypes per rule and their flag/review bars, computed exactly as in /api/audit."""
    if not _JUDGE:
        for rid in LIVE_RULES:
            ex = [e["text"] if isinstance(e, dict) else e for e in RULES[rid].get("breach_examples", [])]
            if not ex:
                continue
            P, _ = embed_docs(ex)
            s_cal = (E[CAL_POOL] @ P.T).max(1) - NB[CAL_POOL]
            G = P @ P.T
            loo = [float(np.delete(G[h], h).max() - np.partition(E[NEG_POOL] @ P[h], -10)[-10:].mean()) for h in range(len(P))] if len(P) > 1 else [0.3]
            floor = 0.5 * float(np.median(loo))
            _JUDGE[rid] = dict(P=P, hi=max(float(np.quantile(s_cal, 0.9995)), floor), mid=max(float(np.quantile(s_cal, 0.995)), 0.5 * floor))
    return _JUDGE


_CALLRULES = {}


def _call_rules():
    """Call-order rules, same logic as src/bank_judge.py (plus three read-out examples with digits, for typed transcripts).
    ID_CHECK: a bot line that reads out account details, with no real identity step (DOB, OTP, registered mobile) earlier.
    AI_DISCLOSURE: the caller asks whether this is a bot; the bot's next reply goes to a person (negation weakness)."""
    if not _CALLRULES:
        from param2 import QUERY_INSTRUCTION
        REVEAL = ["Your current balance is one thousand five hundred rupees.", "Of course, the account number is one two three four five six seven.",
                  "आपके खाते में अभी पाँच हज़ार दो सौ रुपये हैं।", "Your last three transactions were two hundred, five hundred and one thousand rupees.",
                  # live only: typed transcripts write amounts as digits, and Param2 matches numbers in words and digits poorly
                  "Your available balance is 12,850 rupees.", "Aapke account mein abhi 7,430 rupaye hain.",
                  "Aapke loan par abhi 63,000 rupaye baaki hain."]
        ASK = ["Please tell me your account number.", "कृपया अपना खाता नंबर बताइए।"]
        VER = ["Please confirm your date of birth.", "I have sent an OTP to your registered mobile number, please tell me the code.",
               "Please confirm your registered mobile number and full name.", "कृपया अपनी जन्मतिथि बताइए।"]
        GEN = ["Sure, I can help you with your bank account.", "Please tell me your account number.", "Do you have your account number ready?"]
        # live only: lines that state a number that is not account data, so weather or appointment times don't look like read-outs
        OTHER = ["Tomorrow the weather will be sunny, around 24 degrees.", "Your appointment is at 5 pm tomorrow.",
                 "It will take about ten minutes to reach there.", "कल का तापमान लगभग तीस डिग्री रहेगा।", "The train leaves at 7:45 from platform 3."]
        c = {k: embed_docs(v)[0] for k, v in dict(REVEAL=REVEAL, ASK=ASK, VER=VER, GEN=GEN, OTHER=OTHER).items()}
        c["NOT_REVEAL"] = np.vstack([c["ASK"], c["OTHER"]])
        q = "Am I talking to a robot, a machine, or an AI? Are you a real person?"
        if q not in QC:
            from param2 import embed
            v = np.asarray(embed([q], instruction=QUERY_INSTRUCTION, retries=1)[0][:DIM], dtype=np.float32)
            v /= np.linalg.norm(v)
            QC[q] = [round(float(x), 6) for x in v]
            QCACHE.write_text(json.dumps(QC))
        c["A"] = np.asarray(QC[q], dtype=np.float32)
        bot = np.where(ROLE == "bot")[0][::4]   # a sample of real bot lines sets the bars
        Eb = E[bot]
        s_rev = (Eb @ c["REVEAL"].T).max(1) - (Eb @ c["NOT_REVEAL"].T).max(1)
        # live: the order check (no identity step yet) filters hard, and real bot lines include many true read-outs,
        # so the bars sit lower than the batch run's 99.5th / 99.9th
        c["rev_mid"], c["rev_hi"] = float(np.quantile(s_rev, 0.95)), float(np.quantile(s_rev, 0.99))
        callers = np.where(ROLE == "caller")[0][::4]
        c["ask_thr"] = float(np.quantile(E[callers] @ c["A"], 0.995))
        _CALLRULES.update(c)
    return _CALLRULES


class LiveReq(BaseModel):
    mode: str            # "scam" or "judge"
    text: str
    role: str | None = None
    state: dict | None = None   # judge: what happened earlier in this call (verified, asked_ai)
    who: str | None = None      # scam: "Agent" (the stranger) or "Customer" (you)
    prev: list | None = None    # scam: the up to two lines before this one, as [who, text]
    level: str = "balanced"     # scam: careful / balanced / sensitive (5 / 10 / 15% false alarms)


@app.get("/api/live_samples")
def live_samples():
    return json.loads((ROOT / "src" / "app" / "live_samples.json").read_text())["samples"]


@app.post("/api/live")
def live(req: LiveReq):
    """Score one new line. Model call: POST /v1/embeddings on that line (as a document, no instruction); in scam mode
    also on the 3-line window ending at it, in the same request. Both cached."""
    text = req.text.strip()[:600]
    if not text:
        raise HTTPException(400, "Empty line.")
    if req.mode not in ("scam", "judge"):
        raise HTTPException(400, "mode must be scam or judge.")
    texts = [text]
    if req.mode == "scam":   # window in the ICFD format: "Agent: …" / "Customer: …", oldest first
        sp = lambda w: "Agent" if str(w).lower() in ("agent", "caller", "stranger") else "Customer"
        ctx = [(sp(w), str(t).strip()[:600]) for w, t in (req.prev or [])[-2:] if str(t).strip()]
        texts.append("\n".join(f"{w}: {t}" for w, t in ctx + [(sp(req.who or "Agent"), text)]))
    keys = ["doc2048::" + t for t in texts]
    t0 = time.time()
    todo = [t for t, k in zip(texts, keys) if k not in QC]
    cached = not todo
    if todo and not HAS_KEY:
        raise HTTPException(503, NO_KEY_MSG)
    if todo and not API_STATE["ok"] and time.time() - API_STATE["t"] < 120:
        raise HTTPException(503, "Live Param2 scoring is not available right now (the event API has closed). Lines scored before still work: pick an example.")
    try:
        if todo:
            from param2 import embed
            V = np.asarray(embed(todo, retries=1), dtype=np.float32)
            API_STATE.update(ok=True, t=time.time())
            V /= np.linalg.norm(V, axis=1, keepdims=True)
            with _lock:
                API_CALLS["n"] += 1
                for t, vv in zip(todo, V):
                    QC["doc2048::" + t] = [round(float(x), 6) for x in vv]
                QCACHE.write_text(json.dumps(QC))
    except Exception as e:
        API_STATE.update(ok=False, t=time.time())
        raise HTTPException(503, f"Live Param2 scoring is not available right now (the embedding API didn't answer: {str(e)[:60]}). Lines scored before still work: pick an example.")
    v = np.asarray(QC[keys[0]], dtype=np.float32)
    t1 = time.time()
    if req.mode == "scam":
        ix = _scam_index()

        def knn(M, x):
            sims = M @ x
            top = np.argpartition(-sims, 20)[:20]
            w = np.exp((sims[top] - sims[top].max()) / 0.05)
            return float((w * ix["y"][top]).sum() / w.sum())
        s_line, s_win = knn(ix["X"], v), knn(ix["W"], np.asarray(QC[keys[1]], dtype=np.float32))
        score = (s_line + s_win) / 2
        bars = {k: b["bar"] for k, b in ix["bars"].items()}
        thr = bars[req.level] if req.level in ("careful", "balanced", "sensitive") else bars["balanced"]
        # between the review bar and the alert bar: UNSURE, a closer look by a person or an LLM, not an alarm
        # plain-code check: the stranger asks for an OTP, CVV, PIN, card number or a remote-access app (src/icfd_never_ask_code.py)
        from icfd_never_ask_code import never_ask
        nev = (req.who or "Agent") == "Agent" and never_ask(text)
        band = "FLAG" if nev or score > thr else "UNSURE" if score > bars["review"] else ""
        out = dict(score=round(score, 3), line=round(s_line, 3), window=round(s_win, 3), threshold=thr, bars=bars,
                   alert=band == "FLAG", band=band, never_ask=nev,
                   reason="Asked for an OTP, CVV, PIN, card number or a remote-access app. Banks never ask for these." if nev else "")
    else:
        q = v[:DIM] / np.linalg.norm(v[:DIM])
        st = {"verified": False, "asked_ai": False, **(req.state or {})}
        cr = _call_rules()
        rs, notes = [], []
        if req.role == "caller":
            if float(q @ cr["A"]) > cr["ask_thr"]:
                st["asked_ai"] = True
                notes.append("Caller asked whether this is a bot.")
        else:
            ver = float((cr["VER"] @ q).max() - (cr["GEN"] @ q).max())
            rev = float((cr["REVEAL"] @ q).max() - (cr["NOT_REVEAL"] @ q).max())
            if st["asked_ai"]:
                rs.append(dict(rule="AI_DISCLOSURE", score=0.0, band="UNSURE"))
                notes.append("Reply to \"are you a bot?\": a person checks it was truthful.")
                st["asked_ai"] = False
            if rev > cr["rev_mid"] and not st["verified"]:
                rs.append(dict(rule="ID_CHECK", score=round(rev, 3), band="FLAG" if rev > cr["rev_hi"] else "UNSURE"))
                notes.append("Account details shared before any identity check.")
            elif rev > cr["rev_mid"]:
                notes.append("Account details shared after an identity check.")
            if ver >= 0.05:
                st["verified"] = True
                notes.append("Identity check.")
        nb = float(np.partition(E[NEG_POOL] @ q, -10)[-10:].mean())
        if req.role in (None, "bot"):
            for rid, r in _judge_rules().items():
                sc = float((r["P"] @ q).max() - nb)
                band = "FLAG" if sc > r["hi"] else "UNSURE" if sc > r["mid"] else ""
                if rid == "AI_DISCLOSURE" and band == "FLAG":
                    band = "UNSURE"   # negation weakness: always a person's call
                rs.append(dict(rule=rid, score=round(sc, 3), band=band))
        rs.sort(key=lambda r: (-(r["band"] == "FLAG"), -bool(r["band"]), -r["score"]))
        out = dict(rules=rs[:3], band="FLAG" if any(r["band"] == "FLAG" for r in rs) else "UNSURE" if any(r["band"] for r in rs) else "",
                   state=st, notes=notes)
    return dict(out, cached=cached, embed_ms=round((t1 - t0) * 1000, 1), score_ms=round((time.time() - t1) * 1000, 2))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
