"""Thin client for the event Param2 embedding API. The only model call in the product.

Every call goes through `embed()`, and each request is appended to cache/model_calls.log
(time, number of inputs, instruction, dimensions, tokens) so the README can list them all.
The key comes from .env (or the environment) and is never printed or logged. Without a key, embed() raises a
clear error and everything that was already embedded (cache/) keeps working.
"""
import json
import os
import pathlib
import threading
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
QUERY_INSTRUCTION = "Retrieve text based on user query."
_LOG = ROOT / "cache" / "model_calls.log"
_lock = threading.Lock()


def _env():
    env = {}
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    for k in ("PARAM2_API_BASE", "PARAM2_API_KEY", "PARAM2_MODEL"):   # the environment overrides .env
        if k in os.environ:
            env[k] = os.environ[k]
    return env


_E = _env()
_URL = _E.get("PARAM2_API_BASE", "").rstrip("/") + "/embeddings"   # set PARAM2_API_BASE in .env (event endpoint)
_MODEL = _E.get("PARAM2_MODEL", "param2-embedding")
_KEY = _E.get("PARAM2_API_KEY", "")
HAS_KEY = bool(_KEY and _E.get("PARAM2_API_BASE"))
NO_KEY_MSG = ("No Param2 API key in this copy (set PARAM2_API_KEY and PARAM2_API_BASE in .env), so only saved results work. "
              "Pick an example or a saved search.")


def embed(texts, instruction=None, dimensions=None, retries=5):
    """Return a list of embeddings (lists of float), one per text, in order."""
    if not HAS_KEY:
        raise RuntimeError(NO_KEY_MSG)
    body = {"model": _MODEL, "input": list(texts)}
    if instruction:
        body["instruction"] = instruction
    if dimensions:
        body["dimensions"] = dimensions
    data = json.dumps(body).encode()
    for attempt in range(retries):
        req = urllib.request.Request(_URL, data=data, method="POST", headers={
            "Authorization": f"Bearer {_KEY}", "Content-Type": "application/json",
            "User-Agent": "embeddathon-client/0.1"})  # Cloudflare blocks Python's default UA
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                resp = json.loads(r.read())
            break
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}") from None
        except (urllib.error.URLError, TimeoutError):
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise
    out = sorted(resp["data"], key=lambda d: d["index"])
    with _lock:
        _LOG.parent.mkdir(exist_ok=True)
        with _LOG.open("a") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "endpoint": "/v1/embeddings",
                                "n": len(texts), "instruction": instruction, "dimensions": dimensions,
                                "tokens": resp.get("usage", {}).get("prompt_tokens")}) + "\n")
    return [d["embedding"] for d in out]
