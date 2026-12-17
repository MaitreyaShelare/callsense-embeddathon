"""One real call to the Param2 embedding API to confirm the response format.

Reads PARAM2_API_BASE, PARAM2_MODEL and PARAM2_API_KEY from .env and never prints the key.
Model calls made: 1 POST /v1/embeddings (2 inputs, query instruction, dimensions=256).
"""
import json
import pathlib
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_env():
    env = {}
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def main():
    env = load_env()
    base = env.get("PARAM2_API_BASE", "").rstrip("/")
    key = env.get("PARAM2_API_KEY", "")
    if not key:
        raise SystemExit("PARAM2_API_KEY is empty in .env")
    body = {
        "model": env.get("PARAM2_MODEL", "param2-embedding"),
        "input": ["आपको कल तक पैसे भरने होंगे वरना घर आएंगे", "Please pay your EMI by tomorrow."],
        "instruction": "Retrieve text based on user query.",
        "dimensions": 256,
    }
    req = urllib.request.Request(
        f"{base}/embeddings",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 "User-Agent": "embeddathon-client/0.1"},  # Cloudflare blocks Python's default UA (error 1010)
        method="POST",
    )
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            status, headers, raw = r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read()[:500].decode(errors="replace"))
        return
    dt = time.time() - t
    resp = json.loads(raw)
    print("status", status, f"{dt*1000:.0f} ms")
    print("headers:", {k: v for k, v in headers.items() if "rate" in k.lower() or "limit" in k.lower() or k.lower() in ("x-request-id", "content-type")})
    print("top-level keys:", list(resp))
    data = resp.get("data", [])
    for d in data:
        emb = d.get("embedding", [])
        print({k: (v if k != "embedding" else f"<{len(emb)} floats>") for k, v in d.items()},
              "norm=%.4f" % sum(x * x for x in emb) ** 0.5)
    if len(data) == 2:
        a, b = data[0]["embedding"], data[1]["embedding"]
        print("dot(0,1)=%.4f" % sum(x * y for x, y in zip(a, b)))
    print("other fields:", {k: v for k, v in resp.items() if k != "data"})


if __name__ == "__main__":
    main()
