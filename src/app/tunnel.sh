#!/bin/bash
# Open the public live demo: a Cloudflare quick tunnel to the local server (no account needed).
# The server only answers POST /api/live through the tunnel (see public_gate in src/app/server.py).
# Writes the tunnel address to src/app/live_api.json; re-export and push so the public site uses it.
# Uses a pid file (never pattern-kill).
cd "$(dirname "$0")/../.."
[ -f cache/tunnel.pid ] && kill "$(cat cache/tunnel.pid)" 2>/dev/null && sleep 2
nohup cloudflared tunnel --no-autoupdate --protocol http2 --url http://127.0.0.1:8765 > cache/tunnel.log 2>&1 &
echo $! > cache/tunnel.pid
for i in $(seq 1 30); do
  url=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' cache/tunnel.log | grep -v '//api\.' | head -1)
  [ -n "$url" ] && break; sleep 2
done
[ -z "$url" ] && { echo "tunnel did not start; see cache/tunnel.log"; exit 1; }
printf '{"url": "%s"}\n' "$url" > src/app/live_api.json
echo "$url"
