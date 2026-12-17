# Running CallSense

Quick start is in the [README](../README.md#run-it). This page covers the live demo and the scripts.

## Without an API key

`python src/app/server.py` checks what it has. No embedded data in `cache/` (a fresh clone): it serves the saved demo
in `site/`. Data but no `PARAM2_API_KEY`: the full app runs on saved vectors and cached queries, and a new search,
audit or live line returns "No Param2 API key in this copy…" instead of an error. `src/param2.py` reads the key from
`.env` or the environment and refuses to call the API without one. Set `CALLSENSE_PORT` to use another port.

## Try it live

**Try it live** (both products): paste a transcript or pick a sample; each line is embedded as it arrives (about 0.15 to 0.3 s per line on the event API) and scored. Scam alerts score the line alone and with the two lines before it, take the mean, and compare it with the chosen alert level and the unsure bar (`cache/icfd_6k/live_bars.json`, from `src/icfd_early_context.py`). The live judge remembers the call so far: a bot line that reads out a balance, account number or transactions is flagged if no identity step (date of birth, OTP, registered mobile) came earlier, and the bot's reply to "are you a bot?" goes to a person (same logic as `src/bank_judge.py`, with three extra read-out examples that write amounts as digits and five lines that state other numbers (weather, times) as counter-examples; in a live call the order check filters hard, and real bot lines include many true read-outs, so the read-out bars sit at the 95th (review) / 99th (flag) percentile of real bot lines instead of 99.5th / 99.9th). Known limit: a plain balance line usually reaches review rather than flag, because Param2 scores near-identical banking sentences at only about 0.8 cosine. The samples in `src/app/live_samples.json` were written by the team for the demo and are not used in any evaluation. Dashboard: Overview; **Compliance** (About, Review, Audit with the rule library, Search, Demo with 8 bot calls, Results with cost, Try live); **Scam alert** (About, Demo with 14 example calls replayed from saved scores, Results with the benchmark call replays, Try live). The scam replays show real scores and times from `src/icfd_timelines.py`, without transcript text (ICFD licence).

Restart the server safely with `src/app/restart.sh` (uses a pid file).

## Public live demo

`src/app/tunnel.sh` opens a Cloudflare quick tunnel to the local server and writes its address to `src/app/live_api.json`; re-export and push so the public page uses it. Through the tunnel the server answers only `POST /api/live` (one line, at most 600 characters) and `GET /api/ping`, with a limit of 60 lines a minute per visitor and 400 a minute overall; search, audits and data stay local. The API key never leaves the server. If the tunnel is down, the public page says so and the samples replay their saved scores.

## When the event API is closed

Live scoring stays built in. Lines scored before keep working from the cache, new lines get a clear message, and the page offers the examples, which replay their saved Param2 scores. If access comes back with the same key, scoring resumes by itself (the server retries every 2 minutes). With a new key or endpoint, put `PARAM2_API_KEY` (and `PARAM2_API_BASE`, if it changed) in `.env` and run `src/app/restart.sh`. If the tunnel was restarted, run `src/app/tunnel.sh`, re-export and push.

## ICFD-31k and the static demo

ICFD-31k (scam alert) is gated on Hugging Face (defensive research only); after accepting its terms, the `src/icfd_*.py` scripts build `cache/icfd_6k/`. Without the API key, the public demo (`site/`, built by `src/app/export_static.py`) still shows every saved result.

## Scripts

Pipeline: `src/build_lines.py` → `src/embed_all.py` → `src/bank_judge.py`. Experiments: `src/icfd_early.py`, `src/icfd_early_context.py`, `src/icfd_advance_fee.py`, `src/icfd_timelines.py`, `src/qa_labels_eval.py`, `src/icfd_granularity.py`, `src/judge_eval.py`, `src/icfd_external.py`, `src/fabric_eval.py`, `src/bank_planted.py`. Evaluation: `src/eval_search_keyword.py`, `src/build_evaluation.py`, `src/icfd_never_ask_code.py`, `src/live_amounts_probe.py`.
