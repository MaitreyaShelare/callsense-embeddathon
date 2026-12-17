# Guide for AI agents

CallSense judges phone-call transcripts with **Param 2 Embedding as the only AI model**. Read [README.md](README.md)
first; this page is the short map and the rules you must not break.

## Rules (breaking one can disqualify the project)

- The product may call only `POST /v1/embeddings` on Param 2 Embedding, through `src/param2.py`. Never add an LLM,
  another embedding model, a re-ranker, speech-to-text or translation. Never call `/v1/rerank` or `/v1/score`.
- Every model call must be listed in the README table "Every model call the product makes". Add a row if you add one.
- The key lives only in `.env` (`PARAM2_API_KEY`, `PARAM2_API_BASE`). Never print, log or commit it.
- Labels come from datasets or people, never from an LLM. Team-written lines are marked `source: team-written`.
- ICFD-31k: publish aggregates only, never transcript text or real company names.
- Do not present synthetic call data as real customer data.

## Map

| Path | What |
|---|---|
| `src/param2.py` | The only model client; logs every request (no text, no key) to `cache/model_calls.log` |
| `src/build_lines.py`, `src/embed_all.py` | Split calls into lines, embed each line once into `cache/` |
| `src/bank_judge.py`, `rules/bank_rules.json` | Rule library and the batch judge over all calls |
| `src/icfd_*.py`, `src/judge_eval.py`, `src/qa_labels_eval.py`, `src/fabric_eval.py`, `src/eval_search_keyword.py` | Experiments; each docstring says what it measures and where it writes |
| `src/build_evaluation.py` | Copies results from `cache/` into `evaluation/` |
| `src/app/server.py`, `src/app/static/index.html` | Dashboard (FastAPI, one HTML page) |
| `src/app/export_static.py` | Builds the public demo in `site/` from the running server (no model calls) |
| `evaluation/` | Test queries, outputs and results; `files.csv` names the script behind each file |
| `docs/FINDINGS.md`, `docs/RUNNING.md` | Detailed results; live demo, tunnel and scripts |

`cache/` and `datasets/` are not in the repo (large, and some licences forbid redistribution). Regenerate them with
the commands in the README.

## Common tasks

- Run the dashboard: `python src/app/server.py` (or `src/app/restart.sh`, which uses a pid file), then open http://localhost:8765.
- Update the public demo: with the server running, `python src/app/export_static.py`, then commit `site/`; pushing
  deploys it (`.github/workflows/deploy.yml`).
- Refresh `evaluation/`: `python src/build_evaluation.py`.
- Never stop processes by pattern (`pkill -f`); use the pid files in `cache/`.
