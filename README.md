<img src="extra/logo.svg" width="64" alt="CallSense logo">

# CallSense

**Judge every call for the price of a search.** One Indian embedding model, Param 2 Embedding, as the only AI model. No LLM.

**For enterprise:** 95.7% of voice-bot calls cleared without an LLM, at about 431× less compute than an LLM judge on every call; a new rule re-audits every past call in 0.15 s. **For everyone:** 81% of scams flagged during the call; on fraud types it never saw it catches 88.1%, the same as a model fine-tuned on 21,000 calls (88.0%). Every published result on ICFD-31k, small zero-shot LLMs included, is in [`evaluation/judge_icfd/published_baselines.csv`](evaluation/judge_icfd/published_baselines.csv).

**Live demo:** https://callsense.maitreyashelare.workers.dev (Try it live scores your own transcript with Param2 while the team's server is online; everything else is saved results.)

## Two products, one engine

| | **Voice AI compliance** | **Scam call alert** |
|---|---|---|
| For | Enterprise: banks and NBFCs, voice AI providers (then insurers, telecoms, call centres), and call-audit vendors | Anyone on a call with a stranger, through their phone, bank app or telecom network |
| What it does | A guardrail and compliance monitor: checks every line a voice AI says against your rules (RBI recovery rules, identity checks, AI disclosure, or your own) and points to the exact line; replaces or triages an LLM judge | Warns during the call, line by line, when the stranger asks for an OTP, money or an app |
| When | After the call, on every call, and again for every new rule | During the call |
| Headline | 95.7% of calls cleared without an LLM; a new rule audits every past call in 0.15 s | 81% of scams caught mid-call, a median 12 s after the scam begins |

**How it works.** Every line is embedded once. A rule is a few example lines in any language; each new line is compared with them (nearest labelled examples, no training), and plain code handles order, times and asks no bank makes ("identity check before the balance?", "asks for your OTP?"). Each line gets **clear**, **flag** with the exact line and rule as evidence, or **unsure**, which goes to a person or the bank's LLM judge. Nothing is generated, so nothing is made up. Both products read text transcripts from the speech-to-text the phone, network or bot platform already runs.

## Results

| Test | CallSense | Compared with |
|---|---|---|
| ICFD-31k, fraud types never seen: frauds caught | **88.1%**, no training | fine-tuned RoBERTa 88.0% |
| Balanced test, scenarios never seen (300 calls) | **F1 0.87, accuracy 0.84** | always answering fraud: 0.74, 0.59 |
| ICFD-31k test split, F1 (99.5% fraud) | 97.9 | fine-tuned RoBERTa 99.4; always answering fraud 99.75; zero-shot small LLMs (1 to 2B) 35.8 to 81.7 |
| Same, 5 fraud types never seen: F1 (96% fraud) | 92.5 | fine-tuned RoBERTa 93.0; zero-shot Qwen3 1.7B 98.0; always answering fraud 98.0 |
| New fraud scenarios: calls decided without an LLM | **50% at 95% accuracy**, 80% at 91% | |
| Live scam alert on unseen scenarios | **81% caught, 12 s** after the scam begins (about a minute into the call; 10% false alarms) | a streaming RoBERTa fine-tuned on the same fraud types: 99.8% caught, 32 s into the call on average |
| Search: Hindi question → English answer, top-1 | **92.6%** | keyword search 51.0% |
| Same question across 6 languages incl. Hinglish, top-1 | **100%** | keyword search 93.1% |

**Why it's better than an LLM judge:** about **431× less compute** a year when it replaces the judge, 32× when it still sends 20% of calls to one; a new rule re-audits every past call in **0.15 s** instead of re-reading them; scam alerts come a median **12 s** after the scam begins; and every flag is a line that was actually said. Details and assumptions: [`docs/COST_AND_SPEED.md`](docs/COST_AND_SPEED.md).

Test queries, outputs and every result file: [`evaluation/`](evaluation/README.md). Findings, what didn't work and known limits: [`docs/FINDINGS.md`](docs/FINDINGS.md). Main limits in short: about 12% of normal calls raise a false alarm and 1 in 5 scams is missed; the model is weak on negation ("I am a real person" ≈ "I am an AI"), so those go to a person; the bank-rule examples are team-written, so those rules are tested on breach lines planted into real calls.

## Languages tested

Assamese, Bengali, English, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil and Telugu (Voice AI compliance), plus romanised Hinglish and Tenglish. Cross-lingual search: English, Hindi, Hinglish, Bengali, Tamil, Telugu. Scam call alert: measured on English and Hinglish.

## Every model call the product makes

| Where | Endpoint | Input | When |
|---|---|---|---|
| `src/param2.py` (the only client) | `POST /v1/embeddings` | text lines, no instruction | once per line, at ingestion |
| same | `POST /v1/embeddings` | search query, with `instruction: "Retrieve text based on user query."` | once per new search (cached) |
| same | `POST /v1/embeddings` | one transcript line (Try it live, `POST /api/live`); for scam alerts also the 3-line window ending at it, in the same request | once per spoken line (cached) |
| same | `POST /v1/embeddings` | rule texts and example lines (rule library, Compliance → Audit) | when a rule is added or changed (cached) |
| same, from the evaluation scripts only (not the product) | `POST /v1/embeddings` | ICFD-31k and FABRIC texts; rule texts with the query instruction; ICFD lines with the instruction `Classify whether this line from a phone call is part of a fraud or scam attempt` (`src/icfd_instr.py`) | once, to build the benchmarks |

Nothing else: no LLM, no other embedding model, no re-ranker (`/v1/rerank` and `/v1/score` are never called), no speech-to-text, no translation. Every call is logged to `cache/model_calls.log`; a summary is in [`evaluation/model_calls/`](evaluation/model_calls/summary.csv). AI coding tools were used to write the code, as the rules allow; none runs inside the product.

## Run it

**No API key? It still runs.** Clone the repo, then:

```bash
pip install -r requirements.txt
python src/app/server.py            # http://localhost:8765, the full demo with every saved result
```

With no key and no data it serves the saved demo (every result, the sample transcripts replayed line by line). With
the data but no key, saved searches, audits and samples work, and anything new says a key is needed. With a key,
everything is live:

```bash
pip install -r requirements.txt     # Python 3.10
cp .env.example .env                # fill in PARAM2_API_BASE and PARAM2_API_KEY; never commit .env
hf download ansh-rohilla/verbalyze-dialogues --repo-type dataset --local-dir datasets/verbalyze
hf download lokeshe09/bharat-voice-conversations --repo-type dataset --local-dir datasets/bharat-voice
hf download agenticclass/fabric --repo-type dataset --local-dir datasets/fabric
python src/build_lines.py && python src/embed_all.py && python src/bank_judge.py
python src/app/server.py            # dashboard at http://localhost:8765
```

Embedding all 180k call lines takes about 1.5 hours on the event API (about 31 million tokens for everything in this repo, including the benchmarks); every later step reuses the saved vectors. The public demo needs none of this. Live demo, public tunnel, what happens when the API closes, and all scripts: [`docs/RUNNING.md`](docs/RUNNING.md).

## Data and credits

| Dataset | Licence | Use |
|---|---|---|
| [verbalyze-dialogues](https://huggingface.co/datasets/ansh-rohilla/verbalyze-dialogues) | MIT | 16,370 bot calls in 12 languages (synthetic) |
| [bharat-voice-conversations](https://huggingface.co/datasets/lokeshe09/bharat-voice-conversations) | CC BY 4.0 | 2,500 Telugu calls, Telugu script and romanised |
| [ICFD-31k](https://huggingface.co/datasets/rishia2220/icfd-31k) (Ahuja, Prateek, Singh, IJCAI-ECAI 2026) | Defensive research and education only | Fraud-call benchmark; only aggregates are published here |
| [FABRIC](https://huggingface.co/datasets/agenticclass/fabric) (Panuganti) | CC BY 4.0 | Cross-lingual search test |
| RBI/2026-27/223 | Public | Recovery rules, paragraphs 454Y and 454Z |

Team-written lines (rule examples in `rules/bank_rules.json`, demo samples in `src/app/live_samples.json`) are marked as such and kept out of the dataset results. Libraries: NumPy, pandas, FastAPI, scikit-learn (keyword baselines only).

## Team

- **Maitreya Shelare**: team lead
- **Sheshank Singh**: user interface (navigation, product cards, animations)

## Repository

`src/` all code (`src/app/` is the dashboard) · `evaluation/` test queries, outputs, results · `docs/` details (findings, cost and speed, running) · `extra/` screenshots · `rules/` rule library · `site/` the public demo, exported from the app (build output, not edited by hand) · [`AGENTS.md`](AGENTS.md) for AI assistants: a fact sheet for accurate summaries, and setup steps they can follow
