# CallSense

**Live demo:** https://callsense.maitreyashelare.workers.dev. **Try it live** scores transcripts you type, line by line, with Param2 while the team's server is online. Everything else on the public site is precomputed; live search and new rule audits run in the full app (see *Run it*).

**Judge every call for the price of a search.** CallSense checks bank voice-bot calls for rule breaches in 12 Indian languages and Hinglish, using **Param 2 Embedding as the only AI model**. It points at the exact line and rule, and sends only the unclear calls to a person or to the bank's existing LLM judge.

## The pitch

**One Indian embedding model, two jobs.** Banks audit every voice-bot call against RBI rules in a fraction of a second. Anyone on a call gets a scam warning while the stranger is still talking. Both are faster and cheaper than an LLM judge, and every verdict points to a line that was actually said: nothing is generated, so there is nothing to make up.

- **Instant.** A new rule audits every past call in about 0.15 s. A scam is flagged a median 11 s after it begins.
- **Cheap.** About 525 embedding tokens per call, paid once. A new rule costs one matrix multiply, not another LLM pass over every call.
- **Grounded.** Each flag names the rule and highlights the exact line.
- **Careful.** Calls the judge isn't sure about go to a person (or the bank's existing LLM judge), not to a guess. The judge can still be wrong: on normal calls about 12% raise a false alarm, and about 1 in 5 scams is missed, mostly subtle ones.

**Where it stands today.** The voice-bot judge is tested in 12 Indian languages and Hinglish. The scam alert is proven on English and Hinglish calls (the languages ICFD-31k covers). Cross-language tests (FABRIC, 93 to 100%) suggest it carries over to other Indian languages, which is the next thing to measure. Both products read text transcripts, so they plug in after the speech-to-text that the phone, the network or the bot platform already runs.

## Two products, one engine

| | **Voice-bot judge** | **Scam call alert** |
|---|---|---|
| Who uses it | A bank's compliance team, or a call-audit vendor | A person on a call with a stranger (through their phone, bank app or telecom network) |
| What is on the call | The bank's own voice bot and a customer | Two people: a possible scammer and the person being called |
| When it runs | After the call, on every call, and again for every new rule | During the call, one line at a time |
| What it gives | The exact line and RBI rule that may be broken; CLEAR / FLAG / UNSURE | A warning while the call is still on |
| Data used here | verbalyze-dialogues, bharat-voice (12 languages) | ICFD-31k (English and Hinglish) |
| Headline | 95.7% of calls cleared without an LLM; a new rule audits every past call in 0.15 s | 79% of scams caught mid-call, a median 11 s after the scam begins |

Both run the same judge: each line is compared with a few labelled example lines (kNN), and plain code handles order, times and counts. Both read text transcripts. Speech-to-text comes from the phone, the network or the bot platform, and is not part of CallSense.

> Draft, 17 Dec 2026, 03:00. Numbers marked *provisional* use breach examples that the team has not yet approved.

## The problem

Banks and NBFCs run voice bots for loan reminders, collections and KYC in many Indian languages. Compliance teams must show that these calls follow the RBI's recovery rules (RBI/2026-27/223, paragraphs 454Y and 454Z) and AI-disclosure guidance. Today the usual tool is an **LLM as a judge**: an LLM reads every call against the rules. That costs money on every call and again on every new rule, so most teams check only a sample.

## What CallSense does

1. **Embeds every line once** with Param 2 Embedding (180k lines, 18,869 calls, 12 languages).
2. **Judges each rule from a few examples.** A rule is a plain-language description plus 2 to 4 breach and clean example lines. Each line is compared with them, and plain code handles order, times and counts (for example, "was there an identity check before the balance was read out?"). No training and no re-reading of calls are needed.
3. **Gives three bands.** CLEAR (no LLM needed), FLAG (exact line plus rule as evidence), and UNSURE (send to a person or the bank's LLM judge).
4. **Lets an officer search by meaning** in any language or script. "aap robot ho ya insaan?" finds a Telugu caller asking "you're a voice assistant, right?". Results come with the speaker and the surrounding lines, beside a plain keyword search for comparison.

## Results

Full test queries, outputs and results, including search against keyword search: [`evaluation/`](evaluation/README.md).

### Can embeddings replace the LLM judge? (ICFD-31k, a published fraud-call benchmark)

| Judge | Training | ICFD test split F1 |
|---|---|---|
| Gemma-2, zero-shot LLM judge (published) | none | 35.8 |
| RoBERTa, fine-tuned (published) | 21k calls | 99.6 |
| **CallSense, embedding kNN** | **none** (6,000 labelled calls as examples) | **97.9** |
| **CallSense on 5 fraud types it never saw** (cross-domain split) | none | **92.5** (recall 0.88) |

On a harder, balanced test where the fraud *scenarios* are new (6,000 train calls, scenario held out, 3 folds):

| Target accuracy | Calls decided without an LLM | Accuracy on those calls | Frauds missed |
|---|---|---|---|
| 90% | 80% | 91% | 5% |
| 95% | 50% | 95% | 3% |
| 98% | 31% | 98% | 1% |

### Beyond ICFD: everyday call-QA questions (bharat-voice, verbalyze)

The labels are the datasets' own; we didn't produce them. The judge is the same no-training kNN. The comparison is a plain keyword (character n-gram) kNN. Scores are macro-F1, because the classes are skewed. Source: `src/qa_labels_eval.py`.

| Question | Dataset | Test | Param 2 | Keyword |
|---|---|---|---|---|
| Was the caller handed to a human? (last 3 lines) | bharat-voice | random | **0.92** | 0.82* |
| same | bharat-voice | Telugu script → romanised | **0.84** | 0.61* |
| Conversation style (8 kinds) | verbalyze | language never seen | **0.73** | 0.38 |
| Did the bot reply in the wrong language? | verbalyze | language never seen | **0.86** | 0.63 |
| Conversation style | verbalyze | random | 0.78 | **0.87** |
| How did the call end? (5 outcomes) | bharat-voice | random | 0.45 | — |
| Was the caller upset? | bharat-voice | random | 0.68 | 0.71 |

\*Keyword scores here use the whole call.

**Replaceability depends on the question.**
- Questions answered by a specific line or the end of the call work. For "handed to a human", 99% of calls are decided at 98% accuracy.
- Whole-call judgements (outcome, emotion) still need a person or an LLM.
- Within one language, plain keywords are as good as embeddings on this templated synthetic text. Param 2 pulls ahead when the language or script changes, which is the normal case in India.

### What was too costly before, and is cheap now

- **Audit every past call against a new rule in about 0.15 s.** A new RBI circular or internal rule is described with 2 to 4 example lines in any language. CallSense embeds those few lines (one model call) and scores all 180k stored lines with one matrix multiply. An LLM judge has to re-read every call for every rule change. *Example:* three English, Hindi and Hinglish lines for "caller asks for a human" find Assamese, Telugu, Hindi, Kannada and Malayalam callers asking for a person.
- **Warn people during a scam call (Scam call alert).** Each spoken line costs one ~55-token embedding plus a dot product. On ICFD fraud scenarios the judge never saw (`src/icfd_early.py`, scored causally, 3 folds), **79% of frauds raise an alert mid-call at a 12% false-alarm rate, a median 11 s after the fraud begins** (59 s into a 112 s call). At 6% false alarms, 60% are caught, 19 s after onset. The published fine-tuned RoBERTa streaming model detects at a median of about 30 s.
- **Check every call, not a sample.** About 525 embedding tokens per call, paid once. The dashboard's cost page compares tokens and compute with an LLM judge, using assumptions you can edit.

### Which unit of text should an embedding judge read?

On fraud scenarios it never saw, **judging single lines beats judging whole calls by 16 F1 points** (0.83 against 0.67): one bad line is averaged away in a whole-call vector. Adding context (an exchange or a 3-turn window) helps on familiar scenarios and slightly hurts on new ones. Combining line, exchange and window scores gives the best result (AUC 0.927). Speaker labels and agent-only lines don't help.

### Other findings

- **Context for live scam alerts** (`src/icfd_early_context.py`): scoring each line together with the two before it (a 3-line window) is worse on its own (71% of scams caught at 10% false alarms, against 79% for single lines), because it also smears the scam signal into innocent turns. **The mean of the line score and the window score is best: 81% caught, 12 s after onset; 67% against 60% at 5% false alarms.** Try it live uses this mean, with three alert levels (Careful / Balanced / Sensitive = 5 / 10 / 15% false alarms on held-out normal calls) and an **unsure** band below the alert bar (25% level): 93% of scams reach at least unsure, and 72% of normal calls stay fully clear. From the words alone the model can't tell a legitimate fee from a scam fee (in a fake job call it scores a 1,000 and a 1 lakh slot-booking fee about the same; amounts are noise to it), so unsure lines go to a person or an LLM.
- **"Banks never ask for this": plain code beats embeddings** (`src/icfd_never_ask_code.py`, `src/icfd_never_ask.py`). Context can dilute an obvious ask: in a fake card-security call, ICFD's *legitimate* card-security calls pull the window score down. An embedding check for "asks for an OTP / CVV / PIN" fails on negation ("share the OTP with me" and "never share your OTP" are nearly the same vector to Param2: 15% of scam calls caught, 8% of normal calls hit). A plain-code check (the caller names an OTP, CVV, PIN, password, card number or remote-access app, asks for it to be given to them, and it is not a "never share" warning) hits 0.1% of normal calls and adds about a point of recall at every alert level with no measurable extra false alarms (81.5% at 10%). Try it live alerts on it at any level and says why.
- **An "advance fee" check did not work** (`src/icfd_advance_fee.py`): 7 team-written lines ("pay a fee to book your interview", "pay customs to release your gift") minus 6 ordinary-payment lines, with the bar set at the 99.5th percentile of ICFD normal-call lines, fire on only 24% of scam calls (and 5% of normal calls), and not on a slot-booking-fee job scam. Not used.
- **Which line label to read for live alerts:** ICFD marks a line as fraud from the moment the scam is confirmed (usually the ask for an OTP, money or an app). Using that label catches 79% of scams mid-call; labelling every line of a scam call as fraud catches only 59% at the same false-alarm rate (`src/icfd_early_label.py`). So alerts come at the ask, not at the first warning ("your power will be cut tonight" alone does not trigger one).
- **Example library size:** about 150 to 300 labelled calls give most of the benefit; the curve flattens after about 1,500.
- **Rule text with no examples** separates calls with AUC 0.77; combined with examples it helps on new scenarios.
- **A classification instruction** ("Classify whether this line … is part of a fraud or scam attempt") gives a small, consistent gain (AUC +0.01).
- **Across languages (FABRIC):** a finance question in any of 6 languages, Hinglish included, finds the same question in any other language 100% of the time, and its English answer 93 to 95% of the time (top 5: 99.5 to 100%).
- **Bank rules (provisional):** a breach line planted into real calls is separated from clean calls with AUC 0.996 to 1.0 using 2 to 4 examples per rule. This is inflated, because one author wrote all the examples.

### Known limits

- **Negation and denial:** the model barely separates "I am a real person" from "I am an AI assistant" (cosine gap about 0.04), so AI-disclosure breaches always go to UNSURE.
- **Numbers and topic:** lines about the same topic but legitimate (a real fee, a real identity check, an amount on a bill) are the main source of false alarms.
- **Identity checks:** similarity can't tell real verification from generic banking help, so CallSense uses a contrast of strong identity steps (date of birth, OTP) and tool-call records.
- **Data:** the call datasets are synthetic. They contain natural identity-check and AI-disclosure issues, but no collection threats, so those rules are tested with team-written lines.

## Languages tested

- **12 languages in the voice-bot judge:** Assamese, Bengali, English, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil and Telugu (verbalyze-dialogues), plus Telugu in both Telugu script and romanised form (bharat-voice).
- **Romanised and code-mixed text:** Hinglish (ICFD-31k, FABRIC, verbalyze) and Tenglish (bharat-voice).
- **Cross-lingual search:** English, Hindi, Hinglish, Bengali, Tamil and Telugu (FABRIC), see `evaluation/`.
- **Scam call alert:** measured on English and Hinglish calls (ICFD-31k); the other languages are untested for this product.

## Repository layout

| Path | What is in it |
|---|---|
| `README.md` | This file: what it does and for whom, how to run it, every model call, results, languages, credits |
| `src/` | All code. `param2.py` is the only model client. Pipeline and experiment scripts sit at the top level; `src/app/` holds the dashboard (server `server.py`, front end `static/index.html`, demo samples, static export) |
| `evaluation/` | Test queries, outputs and results, with a summary in `evaluation/README.md` and the script behind each file in `evaluation/files.csv` |
| `extra/` | Screenshots of the dashboard |
| `rules/bank_rules.json` | The rule library: RBI references, plain meanings, team-written example lines |
| `site/` | The public demo, exported from the running app (precomputed results; no key in the browser) |
| `requirements.txt`, `.env.example`, `.gitignore` | Python packages; variable names only; `.env` is ignored |

AI coding tools were used to write the code, as the rules allow. Nothing they produced runs as a model inside the product, and every label used in evaluation comes from a dataset or a person.

## Every model call the product makes

| Where | Endpoint | Input | When |
|---|---|---|---|
| `src/param2.py` (the only client) | `POST /v1/embeddings` | text lines, no instruction | once per line, at ingestion |
| same | `POST /v1/embeddings` | search query, with `instruction: "Retrieve text based on user query."` | once per new search; cached in `cache/query_cache.json` |
| same | `POST /v1/embeddings` | one transcript line, no instruction (the dashboard's **Try it live** pages, `POST /api/live`); for scam alerts also the 3-line window ending at that line, in the same request | once per spoken line as it arrives; cached in `cache/query_cache.json` |
| same | `POST /v1/embeddings` | rule texts and example lines (bank judge, and the dashboard's New rule audit) | when a rule is added or changed; audit examples are cached in `cache/query_cache.json` |

Nothing else: no LLM, no other embedding model, no re-ranker (`/v1/rerank` and `/v1/score` are never called), no speech-to-text, no translation. Every call is logged to `cache/model_calls.log`.

## Data and credits

| Dataset | Licence | Use |
|---|---|---|
| [verbalyze-dialogues](https://huggingface.co/datasets/ansh-rohilla/verbalyze-dialogues) | MIT | Main call corpus, 16,370 calls in 12 languages (synthetic; never presented as real customer data) |
| [bharat-voice-conversations](https://huggingface.co/datasets/lokeshe09/bharat-voice-conversations) | CC BY 4.0 | 2,500 Telugu calls in Telugu script and romanised; compliant behaviour and tool-call records |
| [ICFD-31k](https://huggingface.co/datasets/rishia2220/icfd-31k) (Ahuja, Prateek, Singh, IJCAI-ECAI 2026) | Defensive research and education only; no commercial use without the authors' permission | Benchmark for the judge |
| [FABRIC](https://huggingface.co/datasets/agenticclass/fabric) (Panuganti) | CC BY 4.0 | Cross-lingual test |
| RBI/2026-27/223 | Public | Rule text (paragraphs 454Y, 454Z) |

**Team-written lines:** the breach and clean examples in `rules/bank_rules.json` are written by the team and marked `source: team-written`. They are reported separately from dataset lines. Draft lines were prepared with an AI coding tool and are pending the team's review; results that use them are marked provisional.

## Run it

```bash
pip install -r requirements.txt            # Python 3.10
cp .env.example .env                       # then fill in PARAM2_API_BASE and PARAM2_API_KEY (never commit .env)
hf download ansh-rohilla/verbalyze-dialogues --repo-type dataset --local-dir datasets/verbalyze
hf download lokeshe09/bharat-voice-conversations --repo-type dataset --local-dir datasets/bharat-voice
hf download agenticclass/fabric --repo-type dataset --local-dir datasets/fabric
python src/build_lines.py && python src/embed_all.py && python src/bank_judge.py   # embed every line once, judge
python src/app/server.py                   # dashboard at http://localhost:8765
```

ICFD-31k (scam alert) is gated on Hugging Face (defensive research only); after accepting its terms, the `src/icfd_*.py` scripts build `cache/icfd_6k/`. Without the API key, the public demo (`site/`, built by `src/app/export_static.py`) still shows every saved result.

Restart safely with `src/app/restart.sh` (uses a pid file). **Try it live** (both products): paste a transcript or pick a sample; each line is embedded as it arrives (about 0.15 to 0.3 s per line on the event API) and scored. Scam alerts score the line alone and with the two lines before it, take the mean, and compare it with the chosen alert level and the unsure bar (`cache/icfd_6k/live_bars.json`, from `src/icfd_early_context.py`). The live judge remembers the call so far: a bot line that reads out a balance, account number or transactions is flagged if no identity step (date of birth, OTP, registered mobile) came earlier, and the bot's reply to "are you a bot?" goes to a person (same logic as `src/bank_judge.py`, with three extra read-out examples that write amounts as digits and five lines that state other numbers (weather, times) as counter-examples; in a live call the order check filters hard, and real bot lines include many true read-outs, so the read-out bars sit at the 95th (review) / 99th (flag) percentile of real bot lines instead of 99.5th / 99.9th). Known limit: a plain balance line usually reaches review rather than flag, because Param2 scores near-identical banking sentences at only about 0.8 cosine. The samples in `src/app/live_samples.json` were written by the team for the demo and are not used in any evaluation. Dashboard: Overview; **Voice-bot judge** (Review queue, New rule audit, Search calls, Replay a call, Rules, Results, Cost); **Scam call alert** (Live alert, Results). The scam replays show real scores and times from `src/icfd_timelines.py`, without transcript text (ICFD licence).

**Public live demo.** `src/app/tunnel.sh` opens a Cloudflare quick tunnel to the local server and writes its address to `src/app/live_api.json`; re-export and push so the public page uses it. Through the tunnel the server answers only `POST /api/live` (one line, at most 600 characters) and `GET /api/ping`, with a limit of 60 lines a minute per visitor and 400 a minute overall; search, audits and data stay local. The API key never leaves the server. If the tunnel is down, the public page says so and the samples replay their saved scores.

**When the event API is closed.** Live scoring stays built in. Lines scored before keep working from the cache, new lines get a clear message, and the page offers the examples, which replay their saved Param2 scores. If access comes back with the same key, scoring resumes by itself (the server retries every 2 minutes). With a new key or endpoint, put `PARAM2_API_KEY` (and `PARAM2_API_BASE`, if it changed) in `.env` and run `src/app/restart.sh`. If the tunnel was restarted, run `src/app/tunnel.sh`, re-export and push.

Pipeline: `src/build_lines.py` → `src/embed_all.py` → `src/bank_judge.py`. Experiments: `src/icfd_early.py`, `src/icfd_early_context.py`, `src/icfd_advance_fee.py`, `src/icfd_timelines.py`, `src/qa_labels_eval.py`, `src/icfd_granularity.py`, `src/judge_eval.py`, `src/icfd_external.py`, `src/fabric_eval.py`, `src/bank_planted.py`.
