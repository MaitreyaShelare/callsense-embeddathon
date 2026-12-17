# Cost, speed and how CallSense compares

Numbers come from `src/cost_speed.py` (measured speed and the cost model) and the evaluation files named below.
Prices are left out on purpose: they differ by provider. The dashboard's Cost page takes your own prices and volumes.

## Against the alternatives

| | **CallSense** (Param 2 Embedding, no training) | LLM as a judge | Fine-tuned classifier |
|---|---|---|---|
| ICFD-31k, fraud types never seen: frauds caught | **88.1%** | not reported (zero-shot small LLMs 1 to 2B: F1 50.3 to 98.0 on a split that is 96% fraud) | 88.0% (RoBERTa, published) |
| ICFD-31k test split, F1 (99.5% fraud; always answering fraud scores 99.75) | 97.9 | 35.8 to 81.7 (zero-shot 1 to 2B models, published) | 99.4 (RoBERTa, published) |
| Labelled data needed | none to train; 2 to 4 example lines per rule; about 150 to 300 labelled calls give most of the benefit | none | 21,000 labelled calls, then training |
| A new rule | 2 to 4 example lines, then every past call is re-audited in **about 0.15 s** | re-read every past call | label new data and retrain |
| Live scam detection | 81% of scams, a median **12 s** after the scam begins (about a minute into the call), on unseen scenarios | re-read the growing transcript at every line | 99.8% of scams, 32 s into the call on average, on fraud types it was trained on (streaming RoBERTa, published) |
| What a reviewer gets | the exact line and rule | a written verdict, which can be made up | a score |
| Languages | 12 Indian languages and Hinglish with no per-language work | depends on the LLM | needs labelled data per language |

Sources: `evaluation/judge_icfd/published_splits.csv`, `learning_curve.csv`, `evaluation/scam_alert/live_detection_context.csv`.

Every published model on fraud types never seen, with size, training data, estimated compute per call and live use, is in `evaluation/judge_icfd/model_comparison.csv` (and on the Scam alert → Results page). The fine-tuned RoBERTa (125M parameters) is cheaper per call than CallSense (about 0.13 against 1.5 TFLOP); its cost is 21,000 labelled calls and retraining for every new fraud type. Zero-shot language models of 1 to 2.5B cost about 1.4 to 3.5 TFLOP per call for every rule.

## Cost: tokens and compute in one year

Scenario (`evaluation/cost/cost_assumptions.json`): 1 million calls a month; 6 rule changes a year, each re-auditing the
past 12 months; 525 embedding tokens per call (measured on our data); an LLM judge reads each call plus a 900-token
prompt with the rules and writes a 250-token verdict; a 27B LLM against the 1.4B Param 2 encoder; compute about
2 × parameters × tokens, which understates the LLM because writing is slower than reading.

| Setup | LLM tokens | Embedding tokens | Past calls re-read for rule changes | Compute vs the LLM judge |
|---|---|---|---|---|
| LLM judge on every call | 141 billion | — | 72 million | 1× |
| CallSense alone | 0 | 6.3 billion | 0 | **431× less** |
| CallSense, 20% of calls sent to the LLM (80% decided at about 91% accuracy) | 4.0 billion | 6.3 billion | 0 | **32× less** |
| CallSense, 50% sent to the LLM (50% decided at about 95% accuracy) | 10 billion | 6.3 billion | 0 | **14× less** |

The saving comes from three places: a small encoder that writes nothing; each line is embedded once and reused for
every rule; and a rule change re-scores stored vectors instead of re-reading calls. Source: `evaluation/cost/cost_model.csv`.

## Speed (measured)

| Step | Our scoring | Param2 embedding round trip | Source |
|---|---|---|---|
| New rule audit over every stored line (about 86,000 to 94,000 lines in 18,868 calls) | **about 0.14 s** | none (lines already embedded) | `evaluation/cost/speed_measured.csv` |
| One live line, Voice AI compliance | **about 12 ms** | 0.13 to 0.5 s earlier on 17 Dec; 1.6 s at 17:30 under event load | same |
| One live line, scam alert (line and its window in one request) | **about 44 ms** | 0.26 to 0.38 s earlier on 17 Dec; 2.4 s at 17:30 under event load | same |

The embedding round trip is network and server time on the shared event API, and it varied during the event; our own
scoring stays in milliseconds. Run locally on a GPU, the 1.4B encoder would remove most of that round trip.

## A retrieval layer for assistants (supporting point)

The FABRIC dataset card reports that LLM financial advisors on Indian questions fail mainly by making things up
(11 to 31% of responses), score 7 to 12 points lower in pure Hindi than in Hinglish, and that adding realistic search
results lifted accuracy on date-sensitive questions from 20% to 86 to 90%. We have not checked these figures; they are
the authors'. Param 2 Embedding is strong at exactly that retrieval step: on FABRIC it puts the right verified answer
first 93 to 95% of the time and in its top 5 99.5 to 100% of the time, in all six languages, with a Hindi-Hinglish gap
of 1.5 points (`evaluation/search/results.csv`). So it can be the layer that grounds a bank's assistant in verified
answers. This is retrieval among the dataset's 204 answers, not answer accuracy, so it is not comparable with the
LLMs' scores; and we did not measure hallucination, since an LLM inside the product is not allowed here.
