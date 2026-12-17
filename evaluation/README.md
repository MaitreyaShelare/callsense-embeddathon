# Evaluation

Test queries, what the product returned, and how often it was right. Every number here was produced by a script in
`src/` (listed in `files.csv`), with labels from the datasets or from people, never from an LLM. CallSense calls one
AI model, Param2 Embedding; the baselines below are plain code (keyword search) or published results.

## 1. Search: does a question in one language find the right answer? (`search/`)

**Test queries:** all 204 questions of FABRIC (CC BY 4.0, Indian personal finance), each asked in 6 languages:
1,224 queries. The product must return the question's own English answer among 204 answers, and the same question
in another language among 204 questions (30 language pairs). **Compared with keyword search** (TF-IDF on words, and on
character n-grams), the same corpus and the same queries. Script: `src/eval_search_keyword.py` (cached vectors, no
model calls).

Question → its English answer, top-1 (top-5):

| Query language | Param2 Embedding | Keyword (words) | Keyword (characters) |
|---|---|---|---|
| Hindi (Devanagari) | **92.6% (99.5%)** | 51.0% (71.6%) | 47.1% (71.1%) |
| Hinglish (romanised) | **94.1% (99.5%)** | 89.7% (98.0%) | 88.7% (99.5%) |
| English | **94.6% (100%)** | 91.2% (99.5%) | 88.7% (99.5%) |
| Bengali | **94.1% (100%)** | 93.1% (99.0%) | 90.7% (99.0%) |
| Tamil | **94.1% (100%)** | 91.2% (99.0%) | 88.7% (99.5%) |
| Telugu | **94.6% (100%)** | 91.2% (99.0%) | 88.7% (99.5%) |

Same question in another language, mean over 30 pairs, top-1: **Param2 100%**, keyword (words) 93.1%, keyword
(characters) 88.7%. Hinglish → Hindi: Param2 100%, keyword 74.5%.

**Read this carefully:** FABRIC's Bengali, Tamil and Telugu questions are code-mixed (about half the words are English,
for example "Builder approved layout-லிருந்து மாத்திட்டார். நான் என்ன complaint file பண்ணலாம்?"), so keyword search
can match their English words. The Hindi questions are fully in Devanagari: that is the real cross-script test, and
there keyword search finds the right answer about half the time and Param2 93% of the time.

`search/answers_outputs.csv` lists every query: its text, the right answer, each method's top 5, hit or miss, and the
start of the answer Param2 returned.

**Supporting point: a retrieval layer for assistants.** The FABRIC dataset card reports that LLMs answering these
questions fail mainly by making things up, and that adding realistic search results lifted accuracy on date-sensitive
questions from 20% to 86 to 90% (the authors' figures; we have not checked them). Retrieval is the step Param2 does
well: the right verified answer in its top 5 for 1,222 of 1,224 queries, with a Hindi-Hinglish gap of 1.5 points where
the card reports 7 to 12 for LLMs. This is retrieval among 204 answers, not answer accuracy, and we did not measure
hallucination. More in [`docs/COST_AND_SPEED.md`](../docs/COST_AND_SPEED.md#a-retrieval-layer-for-assistants-supporting-point).

## 2. Voice AI compliance: can embeddings replace the LLM judge? (`judge_icfd/`, `call_qa/`, `bot_judge/`)

ICFD-31k (IJCAI-ECAI 2026) is a published benchmark of the LLM-as-a-judge setup: call transcript plus policy, verdict
fraud or not. Labels are the dataset's. Aggregates only (ICFD licence).

| Judge | Training | ICFD test split F1 |
|---|---|---|
| Gemma 1.1 2B zero-shot (published) | none | 35.8 |
| Always answering fraud (99.5% of the split is fraud) | none | 99.75 |
| RoBERTa fine-tuned (published) | 21k calls | 99.4 |
| **CallSense, Param2 kNN** | none (6,000 labelled calls as examples) | **97.9** |
| **CallSense, 5 fraud types never seen** | none | **92.5** |

Every published result on ICFD-31k (the paper and the authors' poster: 10 trained or fine-tuned models and 5
zero-shot small LLMs of 1 to 2B parameters), with the "always answer fraud" reference for each split, is in
`judge_icfd/published_baselines.csv`; `judge_icfd/model_comparison.csv` adds model size, training data, estimated compute per call and live use. ICFD's test and cross-domain splits are 99.5% and 96.1% fraud, so always
answering fraud scores F1 99.75 and 98.0 there: on those splits F1 mostly rewards flagging. On fraud types never seen,
CallSense catches 88.1% of frauds and the fine-tuned RoBERTa 88.0%. `judge_icfd/zero_shot_llms.csv` scores CallSense on
300 calls from each split plus 300 balanced calls (F1 0.87, accuracy 0.84; always-fraud 0.74, 0.59); zero-shot LLM runs on
the same calls (`src/icfd_llm_baseline.py`) were not completed because the online provider required billing.

Harder, balanced test with fraud scenarios never seen (3 folds): 80% of calls decided without an LLM at 91% accuracy,
50% at 95%, 31% at 98% (`held_out_scenarios_6k.csv`). Judging single lines beats judging whole calls by 16 F1 points
on new scenarios (`unit_of_text_1200.csv`). About 150 to 300 labelled calls give most of the benefit (`learning_curve.csv`).

Everyday call-QA questions with the datasets' own labels (`call_qa/results.csv`, macro-F1, keyword kNN as baseline):
handed to a human 0.92 (keyword 0.82); Telugu script → romanised 0.84 (0.61); conversation style in a language never
seen 0.73 (0.38); wrong-language reply 0.86 (0.63). Where Param2 does not win: style within one language 0.78 against
0.87, call outcome 0.45, upset caller 0.68 against 0.71. Whole-call judgements still need a person or an LLM.

`bot_judge/planted_breaches.csv`: RBI recovery-rule breaches (threats, calling relatives, false claims, abuse,
bereavement, AI disclosure) planted into real calls, with team-written example lines approved by the team: AUC 0.994
to 1.0. **Read with care:** one author wrote all the lines, so held-out lines resemble the examples and the numbers are
optimistic. The call datasets contain no real threats, so these rules can only be tested this way for now.

## 3. Scam call alert: how early, how often? (`scam_alert/`)

Live detection on ICFD calls whose scenarios were never seen, each line scored as it arrives (causal), alert bar set
on separate normal calls for a target false-alarm rate (3 folds):

| Scoring | Scams caught (10% false-alarm target) | Median delay after the scam begins | Caught (5% target) |
|---|---|---|---|
| Single line | 79.0% | 11.4 s | 59.9% |
| Line and the two lines before it, mean | **81.0%** | 12.0 s | **67.4%** |
| Mean + plain-code "never-ask" check (OTP, CVV, PIN, card number, remote-access app) | **81.5%** | | 68.5% |

Published streaming RoBERTa, fine-tuned on these fraud types: 99.8% of frauds detected, 32 s into the call on average (ours: about a minute into the call, 12 s after the scam begins, on unseen scenarios). Below the alert bar, an "unsure" band
(25% level) sends a line to a person or an LLM: 93% of scams reach at least unsure, and 72% of normal calls stay clear.

Recorded negative results: a 3-line window alone is worse (70.9%); an embedding "never-ask" check fails on negation
("share the OTP with me" ≈ "never share your OTP"); an embedding "advance fee" check catches 24% of scam calls
(`advance_fee_check_NOT_USED.json`); the score does not depend on the amount asked (rank correlation 0.01 over 108
fee-ask lines from ₹500 to ₹2 lakh, `amount_probe.json`), so amounts belong to plain code.

## 4. The live demo samples (`live_demo/samples_scored.csv`)

Every line of the 22 sample transcripts (14 scam-alert calls and 8 bot calls; three are kept as honest failures and say so in their titles) on the Try it live pages, with the score and result the product returned.
These were written by the team for the demo and are not part of any number above.

## 5. Cost and speed (`cost/`)

`speed_measured.csv`: a new-rule audit over every stored line takes about 0.14 s; scoring one live line takes 12 to 44 ms
on our side, plus the event API's embedding round trip (0.13 to 0.5 s earlier on 17 Dec, 1.6 to 2.5 s at 17:30 under
load). `cost_model.csv`: at 1 million calls a month with 6 rule changes a year, CallSense needs 431× less compute than a
27B LLM judge on every call, 32× less if it still sends 20% of calls to the LLM (assumptions in `cost_assumptions.json`).

## 6. Proof of model use (`model_calls/summary.csv`)

Every request this project sent to Param2 Embedding is logged in `cache/model_calls.log` (count, instruction, size,
tokens; no text, no key). Summary: 9,335 requests to `/v1/embeddings`, 571,832 texts, 31.5 million tokens, with no
instruction (documents), the query instruction, or the classification instruction. No other endpoint and no other
model was called.
