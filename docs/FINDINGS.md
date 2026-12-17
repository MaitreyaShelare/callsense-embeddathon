# Findings in detail

The summary is in the [README](../README.md); test queries, outputs and result files are in [`evaluation/`](../evaluation/README.md).

## Can embeddings replace the LLM judge? (ICFD-31k)

| Judge | Training | ICFD test split F1 |
|---|---|---|
| Gemma 1.1 2B, zero-shot (published; the authors call it a compact on-device reference, not a proxy for frontier LLMs) | none | 35.8 |
| Always answering fraud (the split is 99.5% fraud) | none | 99.75 |
| RoBERTa, fine-tuned (published) | 21k calls | 99.4 |
| **CallSense, embedding kNN** | **none** (6,000 labelled calls as examples) | **97.9** |
| **CallSense on 5 fraud types it never saw** (cross-domain split) | none | **92.5** (recall 0.88) |

On a harder, balanced test where the fraud *scenarios* are new (6,000 train calls, scenario held out, 3 folds):

| Target accuracy | Calls decided without an LLM | Accuracy on those calls | Frauds missed |
|---|---|---|---|
| 90% | 80% | 91% | 5% |
| 95% | 50% | 95% | 3% |
| 98% | 31% | 98% | 1% |

## Everyday call-QA questions (bharat-voice, verbalyze)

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

## What was too costly before, and is cheap now

- **Audit every past call against a new rule in about 0.15 s.** A new RBI circular or internal rule is described with 2 to 4 example lines in any language. CallSense embeds those few lines (one model call) and scores all 180k stored lines with one matrix multiply. An LLM judge has to re-read every call for every rule change. *Example:* three English, Hindi and Hinglish lines for "caller asks for a human" find Assamese, Telugu, Hindi, Kannada and Malayalam callers asking for a person.
- **Warn people during a scam call (Scam call alert).** Each spoken line costs one ~55-token embedding plus a dot product. On ICFD fraud scenarios the judge never saw (`src/icfd_early.py`, scored causally, 3 folds), **79% of frauds raise an alert mid-call at a 12% false-alarm rate, a median 11 s after the fraud begins** (59 s into a 112 s call). At 6% false alarms, 60% are caught, 19 s after onset. The published streaming RoBERTa, fine-tuned on these fraud types, detects 99.8% of frauds, 32 s into the call on average (time from call start; ours is about a minute into the call, on unseen scenarios and with no training).
- **Check every call, not a sample.** About 525 embedding tokens per call, paid once. The dashboard's cost page compares tokens and compute with an LLM judge, using assumptions you can edit.

## Which unit of text should an embedding judge read?

On fraud scenarios it never saw, **judging single lines beats judging whole calls by 16 F1 points** (0.83 against 0.67): one bad line is averaged away in a whole-call vector. Adding context (an exchange or a 3-turn window) helps on familiar scenarios and slightly hurts on new ones. Combining line, exchange and window scores gives the best result (AUC 0.927). Speaker labels and agent-only lines don't help.

## Other findings

- **Context for live scam alerts** (`src/icfd_early_context.py`): scoring each line together with the two before it (a 3-line window) is worse on its own (71% of scams caught at 10% false alarms, against 79% for single lines), because it also smears the scam signal into innocent turns. **The mean of the line score and the window score is best: 81% caught, 12 s after onset; 67% against 60% at 5% false alarms.** Try it live uses this mean, with three alert levels (Careful / Balanced / Sensitive = 5 / 10 / 15% false alarms on held-out normal calls) and an **unsure** band below the alert bar (25% level): 93% of scams reach at least unsure, and 72% of normal calls stay fully clear. From the words alone the model can't tell a legitimate fee from a scam fee (in a fake job call it scores a 1,000 and a 1 lakh slot-booking fee about the same; amounts are noise to it), so unsure lines go to a person or an LLM.
- **"Banks never ask for this": plain code beats embeddings** (`src/icfd_never_ask_code.py`, `src/icfd_never_ask.py`). Context can dilute an obvious ask: in a fake card-security call, ICFD's *legitimate* card-security calls pull the window score down. An embedding check for "asks for an OTP / CVV / PIN" fails on negation ("share the OTP with me" and "never share your OTP" are nearly the same vector to Param2: 15% of scam calls caught, 8% of normal calls hit). A plain-code check (the caller names an OTP, CVV, PIN, password, card number or remote-access app, asks for it to be given to them, and it is not a "never share" warning) hits 0.1% of normal calls and adds about a point of recall at every alert level with no measurable extra false alarms (81.5% at 10%). Try it live alerts on it at any level and says why.
- **An "advance fee" check did not work** (`src/icfd_advance_fee.py`): 7 team-written lines ("pay a fee to book your interview", "pay customs to release your gift") minus 6 ordinary-payment lines, with the bar set at the 99.5th percentile of ICFD normal-call lines, fire on only 24% of scam calls (and 5% of normal calls), and not on a slot-booking-fee job scam. Not used.
- **Which line label to read for live alerts:** ICFD marks a line as fraud from the moment the scam is confirmed (usually the ask for an OTP, money or an app). Using that label catches 79% of scams mid-call; labelling every line of a scam call as fraud catches only 59% at the same false-alarm rate (`src/icfd_early_label.py`). So alerts come at the ask, not at the first warning ("your power will be cut tonight" alone does not trigger one).
- **Example library size:** about 150 to 300 labelled calls give most of the benefit; the curve flattens after about 1,500.
- **Rule text with no examples** separates calls with AUC 0.77; combined with examples it helps on new scenarios.
- **A classification instruction** ("Classify whether this line … is part of a fraud or scam attempt") gives a small, consistent gain (AUC +0.01).
- **A retrieval layer for assistants (FABRIC):** the dataset card reports that LLMs fail mainly by making things up and do 7 to 12 points worse in pure Hindi than in Hinglish; Param2 retrieval puts the right verified answer in its top 5 for 1,222 of 1,224 queries with a 1.5-point Hindi-Hinglish gap. See [`COST_AND_SPEED.md`](COST_AND_SPEED.md#a-retrieval-layer-for-assistants-supporting-point).
- **Across languages (FABRIC):** a finance question in any of 6 languages, Hinglish included, finds the same question in any other language 100% of the time, and its English answer 93 to 95% of the time (top 5: 99.5 to 100%).
- **Bank rules (team-approved examples):** a breach line planted into real calls is separated from clean calls with AUC 0.994 to 1.0 using 2 to 4 examples per rule. This is inflated, because one author wrote all the examples.

## Known limits

- **Negation and denial:** the model barely separates "I am a real person" from "I am an AI assistant" (cosine gap about 0.04), so AI-disclosure breaches always go to UNSURE.
- **Numbers and topic:** lines about the same topic but legitimate (a real fee, a real identity check, an amount on a bill) are the main source of false alarms.
- **Identity checks:** similarity can't tell real verification from generic banking help, so CallSense uses a contrast of strong identity steps (date of birth, OTP) and tool-call records.
- **Data:** the call datasets are synthetic. They contain natural identity-check and AI-disclosure issues, but no collection threats, so those rules are tested with team-written lines.
