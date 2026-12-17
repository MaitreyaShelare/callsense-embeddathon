"""Gather the evaluation results into evaluation/ (the folder the submission checklist asks for). No model calls.

Copies result tables written by the experiment scripts (cache/ is not in the repo), writes the live-demo samples with
the score of every line, and summarises cache/model_calls.log (every request this project sent to Param2 Embedding;
the log holds no text and no key). ICFD-31k results are aggregates only (its licence: no transcript text published).
Run after the experiments and after src/app/export_static.py.
"""
import json
import pathlib
import shutil

import pandas as pd

R = pathlib.Path(__file__).resolve().parent.parent
C, E = R / "cache", R / "evaluation"
COPY = {  # destination: (source, script that made it)
    "judge_icfd/published_splits.csv": ("icfd_ext/results.csv", "src/icfd_external.py"),
    "judge_icfd/held_out_scenarios_6k.csv": ("icfd_6k/judge_eval_K20.csv", "src/judge_eval.py"),
    "judge_icfd/learning_curve.csv": ("icfd_6k/learning_curve_K20.csv", "src/judge_eval.py"),
    "judge_icfd/unit_of_text_1200.csv": ("icfd_sub/results.csv", "src/icfd_granularity.py"),
    "judge_icfd/triage_1200.csv": ("icfd_sub/triage.csv", "src/icfd_triage.py"),
    "call_qa/results.csv": ("qa_labels/results.csv", "src/qa_labels_eval.py"),
    "bot_judge/planted_breaches.csv": ("bank_planted_approved.csv", "src/bank_planted.py"),
    "scam_alert/live_detection_single_line.csv": ("icfd_6k/early.csv", "src/icfd_early.py"),
    "scam_alert/live_detection_context.csv": ("icfd_6k/early_context.csv", "src/icfd_early_context.py"),
    "scam_alert/line_label_choice.csv": ("icfd_6k/early_label.csv", "src/icfd_early_label.py"),
    "scam_alert/never_ask_check.csv": ("icfd_6k/never_ask_code.csv", "src/icfd_never_ask_code.py"),
    "scam_alert/live_bars.json": ("icfd_6k/live_bars.json", "src/icfd_early_context.py"),
    "scam_alert/advance_fee_check_NOT_USED.json": ("icfd_6k/advance_fee.json", "src/icfd_advance_fee.py"),
    "scam_alert/amount_probe.json": ("live_amounts_probe.json", "src/live_amounts_probe.py"),
    "search/fabric_param2_only.csv": ("fabric_results.csv", "src/fabric_eval.py"),
}


def main():
    made = []
    for dst, (src, script) in COPY.items():
        f = C / src
        if f.exists():
            (E / dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, E / dst)
            made.append(dict(file=dst, made_by=script))
    # live demo samples: every line with its score, as the public page replays them
    live = json.loads((R / "site/data/live.json").read_text())
    rows = []
    for smp in json.loads((R / "src/app/live_samples.json").read_text())["samples"]:
        hist, first, state = [], None, {}
        for i, ln in enumerate(smp["text"].splitlines()):
            who, txt = ln.split(":", 1)
            txt, first = txt.strip(), first or who.strip()
            if smp["mode"] == "scam":
                r = live[f"scam|null|{txt}|" + "\n".join(hist[-2:])]
                hist.append(txt)
                rows.append(dict(sample=smp["id"], product="Scam call alert", turn=i + 1, speaker=who.strip(), text=txt,
                                 risk=r["score"], line_score=r["line"], window_score=r["window"], result=r["band"] or "clear",
                                 never_ask=r.get("never_ask", False)))
            else:
                role = "bot" if who.strip().lower() in ("bot", "agent") else "caller"
                r = live[f"judge|{role}|{txt}"]
                top = (r.get("rules") or [{}])[0]
                rows.append(dict(sample=smp["id"], product="Voice-bot judge", turn=i + 1, speaker=who.strip(), text=txt,
                                 result=r["band"] or "clear", rule=top.get("rule", "") if r["band"] else "", rule_score=top.get("score"),
                                 notes=" ".join(r.get("notes", []))))
    (E / "live_demo").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(E / "live_demo/samples_scored.csv", index=False)
    made.append(dict(file="live_demo/samples_scored.csv", made_by="src/build_evaluation.py (from site/data/live.json)"))
    # evidence of model use: every request to Param2 Embedding
    log = pd.DataFrame([json.loads(x) for x in (C / "model_calls.log").read_text().splitlines() if x.strip()])
    log["day"] = log.t.str[:10]
    log["instruction"] = log.instruction.fillna("(none: documents)")
    log["dimensions"] = pd.to_numeric(log.dimensions, errors="coerce").fillna(2048).astype(int)
    s = log.groupby(["day", "endpoint", "instruction", "dimensions"]).agg(requests=("n", "size"), texts=("n", "sum"), tokens=("tokens", "sum")).reset_index()
    (E / "model_calls").mkdir(parents=True, exist_ok=True)
    s.to_csv(E / "model_calls/summary.csv", index=False)
    made.append(dict(file="model_calls/summary.csv", made_by="src/build_evaluation.py (from cache/model_calls.log)"))
    made.append(dict(file="judge_icfd/published_baselines.csv", made_by="hand-copied from the ICFD-31k paper (IJCAI-26, Tables 7-9) and the authors' ConfAI 2026 poster; always-fraud rows computed"))
    made.append(dict(file="judge_icfd/zero_shot_llms.csv", made_by="src/icfd_llm_baseline.py report"))
    made.append(dict(file="judge_icfd/model_comparison.csv", made_by="published F1 and recall; sizes from model names; compute = 2 x parameters x tokens (estimate)"))
    for f in sorted((E / "cost").glob("*")):   # written directly by src/cost_speed.py
        made.append(dict(file=f"cost/{f.name}", made_by="src/cost_speed.py"))
    pd.DataFrame(made).to_csv(E / "files.csv", index=False)
    print(s.groupby("endpoint")[["requests", "texts", "tokens"]].sum().to_string())
    print(len(made), "files")


if __name__ == "__main__":
    main()
