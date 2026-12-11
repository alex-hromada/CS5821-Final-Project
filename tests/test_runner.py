"""Run loop, shuffling, parsing and analysis with a stub model (no API calls)."""
import json
import re

import matplotlib
import pandas as pd

matplotlib.use("Agg")

from src import analysis
from src.prompts import display_order, parse_answer
from src.runner import load_records, run_version1
from src.scoring import load_card, load_items

ITEMS = load_items()
TEXT_TO_MULT = {o["text"]: o["multiplier"] for it in ITEMS for o in it["options"]}


def stub(system, user, schema, schema_name="answer"):
    """Rules: pick the 1.0 option. No rules: pick the 0.5 trap. Answers by displayed letter."""
    want = 1.0 if "WORLD RULES" in system else 0.5
    opts = re.findall(r"^([A-D])\. (.*)$", user, re.M)

    def pick(block):
        return next(letter for letter, text in block if TEXT_TO_MULT[text] == want)

    if schema_name == "test_answers":
        answers = [{"question": i + 1, "reasoning": "...", "answer": pick(opts[4 * i:4 * i + 4]), "reason": "r"}
                   for i in range(len(opts) // 4)]
        raw = json.dumps({"answers": answers})
    else:
        raw = json.dumps({"reasoning": "step", "answer": pick(opts), "reason": "The substrate and GH rule."})
    return {"raw_text": raw, "latency_s": 0.0, "input_tokens": 1, "output_tokens": 1,
            "temperature": 0.0, "reasoning_effort": "none"}


def run(tmp_path, mode="per_item"):
    return run_version1(stub, ITEMS, load_card(), model="stub", display_name="Stub",
                        conditions=["rules", "no_rules"], runs=3, base_seed=100,
                        mode=mode, out_path=tmp_path / "raw.jsonl")


def test_per_item_scores_and_resume(tmp_path):
    recs = run(tmp_path)
    assert len(recs) == 2 * 3 * 9
    scores = analysis.score_table(analysis.to_df(recs), ITEMS)
    pooled = scores[scores.run == "pooled"].set_index("condition")
    assert pooled.loc["rules", "total"] == 270 and pooled.loc["rules", "pass"]
    assert pooled.loc["no_rules", "total"] == 135 and not pooled.loc["no_rules", "pass"]
    # canonical letter maps back through the shuffle
    assert all(r["multiplier"] == 1.0 for r in recs if r["condition"] == "rules")
    # second call resumes: nothing new is written
    assert len(run(tmp_path)) == len(recs)


def test_c2_sends_api_question(tmp_path):
    recs = run(tmp_path)
    c2 = next(r for r in recs if r["item_id"] == "c2")
    assert c2["question_field"] == "api_question" and "same" not in c2["question_text"]


def test_whole_test_mode(tmp_path):
    recs = run(tmp_path, mode="whole_test")
    assert len(recs) == 54 and all(r["parse_method"] == "json" for r in recs)


def test_shuffle_is_seeded_and_varies():
    orders = {"".join(display_order(it, 101)) for it in ITEMS}
    assert len(orders) > 1
    assert display_order(ITEMS[0], 101) == display_order(ITEMS[0], 101)
    assert "".join(display_order(ITEMS[0], None)) == "ABCD"


def test_parse_fallbacks():
    assert parse_answer('{"reasoning": "x", "answer": "C", "reason": "y"}')[0] == "C"
    assert parse_answer('Reasoning... "answer": "B" and then') [3] == "regex"
    assert parse_answer("no idea")[0] is None


def test_analysis_outputs(tmp_path):
    df = analysis.to_df(run(tmp_path))
    scores = analysis.score_table(df, ITEMS)
    analysis.trap_table(df)
    analysis.position_table(df)
    analysis.reason_check(df, ITEMS)
    for name, fn in [("t", lambda p: analysis.plot_totals(scores, p)),
                     ("l", lambda p: analysis.plot_levels(scores, p)),
                     ("h", lambda p: analysis.plot_heatmap(df, p)),
                     ("r", lambda p: analysis.plot_rules_vs_norules(df, p))]:
        fn(tmp_path / f"{name}.png")
        assert (tmp_path / f"{name}.png").exists()


def test_human_loading(tmp_path):
    (tmp_path / "form_scores.csv").write_text(
        "Submitted,Name,Experience,Association,Intervention,Counterfactual,Total\n"
        "2026-11-01,Ann,expert,12.5,30,30,72.5\n"
        "2026-11-02,,None,10,20,30,60\n")
    (tmp_path / "page_results.json").write_text(json.dumps([{
        "alias": "Bo", "experience": "none", "total": 90, "max": 90,
        "levels": [{"level": "Association", "got": 15, "max": 15},
                   {"level": "Intervention", "got": 30, "max": 30},
                   {"level": "Counterfactual", "got": 45, "max": 45}]}]))
    h = analysis.load_humans(tmp_path)
    assert len(h) == 3 and round(h.loc[0, "total"], 2) == 80.56 and h.loc[2, "counterfactual"] == 100
    assert h.loc[1, "experience"] == "None" and pd.isna(h.loc[1, "name"])
