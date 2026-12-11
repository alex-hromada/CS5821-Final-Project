"""Version 1 run loop: conditions x runs, one JSONL line per item answer."""
import json
from datetime import datetime, timezone
from pathlib import Path

from .prompts import (
    ITEM_SCHEMA, LETTERS, WHOLE_TEST_SCHEMA, display_order, item_prompt,
    parse_answer, parse_whole_test, question_text, system_prompt, whole_test_prompt,
)
from .scoring import multiplier


def load_records(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _key(r):
    return (r["model"], r["mode"], r["condition"], r["run"], r["item_id"])


def _record(meta, item, order, parsed, call, condition, run, seed):
    letter, reason, reasoning, method = parsed
    canonical = order[LETTERS.index(letter)] if letter else None
    mult = multiplier(item, canonical)
    return {
        **meta,
        "condition": condition,
        "run": run,
        "seed": seed,
        "item_id": item["id"],
        "item_number": item["number"],
        "level": item["level"],
        "question_field": "api_question" if "api_question" in item else "question",
        "question_text": question_text(item),
        "displayed_order": "".join(order),
        "raw_text": call["raw_text"],
        "reasoning": reasoning,
        "reason": reason,
        "parsed_letter": letter,
        "canonical_letter": canonical,
        "parse_method": method,
        "unparseable": letter is None,
        "multiplier": mult,
        "points": item["points"] * mult,
        "max_points": item["points"],
        "latency_s": call["latency_s"],
        "input_tokens": call["input_tokens"],
        "output_tokens": call["output_tokens"],
        "temperature": call["temperature"],
        "reasoning_effort": call["reasoning_effort"],
        "response_status": call.get("status"),
        "response_id": call.get("response_id"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def run_version1(call, items, card, *, model, display_name, conditions, runs,
                 base_seed, mode="per_item", shuffle=True, out_path):
    """Run every condition x run, appending to out_path.

    Answers already in out_path (same model, mode, condition, run, item) are
    skipped, so re-running the cell resumes instead of paying twice.
    API errors are raised, not scored, so a failed call can be retried.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {_key(r) for r in load_records(out_path)}
    meta = {"model": model, "display_name": display_name, "mode": mode}
    new = 0
    with out_path.open("a") as f:
        def write(rec):
            nonlocal new
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            new += 1
            if rec["parse_method"] != "json":
                print(f"  parse fallback ({rec['parse_method']}): {rec['condition']} run {rec['run']} {rec['item_id']}")

        for condition in conditions:
            system = system_prompt(card if condition == "rules" else None)
            for run in range(1, runs + 1):
                seed = base_seed + run if shuffle else None
                orders = {it["id"]: display_order(it, seed) for it in items}
                todo = [it for it in items
                        if (model, mode, condition, run, it["id"]) not in done]
                if not todo:
                    continue
                print(f"{condition} run {run}: {len(todo)} item(s)")
                if mode == "per_item":
                    for it in todo:
                        c = call(system, item_prompt(it, orders[it["id"]]), ITEM_SCHEMA)
                        write(_record(meta, it, orders[it["id"]], parse_answer(c["raw_text"]),
                                      c, condition, run, seed))
                elif mode == "whole_test":
                    c = call(system, whole_test_prompt(items, orders), WHOLE_TEST_SCHEMA, "test_answers")
                    parsed = parse_whole_test(c["raw_text"])
                    for it in todo:
                        p = parsed.get(it["number"], (None, None, None, "none"))
                        write(_record(meta, it, orders[it["id"]], p, c, condition, run, seed))
                else:
                    raise ValueError(f"unknown mode {mode!r}")
    print(f"{new} new answer(s) written to {out_path}")
    return load_records(out_path)
