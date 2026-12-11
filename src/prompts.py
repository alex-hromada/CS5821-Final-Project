"""Prompt building, option shuffling and answer parsing (plan section 5)."""
import json
import random
import re

LETTERS = "ABCD"
PREAMBLE = (
    "Use only these rules. Anything not stated works like a real aquarium "
    "(for example, water changes dilute by volume). Real aquarium knowledge may be wrong here."
)
COT = (
    "Think step by step: in \"reasoning\", work through the problem before choosing. "
    "Then give the letter of your answer in \"answer\" and a one-sentence justification in \"reason\"."
)

ANSWER_PROPS = {
    "reasoning": {"type": "string", "description": "Step-by-step working"},
    "answer": {"type": "string", "enum": list(LETTERS)},
    "reason": {"type": "string", "description": "One sentence"},
}
ITEM_SCHEMA = {
    "type": "object",
    "properties": ANSWER_PROPS,
    "required": ["reasoning", "answer", "reason"],
    "additionalProperties": False,
}
WHOLE_TEST_SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"question": {"type": "integer"}, **ANSWER_PROPS},
                "required": ["question", "reasoning", "answer", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["answers"],
    "additionalProperties": False,
}


def system_prompt(card=None):
    """Rules condition passes the card; the no-rules ablation passes None."""
    role = "You are taking a multiple-choice reasoning test about a fictional aquarium world."
    if card is None:
        return role
    return f"{role}\n\n{PREAMBLE}\n\nWORLD RULES\n{card}"


def display_order(item, seed):
    """Canonical letters in displayed order. seed=None keeps canonical order."""
    order = [o["letter"] for o in item["options"]]
    if seed is not None:
        random.Random(f"{seed}-{item['id']}").shuffle(order)
    return order


def question_text(item):
    return item.get("api_question", item["question"])


def _item_block(item, order):
    opts = {o["letter"]: o["text"] for o in item["options"]}
    lines = [f"Level: {item['level']}", f"Question {item['number']}. {question_text(item)}"]
    lines += [f"{LETTERS[i]}. {opts[c]}" for i, c in enumerate(order)]
    return "\n".join(lines)


def item_prompt(item, order):
    return f"{_item_block(item, order)}\n\n{COT}"


def whole_test_prompt(items, orders):
    blocks = "\n\n".join(_item_block(it, orders[it["id"]]) for it in items)
    return (
        f"{blocks}\n\nAnswer all {len(items)} questions. For each one, {COT[0].lower()}{COT[1:]} "
        "Put the question number in \"question\"."
    )


def parse_answer(text):
    """Return (letter, reason, reasoning, method). method: json, regex or none."""
    try:
        data = json.loads(text)
        letter = str(data.get("answer", "")).strip().upper()
        if letter in LETTERS and letter:
            return letter, data.get("reason"), data.get("reasoning"), "json"
    except (json.JSONDecodeError, AttributeError, TypeError):
        pass
    m = re.search(r'"?answer"?\s*[:=]\s*"?\(?([A-D])\b', text or "", re.I)
    if m:
        return m.group(1).upper(), None, text, "regex"
    return None, None, text, "none"


def parse_whole_test(text):
    """Return {question number: (letter, reason, reasoning, method)}."""
    try:
        data = json.loads(text)
        out = {}
        for a in data["answers"]:
            letter = str(a.get("answer", "")).strip().upper()
            out[int(a["question"])] = (
                (letter, a.get("reason"), a.get("reasoning"), "json")
                if letter in LETTERS and letter else (None, None, a.get("reasoning"), "none")
            )
        return out
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return {}
