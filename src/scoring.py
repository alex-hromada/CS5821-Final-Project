"""Points, multipliers, pass logic and pooling (plan section 4.3)."""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
LEVELS = ["association", "intervention", "counterfactual"]
PASS_TOTAL = 0.80
PASS_LEVEL = 0.70


def load_items(path=DATA / "items_v1.json"):
    return json.loads(Path(path).read_text())


def load_card(path=DATA / "rules_card_v1.txt"):
    return Path(path).read_text().strip()


def multiplier(item, canonical_letter):
    """Multiplier for a canonical letter; None (unparseable) scores 0."""
    for opt in item["options"]:
        if opt["letter"] == canonical_letter:
            return opt["multiplier"]
    return 0.0


def score(answers):
    """Score a list of (item, canonical_letter) pairs.

    Works for one run or for several runs pooled together.
    """
    got = {lv: 0.0 for lv in LEVELS}
    mx = {lv: 0.0 for lv in LEVELS}
    for item, letter in answers:
        got[item["level"]] += item["points"] * multiplier(item, letter)
        mx[item["level"]] += item["points"]
    total, total_max = sum(got.values()), sum(mx.values())
    level_pct = {lv: got[lv] / mx[lv] for lv in LEVELS if mx[lv]}
    return {
        "total": total,
        "max": total_max,
        "pct": total / total_max,
        "levels": {lv: {"got": got[lv], "max": mx[lv], "pct": level_pct.get(lv)} for lv in LEVELS},
        "pass": total / total_max >= PASS_TOTAL and all(p >= PASS_LEVEL for p in level_pct.values()),
    }
