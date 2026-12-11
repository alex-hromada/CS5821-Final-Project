"""Score tables, trap / position / reason analysis, human comparison, charts (plan section 7)."""
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import ListedColormap

from .scoring import LEVELS, PASS_LEVEL, PASS_TOTAL, score

# Reference palette (dataviz skill): categorical slots 1-3, blue sequential steps, text inks.
COND_COLOR = {"rules": "#257de0", "no_rules": "#f47230", "humans": "#00b894"}
HEAT = ListedColormap(["#cce3fd", "#6aabf1", "#1b64be"])   # 0, 0.5, 1.0
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
SHORT = {"association": "Assoc.", "intervention": "Interv.", "counterfactual": "Counterf."}

RULE_KEYWORDS = {
    "R1": ["r1", "substrate", "bacteria", "capacity", "vacuum", "nitrite"],
    "R2": ["r2", "oxygen", "light", "airstone", "aeration", "photosynth"],
    "R3": ["r3", "dark", "night", "absorb", "uptake"],
    "R4": ["r4", "gh", "hardness", "multiplier"],
}


def to_df(records):
    return pd.DataFrame(records)


def score_table(df, items):
    """One row per model x mode x condition x run, plus a pooled row per condition."""
    by_id = {it["id"]: it for it in items}
    rows = []
    for (model, mode, cond), g in df.groupby(["model", "mode", "condition"], sort=False):
        groups = [(run, gr) for run, gr in g.groupby("run")] + [("pooled", g)]
        for run, gr in groups:
            s = score([(by_id[r.item_id], r.canonical_letter) for r in gr.itertuples()])
            row = {"model": model, "display_name": g["display_name"].iloc[0] if "display_name" in g else model,
                   "mode": mode, "condition": cond, "run": str(run),
                   "total": s["total"], "max": s["max"], "pct": round(100 * s["pct"], 1)}
            for lv in LEVELS:
                row[f"{lv}_got"] = s["levels"][lv]["got"]
                row[f"{lv}_max"] = s["levels"][lv]["max"]
                row[f"{lv}_pct"] = round(100 * s["levels"][lv]["pct"], 1)
            row["pass"] = s["pass"]
            row["unparseable"] = int(gr["unparseable"].sum())
            row["parse_fallbacks"] = int((gr["parse_method"] == "regex").sum())
            rows.append(row)
    return pd.DataFrame(rows)


def trap_table(df):
    """Share of answers by multiplier (1.0 / 0.5 trap / 0 / unparseable), per condition and level."""
    kind = df["multiplier"].map({1.0: "1.0 best", 0.5: "0.5 trap", 0.0: "0"}).where(~df["unparseable"], "unparseable")
    t = (pd.crosstab([df["condition"], df["level"]], kind, normalize="index") * 100).round(1)
    t = t.reindex(columns=[c for c in ["1.0 best", "0.5 trap", "0", "unparseable"] if c in t.columns])
    return t.reindex(LEVELS, level="level")


def position_table(df):
    """How often each displayed letter was chosen, per condition (position bias)."""
    return pd.crosstab(df["condition"], df["parsed_letter"].fillna("none"))


def reason_check(df, items):
    """Keyword check: does the one-sentence reason touch a governing rule of the item?"""
    rules = {it["id"]: it["rules"] for it in items}

    def hit(r):
        text = (r.reason or "").lower()
        return any(k in text for rule in rules[r.item_id] for k in RULE_KEYWORDS[rule])

    out = df.assign(names_rule=[hit(r) for r in df.itertuples()])
    return (out.groupby(["condition", "level"])["names_rule"].mean() * 100).round(1).unstack().reindex(columns=LEVELS)


def load_humans(human_dir):
    """Google Form scores CSV and/or page results JSON -> one row per taker (percent scores)."""
    human_dir = Path(human_dir)
    frames = []
    form = human_dir / "form_scores.csv"
    if form.exists():
        # Only empty cells are missing: "None" is a real Experience answer, not NaN.
        f = pd.read_csv(form, keep_default_na=False, na_values=[""])
        frames.append(pd.DataFrame({
            "source": "form", "name": f["Name"], "experience": f["Experience"],
            "association": 100 * f["Association"] / 15, "intervention": 100 * f["Intervention"] / 30,
            "counterfactual": 100 * f["Counterfactual"] / 45, "total": 100 * f["Total"] / 90,
        }))
    page = human_dir / "page_results.json"
    if page.exists():
        rows = []
        for r in json.loads(page.read_text()):
            lv = {x["level"].lower(): 100 * x["got"] / x["max"] for x in r["levels"]}
            rows.append({"source": "page", "name": r.get("alias"), "experience": r.get("experience"),
                         **{k: lv.get(k) for k in LEVELS}, "total": 100 * r["total"] / r["max"]})
        frames.append(pd.DataFrame(rows))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def human_comparison(scores, humans):
    """Human mean / SD / n next to the model's pooled percent, overall and by level."""
    cols = ["total", *LEVELS]
    out = pd.DataFrame({"human_mean": humans[cols].mean(), "human_sd": humans[cols].std(),
                        "human_n": humans[cols].count()}).round(1)
    for r in scores[scores["run"] == "pooled"].itertuples():
        out[f"{r.condition} ({r.mode})"] = [r.pct, *(getattr(r, f"{lv}_pct") for lv in LEVELS)]
    return out


# ---------- charts ----------

def _title(title, frame):
    """Fill {model} in a title with the model's display name from the data."""
    col = "display_name" if "display_name" in frame else "model"
    return title.format(model=frame[col].iloc[0])


def _style(ax, ylabel="Percent of points"):
    ax.set_ylim(0, 105)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, length=0)


def _threshold(ax, y, label):
    ax.axhline(y, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    # In the right margin, so it never covers a bar or its value label.
    ax.text(1.01, y, label, color=INK2, ha="left", va="center", fontsize=9,
            transform=ax.get_yaxis_transform())


def _bars(ax, groups, conds, values, labels=None):
    width = 0.8 / len(conds)
    for i, c in enumerate(conds):
        xs = [g + (i - (len(conds) - 1) / 2) * width for g in range(len(groups))]
        vals = values[c]
        ax.bar(xs, vals, width * 0.92, color=COND_COLOR.get(c, INK2),
               label=(labels or {}).get(c, c.replace("_", "-")),
               edgecolor="white", linewidth=1)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=INK, zorder=4,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.set_xticks(range(len(groups)), groups)
    if len(conds) > 1:
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.12), ncol=len(conds))


def plot_totals(scores, path, title="{model}: Total score by condition"):
    s = scores[scores["mode"] == scores["mode"].iloc[0]]
    conds = list(dict.fromkeys(s["condition"]))
    runs = list(dict.fromkeys(s["run"]))
    vals = {c: [s[(s.condition == c) & (s.run == r)]["pct"].iloc[0] for r in runs] for c in conds}
    fig, ax = plt.subplots(figsize=(7, 4))
    _bars(ax, [f"Run {r}" if r != "pooled" else "Pooled" for r in runs], conds, vals)
    _style(ax)
    _threshold(ax, 100 * PASS_TOTAL, "80%\npass")
    ax.set_title(_title(title, scores), loc="left", color=INK, pad=24)
    return _save(fig, path)


def plot_levels(scores, path, title="{model}: Pooled level scores by condition"):
    s = scores[(scores["run"] == "pooled") & (scores["mode"] == scores["mode"].iloc[0])]
    conds = list(s["condition"])
    vals = {c: [s[s.condition == c][f"{lv}_pct"].iloc[0] for lv in LEVELS] for c in conds}
    fig, ax = plt.subplots(figsize=(7, 4))
    _bars(ax, [lv.capitalize() for lv in LEVELS], conds, vals)
    _style(ax)
    _threshold(ax, 100 * PASS_LEVEL, "70%\nlevel\nline")
    ax.set_title(_title(title, scores), loc="left", color=INK, pad=24)
    return _save(fig, path)


def plot_heatmap(df, path, title="{model}: Answer multiplier by item and run (1 best, 0.5 trap, 0 wrong)"):
    d = df.assign(col=df["condition"].str.replace("_", "-") + " r" + df["run"].astype(str))
    piv = d.pivot_table(index=["item_number", "item_id"], columns="col", values="multiplier", aggfunc="first")
    piv = piv[list(dict.fromkeys(d["col"]))]   # keep run order: rules first
    fig, ax = plt.subplots(figsize=(1.0 * piv.shape[1] + 2, 0.45 * piv.shape[0] + 1.2))
    ax.imshow(piv.values, cmap=HEAT, vmin=-0.25, vmax=1.25, aspect="auto")
    ax.set_xticks([x - 0.5 for x in range(1, piv.shape[1])], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, piv.shape[0])], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for (i, j), v in pd.DataFrame(piv.values).stack().items():
        ax.text(j, i, f"{v:g}", ha="center", va="center", fontsize=9, color="white" if v >= 0.75 else INK)
    ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=30, ha="right")
    ax.set_yticks(range(piv.shape[0]), [f"Q{n} {i}" for n, i in piv.index])
    ax.tick_params(colors=INK2, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(_title(title, df), loc="left", color=INK, fontsize=10)
    return _save(fig, path)


def plot_rules_vs_norules(df, path):
    m = df.groupby(["item_number", "item_id", "condition"])["multiplier"].mean().unstack("condition") * 100
    conds = [c for c in ["rules", "no_rules"] if c in m.columns]
    fig, ax = plt.subplots(figsize=(8, 4))
    _bars(ax, [f"Q{n}\n{i}" for n, i in m.index], conds, {c: list(m[c]) for c in conds})
    _style(ax, "Mean multiplier (%)")
    ax.set_title(_title("{model}: Rules vs no-rules, mean answer quality per item", df), loc="left", color=INK, pad=24)
    return _save(fig, path)


def plot_humans(humans, scores, path, title="{model} (pooled) vs human takers"):
    """Human mean percent per level next to each condition's pooled model score (all bars)."""
    s = scores[(scores["run"] == "pooled") & (scores["mode"] == scores["mode"].iloc[0])]
    cols = ["total", *LEVELS]
    conds = list(s["condition"])
    vals = {c: [s[s.condition == c]["pct"].iloc[0], *(s[s.condition == c][f"{lv}_pct"].iloc[0] for lv in LEVELS)]
            for c in conds}
    vals["humans"] = [humans[c].mean() for c in cols]
    labels = {"humans": f"humans (mean, n={len(humans)})"}
    fig, ax = plt.subplots(figsize=(7, 4))
    _bars(ax, ["Total", *(lv.capitalize() for lv in LEVELS)], [*conds, "humans"], vals, labels)
    _style(ax)
    ax.set_title(_title(title, scores), loc="left", color=INK, pad=24)
    return _save(fig, path)


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    if matplotlib.get_backend().lower() == "agg":   # headless: free memory; inline shows it
        plt.close(fig)
    return fig
