"""Answer grading and matched evaluation across depths and effort levels."""
import csv
import json
import re
from collections import defaultdict
from statistics import fmean

from prompts import JUDGE

QA_SAMPLES = 10
GRID = [(d, e) for d in (1, 2, 3, 5) for e in ("low", "high", "xhigh")]
GPT_GRID = [(1, e) for e in ("low", "medium", "high")]
GRIDS = {"varloop": GRID, "qwen": [(1, "off"), (1, "on")], "gpt20": GPT_GRID, "gpt120": GPT_GRID}
NAMES = {"simpleqa_verified": "SimpleQA", "nq": "NQ", "hq": "HotpotQA",
         "gpqa_diamond": "GPQA", "HLE-K": "HLE-K", "HLE-R": "HLE-R"}


def valid(score):
    return type(score) in (int, float) and 0 <= score <= 1


def target(row, protocol):
    return fmean(row["qa"]) if protocol == "pre" else row["post_correct"]


def judge(q, answer, complete):
    if q.multiple_choice:
        return int(answer.upper() == q.references[0].strip().upper())
    text = JUDGE.format(question=q.text, model_answer=answer,
                        ground_truth_answers=json.dumps(q.references, ensure_ascii=False))
    for attempt, budget in enumerate((4096, 4096, 8192, 16384)):
        params = dict(temperature=0, reasoning_effort="low", max_tokens=budget)
        if attempt:
            params["structured_outputs"] = {"choice": ["<correct>0</correct>", "<correct>1</correct>"]}
        content, _, finish = complete(text, **params)
        match = re.fullmatch(r"\s*<correct>([01])</correct>\s*", content)
        if finish == "stop" and match:
            return int(match[1])
    raise ValueError(f"Invalid judge output for {q.id}")


def stage(pairs):
    """Evaluate one protocol on the shared questions. All metrics are percentages."""
    bins = [0.] * 10
    groups = defaultdict(lambda: [0., 0.])
    n = len(pairs)
    confidence = 0.
    # Each query contributes the fraction of its ten labels in each class.
    for y, c in pairs:
        confidence += c
        bins[min(9, int(c * 10))] += c - y
        groups[c][0] += 1 - y
        groups[c][1] += y

    # A correct answer wins against lower scores and ties count half.
    neg = pos = wins = 0.
    for c in sorted(groups):
        a, b = groups[c]
        wins += b * (neg + a / 2)
        neg += a
        pos += b

    right = sum(y for y, c in pairs)
    wrong = sum(1 - y for y, c in pairs)
    return dict(
        acc=100 * fmean(y for y, c in pairs),
        conf=100 * confidence / n,
        ece=100 * sum(map(abs, bins)) / n,
        auroc=100 * wins / (neg * pos) if neg and pos else None,
        gap=100 * sum(bins) / n,
        right=100 * sum(y * c for y, c in pairs) / right if right else None,
        wrong=100 * sum((1 - y) * c for y, c in pairs) / wrong if wrong else None,
    )


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(scores, model="varloop"):
    """Match within one model across both protocols and every configuration."""
    grid = GRIDS[model]
    if set(scores) != set(grid):
        raise ValueError(f"Incomplete or unexpected configurations for {model}")
    groups = defaultdict(dict)
    for cfg, rows in scores.items():
        for r in rows:
            records = groups[r["dataset"]].setdefault(cfg, {})
            if r["id"] in records or len(r["qa"]) != QA_SAMPLES:
                raise ValueError("Duplicate question or incomplete QA samples")
            if any(y not in (0, 1) for y in (*r["qa"], r["post_correct"])):
                raise ValueError(f"Invalid grade for {r['id']}")
            records[r["id"]] = r

    output = []
    for ds, configs in groups.items():
        if configs.keys() != scores.keys():
            raise ValueError(f"Missing configuration for {ds}")
        first = configs[grid[0]]
        if any(rows.keys() != first.keys() for rows in configs.values()):
            raise ValueError(f"Inconsistent question sets for {ds}")
        ids = sorted(
            q for q in first
            if all(valid(rows[q][s]) for rows in configs.values() for s in ("pre", "post"))
        )
        if not ids:
            raise ValueError(f"No shared valid questions for {ds}")

        for depth, effort in grid:
            raw = configs[depth, effort]
            if model == "varloop":
                row = dict(dataset=NAMES[ds], depth=depth, effort=effort)
            else:
                row = dict(model=model, effort=effort, dataset=ds)
            row.update(n=len(ids), used=len(raw))
            for s in ("pre", "post"):
                metrics = stage([(target(raw[q], s), raw[q][s]) for q in ids])
                if model == "varloop":
                    # Appendix A uses the full set for accuracy and coverage.
                    metrics["all"] = 100 * fmean(target(r, s) for r in raw.values())
                    metrics["valid"] = 100 * sum(valid(r[s]) for r in raw.values()) / len(raw)
                    tok = s + "_tokens"
                    base = sum(first[q][tok] for q in ids)
                    tokens = sum(raw[q][tok] for q in ids)
                    metrics["cost"] = (depth + 1) / 2 * tokens / base if base else None
                row.update({f"{s}_{key}": value for key, value in metrics.items()})
            output.append(row)
    return output


def write_results(root, scores, model):
    rows = aggregate(scores, model)
    if model != "varloop":
        write_csv(root / "metrics.csv", rows)
        return

    write_csv(root / "matched.csv", rows)
    means = []
    for depth, effort in GRID:
        group = [r for r in rows if (r["depth"], r["effort"]) == (depth, effort)]
        row = dict(depth=depth, effort=effort, n=sum(r["n"] for r in group))
        for s in ("pre", "post"):
            for metric in ("acc", "conf", "ece", "auroc", "cost"):
                key = f"{s}_{metric}"
                values = [r[key] for r in group]
                row[key] = fmean(values) if None not in values else None
        means.append(row)
    write_csv(root / "means.csv", means)
    print("Shared questions:", means[0]["n"])
