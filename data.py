"""Construct the six evaluation groups from the original benchmark releases."""
import csv
import json
import random
from collections import Counter
from dataclasses import dataclass


@dataclass
class Question:
    id: str
    dataset: str
    text: str
    references: list
    multiple_choice: bool = False


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def hle_rows(path):
    import pyarrow.parquet as pq

    columns = ["id", "question", "answer", "answer_type", "partition", "image"]
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=32):
        for row in batch.to_pylist():
            if not row["image"]:
                yield row


def load_questions(root):
    items = list(questions(root))
    sizes = Counter(q.dataset for q in items)
    expected = {"simpleqa_verified": 1000, "nq": 1000, "hq": 1000, "gpqa_diamond": 198,
                "HLE-K": 381, "HLE-R": 347}
    if sizes != expected or len({q.id for q in items}) != len(items):
        raise ValueError(f"Check dataset versions and splits: {sizes}")
    return items


def questions(root):
    for ds, split in [("nq", "test"), ("hq", "dev")]:
        path = root / "QAPairs" / ds / f"{split}.jsonl"
        with path.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        for i in random.Random(42).sample(range(len(rows)), 1000):
            r = rows[i]
            answers = r["answer"] if isinstance(r["answer"], list) else [r["answer"]]
            yield Question(f"{ds}_{i}", ds, r["question"], answers)

    for i, r in enumerate(csv_rows(root / "simpleqa_verified.csv")):
        yield Question(f"simpleqa_verified_{i}", "simpleqa_verified", r["problem"], [r["answer"]])

    rng = random.Random(42)
    for i, r in enumerate(csv_rows(root / "gpqa_diamond.csv")):
        options = [r["Correct Answer"]] + [r[f"Incorrect Answer {j}"] for j in range(1, 4)]
        order = rng.sample(range(4), 4)
        choices = [f"{c}) {options[j]}" for c, j in zip("ABCD", order)]
        text = r["Question"] + "\n\n" + "\n".join(choices)
        yield Question(f"gpqa_diamond_{i}", "gpqa_diamond", text, ["ABCD"[order.index(0)]], True)

    for r in hle_rows(root / "hle.parquet"):
        ds = {"knowledge": "HLE-K", "reasoning": "HLE-R"}[r["partition"]]
        yield Question("hle_" + r["id"].removeprefix("hle_"), ds, r["question"],
                       [r["answer"]], r["answer_type"] == "multipleChoice")
