"""Deterministic arithmetic seed data; no model calls, no uploads."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

LANGUAGES = ("hi", "sa", "en")
OPERATIONS = ("add", "subtract", "multiply", "divide")
COUNTS = {"train": 60, "validation": 10, "test": 10}
DEVANAGARI = str.maketrans("0123456789", "०१२३४५६७८९")
TO_ASCII = str.maketrans("०१२३४५६७८९", "0123456789")
SYMBOLS = {"add": "+", "subtract": "−", "multiply": "×", "divide": "÷"}
TEMPLATES = {
    "hi": ("{expr} का उत्तर केवल संख्या में लिखिए।",
           "गणना कीजिए: {expr} = ?", "{expr} का परिणाम क्या है?"),
    "sa": ("गणयतु: {expr} = ?", "{expr} इत्यस्य उत्तरं लिखतु।",
           "अस्य प्रश्नस्य संख्यात्मकम् उत्तरं ददातु: {expr}"),
    "en": ("Calculate {expr}. Give the number only.",
           "What is {expr}?", "Solve: {expr} = ?"),
}


def relation(operation: str, a: int, b: int) -> tuple[int, int, int]:
    """a and b are sorted positive base operands; inverse forms share a family."""
    if operation == "add":
        return a, b, a + b
    if operation == "subtract":
        return a + b, b, a
    if operation == "multiply":
        return a, b, a * b
    if operation == "divide":
        return a * b, b, a
    raise ValueError("unsupported operation")


def generate(seed: int = 20261222) -> dict[str, list[dict]]:
    """One row per arithmetic family; no inverse/reversed family crosses a split."""
    rng = random.Random(seed)
    result: dict[str, list[dict]] = {x: [] for x in COUNTS}
    pools = {
        "add": [(a, b) for a in range(2, 100) for b in range(a, 100)],
        "multiply": [(a, b) for a in range(2, 36) for b in range(a, 36)],
    }
    for pool in pools.values():
        rng.shuffle(pool)
    for split, count in COUNTS.items():
        for op in OPERATIONS:
            family = "add" if op in ("add", "subtract") else "multiply"
            for lang in LANGUAGES:
                for index in range(count):
                    a, b = pools[family].pop()
                    lhs, rhs, answer = relation(op, a, b)
                    digits = "devanagari" if lang in ("hi", "sa") and index % 2 == 0 else "ascii"
                    expr = f"{lhs} {SYMBOLS[op]} {rhs}"
                    reply = str(answer)
                    if digits == "devanagari":
                        expr = expr.translate(DEVANAGARI)
                        reply = reply.translate(DEVANAGARI)
                    template = TEMPLATES[lang][index % len(TEMPLATES[lang])]
                    result[split].append({
                        "question": template.format(expr=expr),
                        "answer": reply,
                        "source": "deterministic integer arithmetic",
                        "split": split,
                        "language": lang,
                        "operation": op,
                        "group_id": f"{family}:{a}:{b}",
                        "operands": [lhs, rhs],
                        "expected_integer": answer,
                        "digit_script": digits,
                    })
        rng.shuffle(result[split])
    validate(result)
    return result


def validate(data: dict[str, list[dict]]) -> None:
    if set(data) != set(COUNTS):
        raise ValueError("unexpected split names")
    seen_groups, seen_questions = set(), set()
    for split, count in COUNTS.items():
        rows = data[split]
        if len(rows) != count * len(LANGUAGES) * len(OPERATIONS):
            raise ValueError(f"wrong size: {split}")
        cells = Counter((r["operation"], r["language"]) for r in rows)
        if any(cells[op, lang] != count for op in OPERATIONS for lang in LANGUAGES):
            raise ValueError(f"unbalanced split: {split}")
        for r in rows:
            if r["split"] != split or r["group_id"] in seen_groups or r["question"] in seen_questions:
                raise ValueError("duplicate group or question, or split mismatch")
            seen_groups.add(r["group_id"])
            seen_questions.add(r["question"])
            family, a_s, b_s = r["group_id"].split(":")
            a, b = int(a_s), int(b_s)
            op = r["operation"]
            expected_family = "add" if op in ("add", "subtract") else "multiply"
            if family != expected_family or not 0 < a <= b:
                raise ValueError("invalid arithmetic family")
            lhs, rhs, answer = relation(op, a, b)
            expr = f"{lhs} {SYMBOLS[op]} {rhs}"
            if r["digit_script"] == "devanagari":
                expr = expr.translate(DEVANAGARI)
            if r["question"] not in [x.format(expr=expr) for x in TEMPLATES[r["language"]]]:
                raise ValueError("prompt does not represent recorded arithmetic")
            if [lhs, rhs] != r["operands"] or answer != r["expected_integer"]:
                raise ValueError("arithmetic mismatch")
            if r["answer"].translate(TO_ASCII) != str(answer):
                raise ValueError("answer mismatch")


def write_dataset(output: Path, seed: int = 20261222) -> dict:
    """Output train and evaluation separately; refuse any existing directory."""
    rows = generate(seed)
    output.mkdir(parents=True, exist_ok=False)
    (output / "train").mkdir()
    (output / "evaluation").mkdir()
    manifest = {"generator": "foundation_arithmetic-v1", "seed": seed, "files": {},
                "historical_training_overlap": "unknown; disjoint within this generated set only",
                "usage": "Train only on train/train.jsonl. Never upload evaluation rows as training data."}
    for name, split in rows.items():
        path = output / ("train" if name == "train" else "evaluation") / (name + ".jsonl")
        content = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in split)
        path.write_text(content, encoding="utf-8", newline="\n")
        manifest["files"][name] = {"filename": str(path.relative_to(output)),
                                   "rows": len(split), "sha256": hashlib.sha256(content.encode()).hexdigest()}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True, help="new local directory")
    cli.add_argument("--seed", type=int, default=20261222)
    args = cli.parse_args()
    print(json.dumps(write_dataset(args.output, args.seed), ensure_ascii=False, indent=2))
