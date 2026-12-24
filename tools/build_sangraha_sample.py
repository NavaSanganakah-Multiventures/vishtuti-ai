"""Build a small vetted TEXT sample from downloaded AI4Bharat Sangraha shards.

Input: local verified-config parquet shards for hin/san/eng (downloaded from
huggingface.co/datasets/ai4bharat/sangraha at the recorded revision).
Output: approved-source JSONL with exactly {text, source_ref, group_id} rows
for tools/prepare_text_corpus.py. No network access in this script; the
DuckDB CLI (https://duckdb.org) reads the parquet shards locally.

Filters (conservative, deterministic):
- length 300..30000 chars, no reserved special-token spellings
- no replacement/control characters (except tab/newline)
- script dominance: hi/san >=40% Devanagari among letters; eng >=80% ASCII letters
- alphabetical ratio >=0.30 (rejects tables/number garbage)
- exact dedup on NFC-normalized text; common-prefix near-dup guard
Selection: evenly spaced stride over the filtered pool (deterministic).
"""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
import unicodedata
from pathlib import Path

SPECIALS = ["<|endoftext|>", "<|pad|>", "<|bos|>", "<|system|>", "<|user|>", "<|assistant|>"]
REVISION = "8b813c3"


def fetch_rows(parquet: Path, limit: int, reservoir: int = 0) -> list[dict]:
    if reservoir:
        # Deterministic reservoir sample across the whole shard (avoids
        # source-order bias of a plain LIMIT). Length filtering in Python.
        query = (
            f"SELECT doc_id, type, text FROM read_parquet('{parquet.as_posix()}') "
            f"USING SAMPLE {reservoir} ROWS (reservoir, 42)"
        )
    else:
        query = (
            f"SELECT doc_id, type, text FROM read_parquet('{parquet.as_posix()}') "
            f"WHERE length(text) BETWEEN 300 AND 30000 LIMIT {limit}"
        )
    proc = subprocess.run(["duckdb", "-no-agent", "-json", "-c", query],
                          capture_output=True, text=True, check=False, timeout=1800)
    if proc.returncode != 0:
        raise RuntimeError(f"duckdb failed for {parquet}: {proc.stderr[-500:]}")
    return json.loads(proc.stdout or "[]")


def script_ok(text: str, lang: str) -> bool:
    alpha = [c for c in text if c.isalpha()]
    if not alpha:
        return False
    if lang in ("hin", "san"):
        deva = sum(1 for c in alpha if "\u0900" <= c <= "\u097f")
        return deva / len(alpha) >= 0.40
    ascii_alpha = sum(1 for c in alpha if ord(c) < 128)
    return ascii_alpha / len(alpha) >= 0.80


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hin", required=True, type=Path)
    ap.add_argument("--san", required=True, type=Path)
    ap.add_argument("--eng", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rows-per-lang", type=int, default=1200)
    ap.add_argument("--fetch-limit", type=int, default=40000)
    ap.add_argument("--reservoir", type=int, default=0,
                    help="If >0, reservoir-sample this many rows across the whole shard (seed 42) instead of LIMIT")
    args = ap.parse_args()
    if args.out.exists():
        print(f"output exists, refusing to overwrite: {args.out}", file=sys.stderr)
        return 2

    selected_all: list[dict] = []
    stats: dict[str, dict] = {}
    for lang in ("hin", "san", "eng"):
        rows = fetch_rows(getattr(args, lang), args.fetch_limit, args.reservoir)
        rejected = collections.Counter()
        pool: list[dict] = []
        seen_text: set[str] = set()
        seen_prefix: set[str] = set()
        for row in rows:
            text = unicodedata.normalize("NFC", str(row.get("text") or "")).strip()
            doc_id = str(row.get("doc_id") or "").strip()
            if not text or not doc_id:
                rejected["empty"] += 1
                continue
            if not (300 <= len(text) <= 30000):
                rejected["length"] += 1
                continue
            if any(tok in text for tok in SPECIALS):
                rejected["special_token"] += 1
                continue
            if "\ufffd" in text or any(ord(c) < 32 and c not in "\n\t\r" for c in text):
                rejected["control_or_replacement"] += 1
                continue
            letters = sum(1 for c in text if c.isalpha())
            if letters / max(len(text), 1) < 0.30:
                rejected["low_alpha_ratio"] += 1
                continue
            if not script_ok(text, lang):
                rejected["script"] += 1
                continue
            key = text
            if key in seen_text:
                rejected["exact_dup"] += 1
                continue
            prefix = text[:240]
            if prefix in seen_prefix:
                rejected["prefix_dup"] += 1
                continue
            seen_text.add(key)
            seen_prefix.add(prefix)
            pool.append({"text": text, "doc_id": doc_id})

        if len(pool) > args.rows_per_lang:
            step = len(pool) / args.rows_per_lang
            chosen = [pool[int(i * step)] for i in range(args.rows_per_lang)]
        else:
            chosen = pool
        source_ref = f"ai4bharat-sangraha-verified-{lang}-{REVISION}"
        chars = 0
        for item in chosen:
            chars += len(item["text"])
            selected_all.append({
                "text": item["text"],
                "source_ref": source_ref,
                "group_id": item["doc_id"],
            })
        stats[lang] = {
            "fetched": len(rows),
            "pool_after_filters": len(pool),
            "selected": len(chosen),
            "selected_chars": chars,
            "rejected": dict(sorted(rejected.items())),
        }
        print(f"{lang}: fetched={len(rows)} pool={len(pool)} selected={len(chosen)} chars={chars}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as fh:
        for row in selected_all:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "source": "ai4bharat/sangraha verified config",
        "revision": REVISION,
        "license": "CC-BY-4.0 (dataset card tag; underlying source rights remain per-source, operator review recorded)",
        "rows_per_lang_target": args.rows_per_lang,
        "total_rows": len(selected_all),
        "per_lang": stats,
    }
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
