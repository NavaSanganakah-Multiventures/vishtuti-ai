"""Read-only, local safetensors evaluation of a generated arithmetic partition."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re

TO_ASCII = str.maketrans("०१२३४५६७८९", "0123456789")
STOP_MARKERS = ("\n### END",)


def exact_number(answer: str, expected: int) -> bool:
    """Only an exact integer answer, allowing Unicode digits and surrounding space."""
    if not isinstance(answer, str) or type(expected) is not int:
        return False
    value = answer.translate(TO_ASCII).strip()
    return bool(re.fullmatch(r"[0-9]+", value)) and value == str(expected)


def decoder_repair_needed(tokenizer_config: dict) -> bool:
    """Repair only the observed legacy ByteLevel tokenizer with no saved decoder."""
    pre = tokenizer_config.get("pre_tokenizer")
    return tokenizer_config.get("decoder") is None and isinstance(pre, dict) and pre.get("type") == "ByteLevel"


def trim_terminating_eos(ids: list[int], eos_token_id: int | list[int] | None) -> list[int]:
    """Remove configured EOS and any later padding by ID, not decoded spelling."""
    if eos_token_id is None:
        return ids
    stops = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id)
    for i, token in enumerate(ids):
        if token in stops:
            return ids[:i]
    return ids


def decode_completion(tokenizer, ids: list[int], eos_token_id, style: str) -> tuple[str, bool]:
    """A number at the length cap without EOS/known END is not a completed answer."""
    trimmed = trim_terminating_eos(ids, eos_token_id)
    terminated = len(trimmed) < len(ids)
    answer = tokenizer.decode(trimmed, skip_special_tokens=False)
    for marker in (STOP_MARKERS if style in {"saved-chat-template", "legacy-v6"} else ()):
        if marker in answer:
            answer = answer.split(marker, 1)[0]
            terminated = True
    return answer, terminated


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_eval(manifest_path: Path, split: str) -> list[dict]:
    """Verify exact manifest hashes and require evaluation/, never a training split."""
    if split not in {"validation", "test"}:
        raise ValueError("only validation or test may be used for evaluation")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("generator") != "foundation_arithmetic-v1":
        raise ValueError("unsupported manifest")
    entry = manifest["files"][split]
    if entry["filename"] != f"evaluation/{split}.jsonl":
        raise ValueError("unexpected evaluation path")
    root = manifest_path.parent.resolve()
    path = root / entry["filename"]
    if not path.resolve().is_relative_to(root):
        raise ValueError("evaluation path escapes the dataset directory")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError("evaluation file hash mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != entry["rows"] or not rows:
        raise ValueError("evaluation row count mismatch")
    groups = set()
    for row in rows:
        if row.get("split") != split or row.get("group_id") in groups:
            raise ValueError("invalid split or duplicate group")
        groups.add(row["group_id"])
        if not exact_number(row["answer"], row["expected_integer"]):
            raise ValueError("invalid numeric reference")
    return rows


def format_prompt(question: str, style: str, system: str | None = None) -> str:
    if style == "legacy-v6":
        if not system:
            raise ValueError("legacy-v6 requires the exact historical system prompt")
        return f"### SYSTEM:\n{system}\n### USER:\n{question}\n### ASSISTANT:\n"
    if style == "native-markers-hypothesis":
        return f"<|user|>{question}<|assistant|>"
    if style == "plain-qa-hypothesis":
        return f"प्रश्न: {question}\nउत्तर: "
    raise ValueError("unknown prompt style")


def summarize(rows: list[dict]) -> dict:
    by = Counter()
    correct = Counter()
    for row in rows:
        key = (row["operation"], row["language"])
        by[key] += 1
        correct[key] += int(row["exact"])
    return {"total": len(rows), "exact": sum(correct.values()),
            "by_operation_language": [
                {"operation": op, "language": lang, "total": by[op, lang], "exact": correct[op, lang]}
                for op, lang in sorted(by)]}


def evaluate(checkpoint: Path, manifest: Path, output: Path, *, split: str, style: str,
             system: str | None, max_new_tokens: int, per_cell: int | None) -> dict:
    if output.exists():
        raise FileExistsError(output)
    if not checkpoint.is_dir() or any(not (checkpoint / f).is_file() for f in ("config.json", "tokenizer.json", "model.safetensors")):
        raise ValueError("local checkpoint must contain config, tokenizer and model.safetensors")
    cfg = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "llama" or cfg.get("auto_map"):
        raise ValueError("only standard local Llama checkpoints supported")
    if not 1 <= max_new_tokens <= 256:
        raise ValueError("max_new_tokens must be 1 to 256")
    rows = load_eval(manifest, split)
    if per_cell is not None:
        if per_cell < 1:
            raise ValueError("invalid per-cell limit")
        selected = []
        counters = Counter()
        for row in rows:
            k = row["operation"], row["language"]
            if counters[k] < per_cell:
                selected.append(row)
                counters[k] += 1
        rows = selected
    if style != "legacy-v6" and system is not None:
        raise ValueError("system prompt file is only supported for legacy-v6")
    if style != "saved-chat-template":
        format_prompt("test", style, system)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from tokenizers import Tokenizer, decoders
    from transformers import LlamaForCausalLM, PreTrainedTokenizerFast
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    tokenizer_json = json.loads((checkpoint / "tokenizer.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    repaired_decoder = decoder_repair_needed(tokenizer_json)
    if repaired_decoder:
        tokenizer.decoder = decoders.ByteLevel()
    tokenizer.no_truncation()
    template_tokenizer = None
    if style == "saved-chat-template":
        template_tokenizer = PreTrainedTokenizerFast.from_pretrained(checkpoint, local_files_only=True)
        if not template_tokenizer.chat_template:
            raise ValueError("checkpoint has no saved chat template")
    if tokenizer.get_vocab_size() != cfg["vocab_size"]:
        raise ValueError("tokenizer and checkpoint vocabulary mismatch")
    context = int(cfg["max_position_embeddings"])
    model = LlamaForCausalLM.from_pretrained(checkpoint, local_files_only=True,
                                           use_safetensors=True, dtype=torch.float32).eval()
    if model.get_input_embeddings().weight.shape[0] != cfg["vocab_size"]:
        raise ValueError("embedding/tokenizer mismatch")
    evaluated = []
    for row in rows:
        if style == "saved-chat-template":
            messages = [{"role": "user", "content": row["question"]}]
            prompt = template_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = format_prompt(row["question"], style, system)
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        if tokenizer.decode(ids, skip_special_tokens=False) != prompt:
            raise ValueError("lossy prompt encoding; checkpoint cannot be evaluated faithfully")
        if len(ids) + max_new_tokens > context:
            raise ValueError("input plus requested completion exceeds the actual model context")
        x = torch.tensor([ids], dtype=torch.long)
        with torch.inference_mode():
            y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False,
                               max_new_tokens=max_new_tokens, repetition_penalty=1.1,
                               eos_token_id=model.config.eos_token_id, pad_token_id=model.config.pad_token_id)
        answer, terminated = decode_completion(tokenizer, y[0, len(ids):].tolist(),
                                               model.config.eos_token_id, style)
        numeric_match = exact_number(answer, row["expected_integer"])
        evaluated.append({"group_id": row["group_id"], "operation": row["operation"],
                          "language": row["language"], "question": row["question"],
                          "expected": row["expected_integer"], "answer": answer,
                          "terminated": terminated, "numeric_match": numeric_match,
                          "exact": terminated and numeric_match})
    report = {"checkpoint": str(checkpoint), "checkpoint_sha256": {name: sha256_file(checkpoint / name)
              for name in ("config.json", "tokenizer.json", "model.safetensors")},
              "data_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
              "split": split, "format": style, "max_new_tokens": max_new_tokens, "per_cell": per_cell,
              "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest() if system else None,
              "historical_training_overlap": "unknown", "legacy_bytelevel_decoder_repaired": repaired_decoder,
              "summary": summarize(evaluated), "answers": evaluated}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="new local report path")
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--style", choices=["saved-chat-template", "legacy-v6", "native-markers-hypothesis", "plain-qa-hypothesis"], required=True)
    p.add_argument("--system-prompt-file", type=Path)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--per-cell", type=int, help="limit sample count per operation/language, diagnostic only")
    a = p.parse_args()
    system = a.system_prompt_file.read_text(encoding="utf-8") if a.system_prompt_file else None
    result = evaluate(a.checkpoint, a.manifest, a.output, split=a.split, style=a.style,
                      system=system, max_new_tokens=a.max_new_tokens, per_cell=a.per_cell)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
