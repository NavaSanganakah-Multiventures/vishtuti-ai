#!/usr/bin/env python3
"""Local UNTRAINED embedding-alignment candidate, never a production release.

Requires local PyTorch, Transformers, tokenizers and safetensors. Dry-run
performs read-only CPU verification in memory. Writing requires explicit
--write-weights, a separate output directory and matching tokenizer-only
candidate from migrate_tokenizer.py. No training or network upload.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import migrate_tokenizer as migration

TARGET_VOCAB = migration.BASE_VOCAB + migration.MISSING_BYTES
PROBE_TEXTS = ("नमस्ते। संस्कृतम्। Hello!", "2 + 3 = 5")


def require_matching_candidate(directory, expected_tokenizer, expected_config, expected_manifest):
    files = (
        ("tokenizer.json", expected_tokenizer),
        ("tokenizer_config.json", expected_config),
        ("UNTRAINED_TOKENIZER_ONLY.json", expected_manifest),
    )
    for name, expected in files:
        observed, _ = migration.read_json(directory / name)
        if observed != expected:
            raise ValueError(f"Tokenizer-only candidate does not match source lineage: {name}")


def digest_tensor(tensor, torch):
    """Hash exact contiguous CPU bytes without dtype conversion."""
    contiguous = tensor.detach().cpu().contiguous()
    raw = contiguous.view(torch.uint8).numpy().tobytes()
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
            "sha256": hashlib.sha256(raw).hexdigest()}


def state_signature(state, torch, old_matrix_rows=False):
    result = {}
    for name, tensor in state.items():
        if old_matrix_rows and name in migration.MATRIX_NAMES:
            tensor = tensor[:migration.BASE_VOCAB]
        result[name] = digest_tensor(tensor, torch)
    return result


def require_same_signature(expected, actual):
    if expected.keys() != actual.keys():
        raise ValueError("Model tensor keys changed")
    changed = [name for name in expected if expected[name] != actual[name]]
    if changed:
        raise ValueError(f"Original tensor content/shape/dtype changed: {changed[:5]}")


def require_exact_logit_bytes(before, after, torch, max_difference):
    if digest_tensor(before, torch) != digest_tensor(after, torch):
        raise ValueError(f"Old vocabulary logits are not bit-exact for probe; max abs diff={max_difference}")


def aggregate_signature(signature):
    return hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()


def run_alignment(source, candidate_tokenizer):
    # Enforce offline/CPU before importing the model libraries.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from safetensors import safe_open
    from tokenizers import Tokenizer
    from transformers import LlamaForCausalLM

    torch.set_num_threads(3)
    with (source / "model.safetensors").open("rb") as stream:
        header, _, _ = migration.read_header(stream)
    dtypes = {tensor["dtype"] for name, tensor in header.items() if name != "__metadata__"}
    if len(dtypes) != 1:
        raise ValueError("Mixed source tensor dtypes not supported; refusing conversion")
    actual_dtype = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}.get(next(iter(dtypes)))
    if actual_dtype is None:
        raise ValueError("Unsupported source dtype")
    with safe_open(str(source / "model.safetensors"), framework="pt", device="cpu") as weights:
        original = {name: digest_tensor(weights.get_tensor(name), torch) for name in weights.keys()}
    model = LlamaForCausalLM.from_pretrained(
        str(source), local_files_only=True, use_safetensors=True, dtype=actual_dtype).cpu().eval()
    require_same_signature(original, state_signature(model.state_dict(), torch))
    if model.config.max_position_embeddings != migration.BASE_CONTEXT:
        raise ValueError("Model context changed while loading")

    source_tokenizer, _ = migration.read_json(source / "tokenizer.json")
    # Preserve original IDs/merges but explicitly disable legacy truncation
    # and repair decoder only to compare old representable probe strings.
    source_tokenizer["decoder"] = candidate_tokenizer["decoder"]
    source_tokenizer["truncation"] = None
    old_tok = Tokenizer.from_str(json.dumps(source_tokenizer, ensure_ascii=False))
    new_tok = Tokenizer.from_str(json.dumps(candidate_tokenizer, ensure_ascii=False))
    old_ids = []
    old_logits = []
    with torch.inference_mode():
        for text in PROBE_TEXTS:
            ids = old_tok.encode(text, add_special_tokens=False).ids
            if not ids or ids != new_tok.encode(text, add_special_tokens=False).ids:
                raise ValueError("Old probe token IDs changed")
            if old_tok.decode(ids, skip_special_tokens=False) != text:
                raise ValueError("Probe is not losslessly representable in old tokenizer")
            if max(ids) >= migration.BASE_VOCAB or len(ids) > migration.BASE_CONTEXT:
                raise ValueError("Probe exceeds original vocabulary/context")
            tensor = torch.tensor([ids], dtype=torch.long)
            logits = model(tensor, use_cache=False).logits.detach()
            if not torch.isfinite(logits).all().item():
                raise ValueError("Original model probe contains nonfinite logits")
            old_ids.append(tensor)
            old_logits.append(logits)

    with torch.no_grad():
        input_mean = model.get_input_embeddings().weight.detach().float().mean(dim=0).to(actual_dtype)
        output_mean = model.get_output_embeddings().weight.detach().float().mean(dim=0).to(actual_dtype)
        model.resize_token_embeddings(TARGET_VOCAB, mean_resizing=False)
        for matrix, mean in ((model.get_input_embeddings().weight, input_mean),
                             (model.get_output_embeddings().weight, output_mean)):
            if list(matrix.shape) != [TARGET_VOCAB, migration.HIDDEN_SIZE] or matrix.dtype != actual_dtype:
                raise ValueError("Resized matrix shape/dtype is not expected")
            tail = matrix[migration.BASE_VOCAB:]
            tail.copy_(mean.expand_as(tail))
            if not torch.equal(tail, mean.expand_as(tail)):
                raise ValueError("New rows did not match their original matrix mean")
    require_same_signature(original, state_signature(model.state_dict(), torch, old_matrix_rows=True))
    if model.config.vocab_size != TARGET_VOCAB or model.config.max_position_embeddings != migration.BASE_CONTEXT:
        raise ValueError("Unexpected resized model config")

    differences = []
    with torch.inference_mode():
        for ids, before in zip(old_ids, old_logits):
            after = model(ids, use_cache=False).logits.detach()[..., :migration.BASE_VOCAB]
            if not torch.isfinite(after).all().item():
                raise ValueError("Aligned model probe contains nonfinite logits")
            difference = (after.float() - before.float()).abs().max().item()
            differences.append(difference)
            # Numeric equality alone treats +0.0 and -0.0 as equal.
            require_exact_logit_bytes(before, after, torch, difference)
    evidence = {
        "original_tensor_sha256": aggregate_signature(original),
        "original_tensor_count": len(original),
        "all_original_tensors_bit_exact": True,
        "old_embedding_and_output_rows_bit_exact": True,
        "new_rows_count_per_matrix": migration.MISSING_BYTES,
        "new_rows_initialization": "independent original input/output matrix mean",
        "old_probe_count": len(old_ids),
        "old_probe_max_absolute_logit_differences": differences,
        "old_probe_logits_bit_exact": True,
        "source_dtype": str(actual_dtype),
        "context": migration.BASE_CONTEXT,
        "vocab_before": migration.BASE_VOCAB,
        "vocab_after": TARGET_VOCAB,
    }
    return model, evidence, torch


def write_verified_candidate(source, output, model, tokenizer, config, manifest, torch):
    from safetensors import safe_open
    output = migration.validate_destination(source, output)
    output.mkdir(exist_ok=False)
    # Save only the in-memory aligned model, with no training or generation.
    expected = state_signature(model.state_dict(), torch)
    model.save_pretrained(str(output), safe_serialization=True, max_shard_size="10GB")
    with safe_open(str(output / "model.safetensors"), framework="pt", device="cpu") as weights:
        saved = {name: digest_tensor(weights.get_tensor(name), torch) for name in weights.keys()}
    require_same_signature(expected, saved)
    saved_config, _ = migration.read_json(output / "config.json")
    if saved_config["vocab_size"] != TARGET_VOCAB or saved_config["max_position_embeddings"] != migration.BASE_CONTEXT:
        raise ValueError("Saved config is not the verified candidate config")
    manifest = {**manifest, "weights_written": True,
                "saved_tensor_sha256": aggregate_signature(saved)}
    # Manifest written last: a partial write is never a verified candidate.
    for name, data in (("tokenizer.json", tokenizer), ("tokenizer_config.json", config),
                       ("UNTRAINED_ALIGNED_CANDIDATE.json", manifest)):
        with (output / name).open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer-candidate", type=Path,
                        help="Optional prior tokenizer-only directory; mandatory for explicit weight output")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--write-weights", action="store_true")
    args = parser.parse_args(argv)
    if args.write_weights and (args.output is None or args.tokenizer_candidate is None):
        parser.error("--write-weights requires --output and --tokenizer-candidate")
    try:
        source = args.checkpoint.resolve(strict=True)
        if args.output is not None:
            migration.validate_destination(source, args.output)
        tokenizer, config, tokenizer_manifest = migration.inspect_checkpoint(source)
        if args.tokenizer_candidate is not None:
            require_matching_candidate(args.tokenizer_candidate, tokenizer, config, tokenizer_manifest)
        model, verification, torch = run_alignment(source, tokenizer)
        manifest = {"status": "UNTRAINED_ALIGNED_CANDIDATE_DO_NOT_DEPLOY",
                    "mode": "dry-run", "weights_written": False, "training_performed": False,
                    "tokenizer_lineage": tokenizer_manifest, "verification": verification,
                    "new_token_quality_verified": False}
        if args.write_weights:
            manifest["mode"] = "local-write-only"
            manifest = write_verified_candidate(source, args.output, model, tokenizer, config, manifest, torch)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError) as exc:
        print(f"Alignment refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
