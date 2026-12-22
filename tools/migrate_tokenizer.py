#!/usr/bin/env python3
"""Inspect a local Vishtuti checkpoint and prepare a tokenizer-only candidate.

Dry-run by default. Never changes a checkpoint or writes model weights. The
candidate must NOT be loaded with the existing 32k model until a separate
versioned, trained embedding migration has been evaluated.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

BASE_VOCAB = 32000
BASE_CONTEXT = 1024
HIDDEN_SIZE = 768
MISSING_BYTES = 52
EXPECTED_PARAMS = 124668672
MATRIX_NAMES = ("model.embed_tokens.weight", "lm_head.weight")
SPECIALS = ("<|endoftext|>", "<|pad|>", "<|user|>", "<|assistant|>")


def bytelevel_map():
    """GPT-style reversible ByteLevel alphabet, ordered by raw byte."""
    kept = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    mapping = {byte: chr(byte) for byte in kept}
    extra = 0
    for byte in range(256):
        if byte not in mapping:
            mapping[byte] = chr(256 + extra)
            extra += 1
    return {byte: mapping[byte] for byte in range(256)}


def read_header(stream):
    """Read bounded safetensors header only, never load/execute tensor data."""
    size = stream.read(8)
    if len(size) != 8:
        raise ValueError("Missing safetensors header length")
    length = struct.unpack("<Q", size)[0]
    if not 2 <= length <= 16 * 1024 * 1024:
        raise ValueError("Invalid or oversized safetensors header")
    raw = stream.read(length)
    if len(raw) != length:
        raise ValueError("Truncated safetensors header")
    header = json.loads(raw)
    if not isinstance(header, dict):
        raise ValueError("Safetensors header must be an object")
    stream.seek(0, 2)
    data_size = stream.tell() - 8 - length
    return header, data_size, hashlib.sha256(raw).hexdigest()


def validate_model(config, header, data_size):
    expected = {"model_type": "llama", "vocab_size": BASE_VOCAB,
                "max_position_embeddings": BASE_CONTEXT, "hidden_size": HIDDEN_SIZE,
                "num_hidden_layers": 12, "tie_word_embeddings": False}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Incompatible model config: {key} must equal {value}")
    if config.get("eos_token_id") != 0 or config.get("pad_token_id") != 1:
        raise ValueError("Unexpected configured EOS/PAD IDs")
    for name in MATRIX_NAMES:
        tensor = header.get(name)
        if not isinstance(tensor, dict) or tensor.get("shape") != [BASE_VOCAB, HIDDEN_SIZE]:
            raise ValueError(f"Unexpected embedding/output shape: {name}")

    count = 0
    extents = []
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(tensor, dict):
            raise ValueError(f"Invalid tensor metadata: {name}")
        shape = tensor.get("shape")
        if not isinstance(shape, list) or any(type(x) is not int or x < 1 for x in shape):
            raise ValueError(f"Invalid tensor shape: {name}")
        # The five audited checkpoints contain float matrices/tensors only.
        elements = math.prod(shape)
        bytes_per_element = {"F32": 4, "F16": 2, "BF16": 2}.get(tensor.get("dtype"))
        if bytes_per_element is None:
            raise ValueError(f"Unsupported tensor dtype: {name}")
        offsets = tensor.get("data_offsets")
        if (not isinstance(offsets, list) or len(offsets) != 2 or
                any(type(x) is not int for x in offsets)):
            raise ValueError(f"Invalid tensor offsets: {name}")
        start, end = offsets
        if not 0 <= start < end <= data_size or end - start != elements * bytes_per_element:
            raise ValueError(f"Tensor extent does not match shape/file: {name}")
        extents.append((start, end, name))
        count += elements
    # Safetensors data must be packed contiguously; reject aliases, gaps and
    # trailing data. This validates header extents, not the tensor contents.
    cursor = 0
    for start, end, name in sorted(extents):
        if start != cursor:
            raise ValueError(f"Overlapping or non-contiguous tensor extent: {name}")
        cursor = end
    if cursor != data_size:
        raise ValueError("Tensor extents do not cover the full data section")
    if count != EXPECTED_PARAMS:
        raise ValueError(f"Unexpected parameter count: {count}")
    return count


def build_tokenizer_candidate(tokenizer, tokenizer_config):
    if not isinstance(tokenizer, dict) or not isinstance(tokenizer_config, dict):
        raise ValueError("Tokenizer and tokenizer config must be objects")
    model = tokenizer.get("model")
    if not isinstance(model, dict):
        raise ValueError("Tokenizer model must be an object")
    if model.get("type") != "BPE" or model.get("unk_token") is not None or model.get("byte_fallback"):
        raise ValueError("Expected the known no-fallback BPE tokenizer")
    pre_tokenizer = tokenizer.get("pre_tokenizer")
    if not isinstance(pre_tokenizer, dict) or pre_tokenizer.get("type") != "ByteLevel":
        raise ValueError("Unexpected tokenizer pre-tokenizer")
    vocab, merges = model.get("vocab"), model.get("merges")
    if not isinstance(vocab, dict) or len(vocab) != BASE_VOCAB or not isinstance(merges, list):
        raise ValueError("Expected 32,000-entry vocabulary and merge list")
    if any(type(i) is not int for i in vocab.values()) or set(vocab.values()) != set(range(BASE_VOCAB)):
        raise ValueError("Old vocabulary IDs are not the expected contiguous range")
    for index, name in enumerate(SPECIALS):
        if vocab.get(name) != index:
            raise ValueError(f"Unexpected special token ID: {name}")
    added_tokens = tokenizer.get("added_tokens", [])
    if not isinstance(added_tokens, list):
        raise ValueError("Added tokens must be a list")
    for token in added_tokens:
        if (not isinstance(token, dict) or not isinstance(token.get("content"), str)
                or type(token.get("id")) is not int or vocab.get(token["content"]) != token["id"]):
            raise ValueError("Added token ID conflicts with vocabulary")
    decoder = tokenizer.get("decoder")
    if decoder is not None and (not isinstance(decoder, dict) or decoder.get("type") != "ByteLevel"):
        raise ValueError("Unexpected existing decoder")
    missing = [(byte, char) for byte, char in bytelevel_map().items() if char not in vocab]
    if len(missing) != MISSING_BYTES:
        raise ValueError(f"Expected exactly 52 missing ByteLevel mappings; found {len(missing)}")

    candidate = copy.deepcopy(tokenizer)
    new_vocab = candidate["model"]["vocab"]
    additions = []
    for index, (byte, char) in enumerate(missing, BASE_VOCAB):
        new_vocab[char] = index
        additions.append({"byte": byte, "char": char, "id": index})
    if any(new_vocab[token] != idx for token, idx in vocab.items()):
        raise ValueError("Existing token IDs changed")
    if candidate["model"]["merges"] != merges:
        raise ValueError("Legacy merge ordering changed")
    if candidate.get("decoder") is None:
        candidate["decoder"] = {"type": "ByteLevel", "add_prefix_space": True,
                                "trim_offsets": True, "use_regex": True}
    # Prevent serialized backend truncation from silently clipping input.
    candidate["truncation"] = None
    tc = copy.deepcopy(tokenizer_config)
    tc["model_max_length"] = BASE_CONTEXT
    tc["max_length"] = BASE_CONTEXT
    return candidate, tc, additions


def read_json(path):
    raw = path.read_bytes()
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object: {path.name}")
    return result, hashlib.sha256(raw).hexdigest()


def inspect_checkpoint(directory):
    config, config_hash = read_json(directory / "config.json")
    tokenizer, tokenizer_hash = read_json(directory / "tokenizer.json")
    tc, tc_hash = read_json(directory / "tokenizer_config.json")
    with (directory / "model.safetensors").open("rb") as stream:
        header, size, header_hash = read_header(stream)
    count = validate_model(config, header, size)
    candidate, candidate_config, additions = build_tokenizer_candidate(tokenizer, tc)
    manifest = {
        "status": "UNTRAINED_TOKENIZER_ONLY_INCOMPATIBLE_WITH_ORIGINAL_WEIGHTS",
        "checkpoint_name": directory.name,
        "source_hashes": {"config_sha256": config_hash, "tokenizer_sha256": tokenizer_hash,
                          "tokenizer_config_sha256": tc_hash,
                          "safetensors_header_sha256": header_hash},
        "source_weight_hash_scope": "header only; tensor bytes not read",
        "source_parameters": count,
        "source_matrices": {name: header[name]["shape"] for name in MATRIX_NAMES},
        "source_vocab_size": BASE_VOCAB,
        "candidate_vocab_size": BASE_VOCAB + MISSING_BYTES,
        "context": BASE_CONTEXT,
        "source_backend_truncation": tokenizer.get("truncation"),
        "candidate_backend_truncation": None,
        "added_byte_mappings": additions,
        "old_ids_unchanged": True,
        "merges_unchanged": True,
        "weights_written": False,
        "training_performed": False,
        "requires_versioned_embedding_and_lm_head_expansion_training_and_evaluation": True,
    }
    return candidate, candidate_config, manifest


def validate_destination(source, output):
    if output.is_symlink():
        raise ValueError("Candidate output must not be a symbolic link")
    source, output = source.resolve(), output.resolve()
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("Candidate output must be separate from the input checkpoint")
    if output.exists():
        raise ValueError("Candidate output already exists; refusing overwrite")
    if not output.parent.is_dir():
        raise ValueError("Candidate parent directory must already exist")
    return output


def write_candidate(source, output, tokenizer, config, manifest):
    output = validate_destination(source, output)
    output.mkdir(exist_ok=False)
    # Incomplete writes are never marked as complete: manifest is written last.
    for name, data in (("tokenizer.json", tokenizer), ("tokenizer_config.json", config),
                       ("UNTRAINED_TOKENIZER_ONLY.json", manifest)):
        with (output / name).open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Existing directory containing config/tokenizer/tokenizer_config/model.safetensors")
    parser.add_argument("--output", type=Path, help="Separate new directory for tokenizer-only output")
    parser.add_argument("--write-tokenizer", action="store_true",
                        help="Explicitly write candidate tokenizer JSON; default is inspection/dry-run")
    args = parser.parse_args(argv)
    if args.write_tokenizer and args.output is None:
        parser.error("--write-tokenizer requires --output")
    try:
        source = args.checkpoint.resolve(strict=True)
        if args.output is not None:
            validate_destination(source, args.output)
        tokenizer, config, manifest = inspect_checkpoint(source)
        if args.write_tokenizer:
            write_candidate(source, args.output, tokenizer, config, manifest)
        print(json.dumps({"mode": "tokenizer-only-write" if args.write_tokenizer else "dry-run",
                          **manifest}, ensure_ascii=False, indent=2))
    except (OSError, ValueError, TypeError, KeyError) as e:
        print(f"Migration refused: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
