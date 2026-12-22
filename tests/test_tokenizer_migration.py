"""Offline fixtures for the tokenizer-only migration CLI, no model download."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import unittest
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[1] / "tools" / "migrate_tokenizer.py"
spec = importlib.util.spec_from_file_location("migrate_tokenizer", MODULE)
migration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(migration)


def tokenizer_fixture():
    chars = list(migration.bytelevel_map().values())[52:]
    vocab = {token: index for index, token in enumerate(migration.SPECIALS)}
    for char in chars:
        vocab[char] = len(vocab)
    while len(vocab) < migration.BASE_VOCAB:
        token = f"__fixture_multichar_{len(vocab)}"
        vocab[token] = len(vocab)
    return {"model": {"type": "BPE", "vocab": vocab, "merges": [["a", "b"]],
                      "unk_token": None, "byte_fallback": False},
            "pre_tokenizer": {"type": "ByteLevel"},
            "added_tokens": [{"content": v, "id": i} for i, v in enumerate(migration.SPECIALS)],
            "decoder": None, "truncation": {"max_length": 512}}


def model_fixture():
    config = {"model_type": "llama", "vocab_size": 32000,
              "hidden_size": 768, "num_hidden_layers": 12,
              "max_position_embeddings": 1024, "tie_word_embeddings": False,
              "pad_token_id": 1, "eos_token_id": 0}
    matrix_elements = 32000 * 768
    nbytes = matrix_elements * 4
    rest = migration.EXPECTED_PARAMS - 2 * matrix_elements
    total_data_size = 2*nbytes + rest*4
    header = {
        migration.MATRIX_NAMES[0]: {"shape": [32000, 768], "dtype": "F32",
                                    "data_offsets": [0, nbytes]},
        migration.MATRIX_NAMES[1]: {"shape": [32000, 768], "dtype": "F32",
                                    "data_offsets": [nbytes, 2 * nbytes]},
        "fixture.rest": {"shape": [rest], "dtype": "F32",
                         "data_offsets": [2*nbytes, total_data_size]},
    }
    return config, header, total_data_size


class MigrationTests(unittest.TestCase):
    def test_bytelevel_alphabet(self):
        mapping = migration.bytelevel_map()
        self.assertEqual((len(mapping), len(set(mapping.values()))), (256, 256))
        self.assertEqual(mapping[ord("{")], "{")
        self.assertNotEqual(mapping[9], "\t")

    def test_append_only_and_context(self):
        old = tokenizer_fixture()
        tc = {"model_max_length": 10**30, "max_length": 512}
        candidate, config, added = migration.build_tokenizer_candidate(old, tc)
        self.assertEqual(len(added), 52)
        self.assertEqual([entry["id"] for entry in added], list(range(32000, 32052)))
        self.assertEqual(len(old["model"]["vocab"]), 32000)
        self.assertEqual(len(candidate["model"]["vocab"]), 32052)
        self.assertTrue(all(candidate["model"]["vocab"][k] == v for k,v in old["model"]["vocab"].items()))
        self.assertEqual(candidate["model"]["merges"], old["model"]["merges"])
        self.assertEqual(candidate["added_tokens"], old["added_tokens"])
        self.assertEqual(candidate["decoder"]["type"], "ByteLevel")
        self.assertIsNone(candidate["truncation"])
        self.assertEqual(config["model_max_length"], 1024)
        self.assertEqual(config["max_length"], 1024)
        self.assertEqual(tc["max_length"], 512)

    def test_reject_unknown_or_noncontiguous_vocab(self):
        old = tokenizer_fixture()
        old["model"]["vocab"]["<|pad|>"] = 0
        with self.assertRaisesRegex(ValueError, "contiguous"):
            migration.build_tokenizer_candidate(old, {})
        old = tokenizer_fixture()
        old["model"]["byte_fallback"] = True
        with self.assertRaisesRegex(ValueError, "no-fallback"):
            migration.build_tokenizer_candidate(old, {})

    def test_reject_wrong_missing_byte_count(self):
        old = tokenizer_fixture()
        replace = next(k for k in old["model"]["vocab"] if k.startswith("__fixture"))
        removed_id = old["model"]["vocab"].pop(replace)
        old["model"]["vocab"][migration.bytelevel_map()[0]] = removed_id
        with self.assertRaisesRegex(ValueError, "exactly 52"):
            migration.build_tokenizer_candidate(old, {})

    def test_model_shape_and_count(self):
        config, header, size = model_fixture()
        self.assertEqual(migration.validate_model(config, header, size), 124668672)
        header["lm_head.weight"]["shape"] = [32052, 768]
        with self.assertRaisesRegex(ValueError, "shape"):
            migration.validate_model(config, header, size)

    def test_reject_tied_or_extended_model(self):
        config, header, size = model_fixture()
        config["tie_word_embeddings"] = True
        with self.assertRaisesRegex(ValueError, "tie_word_embeddings"):
            migration.validate_model(config, header, size)
        config["tie_word_embeddings"] = False
        config["max_position_embeddings"] = 2048
        with self.assertRaisesRegex(ValueError, "max_position_embeddings"):
            migration.validate_model(config, header, size)

    def test_reject_overlapping_matrix_extents(self):
        config, header, size = model_fixture()
        header["lm_head.weight"]["data_offsets"] = header["model.embed_tokens.weight"]["data_offsets"]
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            migration.validate_model(config, header, size)

    def test_reject_incomplete_nonmatrix_extent(self):
        config, header, size = model_fixture()
        del header["fixture.rest"]["data_offsets"]
        with self.assertRaisesRegex(ValueError, "offsets"):
            migration.validate_model(config, header, size)
        config, header, size = model_fixture()
        header["fixture.rest"]["data_offsets"][1] += 4
        with self.assertRaisesRegex(ValueError, "extent"):
            migration.validate_model(config, header, size)
        config, header, size = model_fixture()
        with self.assertRaisesRegex(ValueError, "full data"):
            migration.validate_model(config, header, size + 4)

    def test_malformed_tokenizer_objects_refused_cleanly(self):
        for key, value in [("decoder", "ByteLevel"), ("model", []),
                           ("pre_tokenizer", "ByteLevel"), ("added_tokens", [{}]),
                           ("added_tokens", "bad")]:
            old = tokenizer_fixture()
            old[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                migration.build_tokenizer_candidate(old, {})

    def test_header_only_parser(self):
        raw = json.dumps({"x": {"shape": [1]}}).encode()
        stream = io.BytesIO(struct.pack("<Q", len(raw)) + raw + b"data")
        header, size, digest = migration.read_header(stream)
        self.assertEqual((header["x"]["shape"], size, len(digest)), ([1], 4, 64))
        with self.assertRaisesRegex(ValueError, "oversized"):
            migration.read_header(io.BytesIO(struct.pack("<Q", 2**40)))
        with self.assertRaisesRegex(ValueError, "Truncated"):
            migration.read_header(io.BytesIO(struct.pack("<Q", 40) + b"{}"))

    def test_output_path_guards(self):
        source = Path.cwd()
        for path in [source, source / "tokenizer-candidate", source.parent]:
            with self.assertRaisesRegex(ValueError, "separate"):
                migration.validate_destination(source, path)
        # Existing output outside the input is rejected regardless of content.
        with self.assertRaises(ValueError):
            migration.validate_destination(source / "nonexistent-input", source.parent)

    def test_default_cli_does_not_write(self):
        with patch.object(migration, "inspect_checkpoint", return_value=({}, {}, {"status": "UNTRAINED"})), \
                patch.object(migration, "write_candidate") as write, contextlib.redirect_stdout(io.StringIO()) as stdout:
            result = migration.main(["--checkpoint", str(Path.cwd())])
        self.assertEqual(result, 0)
        self.assertEqual(json.loads(stdout.getvalue())["mode"], "dry-run")
        write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
