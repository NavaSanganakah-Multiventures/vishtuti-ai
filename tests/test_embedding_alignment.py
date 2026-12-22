"""Offline contract tests for explicit local embedding alignment (no ML dependency)."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
try:
    import align_embeddings as alignment
finally:
    sys.path.pop(0)


class AlignmentTests(unittest.TestCase):
    def test_signature_keys_and_contents(self):
        old = {"a": {"shape": [2], "dtype": "float32", "sha256": "same"}}
        alignment.require_same_signature(old, dict(old))
        with self.assertRaisesRegex(ValueError, "keys changed"):
            alignment.require_same_signature(old, {"b": old["a"]})
        with self.assertRaisesRegex(ValueError, "content/shape/dtype"):
            alignment.require_same_signature(old, {"a": {**old["a"], "sha256": "changed"}})

    def test_logit_digest_rejects_signed_zero_difference(self):
        # torch.equal considers -0.0 and +0.0 equal; use actual byte fingerprints.
        import hashlib
        import struct
        mock_signatures = [
            {"shape": [1], "dtype": "float32", "sha256": hashlib.sha256(struct.pack("<f", 0.0)).hexdigest()},
            {"shape": [1], "dtype": "float32", "sha256": hashlib.sha256(struct.pack("<f", -0.0)).hexdigest()},
        ]
        with patch.object(alignment, "digest_tensor", side_effect=mock_signatures):
            with self.assertRaisesRegex(ValueError, "not bit-exact"):
                alignment.require_exact_logit_bytes(object(), object(), None, 0.0)
        with patch.object(alignment, "digest_tensor", return_value=mock_signatures[0]):
            alignment.require_exact_logit_bytes(object(), object(), None, 0.0)

    def test_aggregate_signature_is_order_independent(self):
        self.assertEqual(alignment.aggregate_signature({"a": 1, "b": 2}),
                         alignment.aggregate_signature({"b": 2, "a": 1}))
        self.assertNotEqual(alignment.aggregate_signature({"a": 1}),
                            alignment.aggregate_signature({"a": 2}))

    def test_candidate_lineage_exact_match_required(self):
        expected = {"vocab": 32052}
        config = {"model_max_length": 1024}
        manifest = {"status": "UNTRAINED", "source_hashes": {"tokenizer_sha256": "abc"}}
        with patch.object(alignment.migration, "read_json",
                          side_effect=[(expected, "hash"), (config, "hash"), (manifest, "hash")]):
            alignment.require_matching_candidate(Path.cwd(), expected, config, manifest)
        with patch.object(alignment.migration, "read_json",
                          side_effect=[(expected, "hash"), (config, "hash"), ({**manifest, "source_hashes": {}}, "hash")]):
            with self.assertRaisesRegex(ValueError, "does not match"):
                alignment.require_matching_candidate(Path.cwd(), expected, config, manifest)

    def test_cli_default_dryrun_never_writes(self):
        with patch.object(alignment.migration, "inspect_checkpoint", return_value=({}, {}, {"status": "UNTRAINED"})), \
                patch.object(alignment, "run_alignment", return_value=(object(), {"all_original_tensors_bit_exact": True}, None)), \
                patch.object(alignment, "write_verified_candidate") as write, contextlib.redirect_stdout(io.StringIO()) as stdout:
            result = alignment.main(["--checkpoint", str(Path.cwd())])
        self.assertEqual(result, 0)
        write.assert_not_called()
        manifest = json.loads(stdout.getvalue())
        self.assertEqual(manifest["mode"], "dry-run")
        self.assertFalse(manifest["weights_written"])
        self.assertFalse(manifest["training_performed"])
        self.assertFalse(manifest["new_token_quality_verified"])

    def test_write_flag_requires_both_explicit_paths(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            alignment.main(["--checkpoint", str(Path.cwd()), "--write-weights"])
        self.assertEqual(error.exception.code, 2)

    def test_invalid_output_refused_before_model_loading(self):
        with patch.object(alignment, "run_alignment") as run, contextlib.redirect_stderr(io.StringIO()):
            result = alignment.main(["--checkpoint", str(Path.cwd()), "--output", str(Path.cwd())])
        self.assertEqual(result, 2)
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
