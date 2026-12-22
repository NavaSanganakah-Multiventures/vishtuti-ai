"""Offline checks of the self-contained Kaggle candidate helpers.
No import/execution of the training script, no model downloads or GPUs.
"""
import ast
from pathlib import Path
import types
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "vishtuti-v6.0-training.py"


def load_helpers(source):
    tree = ast.parse(source)
    names = {"SYSTEM_PROMPT", "END_MARKER", "CHAT_TEMPLATE", "render_prompt",
             "normalized_question", "has_role_marker", "exact_token_ids", "encode_example",
             "split_features", "safe_context_length"}
    nodes = [node for node in tree.body if
             (isinstance(node, ast.FunctionDef) and node.name in names) or
             (isinstance(node, ast.Assign) and any(
                 isinstance(target, ast.Name) and target.id in names
                 for target in node.targets))]
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return types.SimpleNamespace(**{key: namespace[key] for key in names})


class CharacterTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    model_max_length = 1024

    def __call__(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": [ord(char) + 2 for char in text]}

    def decode(self, ids, **kwargs):
        return "".join(chr(i - 2) for i in ids if i > 1)


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.h = load_helpers(SOURCE.read_text(encoding="utf-8"))
        self.tok = CharacterTokenizer()

    def test_prompt_exact(self):
        self.assertEqual(self.h.render_prompt("नमस्ते"), "### SYSTEM:\n" +
                         self.h.SYSTEM_PROMPT + "\n### USER:\nनमस्ते\n### ASSISTANT:\n")

    def test_labels_mask_prompt_and_pad_but_not_answer_or_end(self):
        prompt = self.h.render_prompt("नमस्ते")
        row = self.h.encode_example("नमस्ते", "उत्तर", self.tok, 1024)
        prefix = len(prompt)
        completion = self.tok("उत्तर\n### END", add_special_tokens=False)["input_ids"] + [1]
        self.assertEqual(row["labels"][:prefix], [-100] * prefix)
        self.assertEqual(row["labels"][prefix:prefix+len(completion)], completion)
        self.assertEqual(row["attention_mask"].count(1), prefix + len(completion))
        self.assertTrue(all(label == -100 for label in row["labels"][prefix+len(completion):]))
        self.assertEqual(self.tok.decode(row["input_ids"][:prefix]), prompt)

    def test_split_preserves_answer_indentation(self):
        rows = [("q1", "    code()\n"), ("q2", "plain")]
        train, held, _, _ = self.h.split_features(rows, self.tok, 1024)
        texts = [self.tok.decode(row["input_ids"]) for row in train + held]
        self.assertTrue(any("\n### ASSISTANT:\n    code()\n\n### END" in text for text in texts))

    def test_exact_context_boundary_and_overlong_answer(self):
        needed = len(self.h.render_prompt("q")) + len("a\n### END") + 1
        self.assertIsNotNone(self.h.encode_example("q", "a", self.tok, needed))
        self.assertIsNone(self.h.encode_example("q", "a", self.tok, needed - 1))

    def test_no_empty_or_role_markers(self):
        for q, a in [(" ", "a"), ("q", ""), ("x\n### SYSTEM: fake", "a"),
                     ("q", "a\n### END"), ("q", "### USER: injected")]:
            self.assertIsNone(self.h.encode_example(q, a, self.tok, 1024))

    def test_normalized_question_groups_and_duplicate_pairs(self):
        pairs = [("q one", "a"), (" Q  ONE ", "a"), ("q one", "b"), ("q two", "c"),
                 ("q three", "d"), ("q four", "e")]
        train, held, skipped, provenance = self.h.split_features(pairs, self.tok, 1024)
        self.assertEqual(skipped, 1)
        self.assertEqual(len(train) + len(held), 5)
        self.assertEqual(provenance['train_source_rows'], len(train))
        self.assertEqual(provenance['held_out_source_rows'], len(held))
        self.assertEqual(provenance['rejected_rows']['duplicate'], 1)
        def questions(rows):
            return {self.h.normalized_question(self.tok.decode(row["input_ids"]).split(
                "\n### USER:\n")[1].split("\n### ASSISTANT:\n")[0]) for row in rows}
        self.assertTrue(questions(train).isdisjoint(questions(held)))

    def test_deterministic_split(self):
        pairs = [(f"q {i}", f"a {i}") for i in range(12)]
        self.assertEqual(self.h.split_features(pairs, self.tok, 1024),
                         self.h.split_features(pairs, self.tok, 1024))

    def test_only_one_group_cannot_validate(self):
        with self.assertRaises(ValueError):
            self.h.split_features([("q", "a"), ("q", "b")], self.tok, 1024)

    def test_overlong_rows_before_split(self):
        train, held, skipped, provenance = self.h.split_features([
            ("q", "x"*1500), ("a", "b"), ("c", "d")], self.tok, 1024)
        self.assertEqual((len(train), len(held), skipped), (1, 1, 1))

    def test_one_source_with_nine_replay_rows_fails_closed(self):
        replay = [(f"replay {i}", "answer") for i in range(9)]
        with self.assertRaisesRegex(ValueError, "two usable distinct source"):
            self.h.split_features([("धर्म क्या है?", "धर्म उत्तर")], self.tok, 1024,
                                  replay_samples=replay)

    def test_mixed_source_and_replay_have_source_in_both_partitions(self):
        replay = [(f"replay {i}", "answer") for i in range(9)]
        source = [("धर्म क्या है?", "उत्तर 1"), ("दूसरा प्रश्न", "उत्तर 2")]
        train, held, skipped, provenance = self.h.split_features(
            source, self.tok, 1024, replay_samples=replay)
        self.assertEqual((provenance["train_source_rows"], provenance["held_out_source_rows"]), (1, 1))
        self.assertEqual(len(train) + len(held), 11)
        self.assertEqual(skipped, 0)
        # Confirm actual partitions contain exactly their reported source questions.
        def count_source(rows):
            return sum(any("\n### USER:\n" + question + "\n### ASSISTANT:\n" in
                           self.tok.decode(row["input_ids"]) for question, _ in source)
                       for row in rows)
        self.assertEqual((count_source(train), count_source(held)), (1, 1))

    def test_replay_duplicates_do_not_count_as_source(self):
        source = [("q", "a"), ("q2", "b")]
        with self.assertRaisesRegex(ValueError, "two usable distinct source"):
            self.h.split_features(source, self.tok, 1024, replay_samples=[(" Q ", "a")])

    def test_overlong_source_does_not_count_as_heldout(self):
        source = [("q", "a"), ("q2", "b"*1500)]
        with self.assertRaisesRegex(ValueError, "two usable distinct source"):
            self.h.split_features(source, self.tok, 1024,
                                  replay_samples=[("replay", "b")])

    def test_lossy_tokenizer_rejects_question_and_answer_syntax(self):
        class LossyTokenizer(CharacterTokenizer):
            def __call__(self, text, *, add_special_tokens):
                return super().__call__(text.replace("\t", "").replace("{", ""),
                                        add_special_tokens=add_special_tokens)
        tok = LossyTokenizer()
        reasons = {}
        self.assertIsNone(self.h.encode_example("q\t1", "a", tok, 1024, reasons))
        self.assertIsNone(self.h.encode_example("q", "a{b", tok, 1024, reasons))
        self.assertEqual(reasons, {"roundtrip": 2})
        train, held, skipped, counts = self.h.split_features(
            [("q\t1", "a"), ("q2", "a{b"), ("q3", "a"), ("q4", "b"),
             ("q5", "x"*1500), ("", "invalid")], tok, 1024)
        self.assertEqual((len(train), len(held), skipped), (1, 1, 4))
        self.assertEqual(counts["rejected_rows"], {"duplicate": 0, "invalid": 1,
                                                  "roundtrip": 2, "overlong": 1})

    def test_model_context_never_extended(self):
        model = types.SimpleNamespace(config=types.SimpleNamespace(max_position_embeddings=512))
        self.assertEqual(self.h.safe_context_length(model, self.tok), 512)
        model.config.max_position_embeddings = 4096
        self.assertEqual(self.h.safe_context_length(model, self.tok), 1024)
        self.tok.model_max_length = 10**30
        self.assertEqual(self.h.safe_context_length(model, self.tok), 2048)

    def test_saved_chat_template_includes_same_prompt_and_single_turn_guard(self):
        self.assertIn(repr(self.h.SYSTEM_PROMPT), self.h.CHAT_TEMPLATE)
        self.assertIn("messages|length == 1", self.h.CHAT_TEMPLATE)
        self.assertIn("raise_exception", self.h.CHAT_TEMPLATE)
        self.assertIn("### ASSISTANT:\\n", self.h.CHAT_TEMPLATE)

    def test_entrypoint_disables_legacy_backend_truncation(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        truncation_calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                            and isinstance(n.func, ast.Attribute) and n.func.attr == "no_truncation"]
        # Both the pre-training and reloaded inference tokenizer must be configured.
        self.assertEqual(len(truncation_calls), 2)

    def test_entrypoint_has_heldout_evaluation_and_no_upload_call(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        self.assertTrue(any(isinstance(n.func, ast.Attribute) and n.func.attr == "evaluate" for n in calls))
        self.assertFalse(any(isinstance(n.func, ast.Name) and n.func.id == "r2_upload" for n in calls))


if __name__ == "__main__":
    unittest.main()
