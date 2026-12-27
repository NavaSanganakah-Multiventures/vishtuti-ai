import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import segment_stream as ss
import train_scratch as ts


class FakeTokenizer:
    """Byte-level fake: ids are UTF-8 bytes (all >= 9), decode inverts."""

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=list(text.encode("utf-8")))

    def decode(self, ids, skip_special_tokens=False):
        return bytes(ids).decode("utf-8")


ROWS = [
    ("rid-a", "hello world from segment stream"),
    ("rid-b", "x"),
    ("rid-c", "abcdefghij" * 7),
    ("rid-d", "विदुर नीति सत्य"),
]


class SegmentStreamEquivalence(unittest.TestCase):
    def setUp(self):
        self.tok = FakeTokenizer()

    def test_index_matches_token_segments(self):
        for length in (4, 8, 16, 512):
            with self.subTest(length=length):
                old = ts.token_segments(ROWS, self.tok, length)
                index = ss.index_segments(ROWS, self.tok, length)
                self.assertEqual(
                    [(rid, s, e) for rid, s, e, _ in index],
                    [(rid, s, e) for rid, s, e, _tokens in old],
                )

    def test_shuffled_stream_matches_old_shuffle(self):
        length = 8
        old = ts.token_segments(ROWS, self.tok, length)
        random.Random(42).shuffle(old)
        index = ss.index_segments(ROWS, self.tok, length)
        ordered = [index[i] for i in ss.shuffled_order(len(index), 42)]
        streamed = list(ss.SegmentStreamer(ROWS, self.tok).iter_tokens(ordered))
        self.assertEqual(streamed, old)

    def test_first_segments_with_count(self):
        length = 8
        old = ts.token_segments(ROWS, self.tok, length)
        chosen, total = ss.first_segments_with_count(ROWS, self.tok, length, 3)
        self.assertEqual(total, len(old))
        self.assertEqual(chosen, old[:3])

    def test_spans_edge_cases(self):
        self.assertEqual(ss.segment_spans(2, 512), [(0, 2)])
        self.assertEqual(ss.segment_spans(10, 4), [(0, 4), (3, 7), (6, 10)])
        with self.assertRaises(ValueError):
            ss.index_segments([("rid", "")], self.tok, 8)


if __name__ == "__main__":
    unittest.main()
