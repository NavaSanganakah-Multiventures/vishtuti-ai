"""Streaming segment index for scratch pretraining.

Reproduces token_segments() semantics exactly (same spans, same order)
without materializing every segment's token list in host memory:

- index_segments(): one pass over rows; keeps only (record_id, start, end,
  row_index) metadata per segment. Token lists are discarded after spans
  are computed.
- shuffled_order(): random.Random(seed).shuffle depends only on the list
  length, so shuffling metadata indices yields the identical permutation
  as shuffling the old token-carrying segment list.
- iter_segment_tokens(): re-tokenizes a row on demand (small LRU cache)
  and yields (record_id, start, end, tokens[start:end]) slices.

The tokenizer is duck-typed: encode(text, add_special_tokens=False).ids
and decode(ids) must roundtrip exactly, as token_segments() requires.
"""
from __future__ import annotations

import random
from collections import OrderedDict

SPECIALS_COUNT = 6  # BOS/EOS/PAD/system/user/assistant reserved ids are < 6


def _doc_tokens(text, tokenizer):
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if not ids or tokenizer.decode(ids, skip_special_tokens=False) != text:
        raise ValueError("Text fails exact tokenizer roundtrip")
    if any(i < SPECIALS_COUNT for i in ids):
        raise ValueError("Text includes special IDs")
    return [2] + ids + [0]


def segment_spans(token_count: int, length: int) -> list[tuple[int, int]]:
    """Spans exactly as token_segments(): overlap-by-one slicing."""
    spans = []
    start = 0
    while start < token_count - 1:
        end = min(token_count, start + length)
        spans.append((start, end))
        start = end - 1
    return spans


def index_segments(rows, tokenizer, length):
    """Metadata-only segment index in token_segments() order.

    rows: sequence of (record_id, text). Returns list of
    (record_id, start, end, row_index) tuples.
    """
    index = []
    for row_index, (rid, text) in enumerate(rows):
        tokens = _doc_tokens(text, tokenizer)
        for start, end in segment_spans(len(tokens), length):
            index.append((rid, start, end, row_index))
    if not index:
        raise ValueError("No usable token segments")
    return index


def shuffled_order(count: int, seed: int) -> list[int]:
    order = list(range(count))
    random.Random(seed).shuffle(order)
    return order


class SegmentStreamer:
    """Yield segment token slices for metadata entries, tokenizing on demand."""

    def __init__(self, rows, tokenizer, cache_size=8):
        self.rows = rows
        self.tokenizer = tokenizer
        self.cache_size = cache_size
        self._cache: OrderedDict[int, list[int]] = OrderedDict()

    def _tokens_for(self, row_index):
        hit = self._cache.pop(row_index, None)
        if hit is not None:
            self._cache[row_index] = hit
            return hit
        tokens = _doc_tokens(self.rows[row_index][1], self.tokenizer)
        self._cache[row_index] = tokens
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return tokens

    def iter_tokens(self, metadata):
        for rid, start, end, row_index in metadata:
            yield rid, start, end, self._tokens_for(row_index)[start:end]


def first_segments_with_count(rows, tokenizer, length, limit):
    """First `limit` segments in doc order plus the total segment count.

    Tokenizes each row once; segment token lists are kept only for the
    first `limit` segments (validation use). Total count is computed
    arithmetically from token counts, matching token_segments length.
    """
    chosen = []
    total = 0
    for row_index, (rid, text) in enumerate(rows):
        tokens = _doc_tokens(text, tokenizer)
        spans = segment_spans(len(tokens), length)
        total += len(spans)
        for start, end in spans:
            if len(chosen) < limit:
                chosen.append((rid, start, end, tokens[start:end]))
    if total == 0:
        raise ValueError("No usable token segments")
    return chosen, total
