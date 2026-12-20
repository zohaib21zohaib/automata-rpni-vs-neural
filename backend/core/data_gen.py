"""Abbadingo-style labelled dataset generation with 2x and 5x length-generalization test splits."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Dict, List, Optional, Set, Tuple

from .dfa import ALPHABET, DFA


@dataclass
class DatasetBundle:
    """Container for disjoint training, standard test, 2x length test, and 5x length test splits."""

    dfa: DFA
    train: List[Tuple[str, int]]
    test_standard: List[Tuple[str, int]]
    test_2x: List[Tuple[str, int]]
    test_5x: List[Tuple[str, int]]
    max_train_len: int

    @property
    def train_pos(self) -> List[str]:
        return [s for s, y in self.train if y == 1]

    @property
    def train_neg(self) -> List[str]:
        return [s for s, y in self.train if y == 0]

    def stats(self) -> Dict[str, Any]:
        def _split_stats(items: List[Tuple[str, int]]) -> Dict[str, Any]:
            pos = sum(1 for _, y in items if y == 1)
            neg = len(items) - pos
            lengths = [len(s) for s, _ in items]
            return {
                "total": len(items),
                "positive": pos,
                "negative": neg,
                "min_len": min(lengths) if lengths else 0,
                "max_len": max(lengths) if lengths else 0,
                "avg_len": round(sum(lengths) / len(lengths), 2) if lengths else 0.0,
            }

        # Build length histogram across splits
        max_len_all = max(
            [len(s) for s, _ in (self.train + self.test_standard + self.test_2x + self.test_5x)],
            default=0,
        )
        length_buckets: Dict[int, Dict[str, int]] = {}
        for split_name, items in [
            ("train", self.train),
            ("test_standard", self.test_standard),
            ("test_2x", self.test_2x),
            ("test_5x", self.test_5x),
        ]:
            for s, _ in items:
                L = len(s)
                if L not in length_buckets:
                    length_buckets[L] = {
                        "length": L,
                        "train": 0,
                        "test_standard": 0,
                        "test_2x": 0,
                        "test_5x": 0,
                    }
                length_buckets[L][split_name] += 1

        histogram = [length_buckets[L] for L in sorted(length_buckets.keys())]

        return {
            "max_train_len": self.max_train_len,
            "max_len_observed": max_len_all,
            "train": _split_stats(self.train),
            "test_standard": _split_stats(self.test_standard),
            "test_2x": _split_stats(self.test_2x),
            "test_5x": _split_stats(self.test_5x),
            "length_histogram": histogram,
            "sample_positive": [s for s in self.train_pos[:12]],
            "sample_negative": [s for s in self.train_neg[:12]],
        }


def _random_string(rng: random.Random, min_len: int, max_len: int) -> str:
    length = rng.randint(min_len, max_len)
    return "".join(rng.choice(ALPHABET) for _ in range(length))


def _sample_unique_strings(
    rng: random.Random,
    count: int,
    min_len: int,
    max_len: int,
    exclude: Set[str],
    include_short_exhaustive_up_to: int = -1,
) -> List[str]:
    """Sample up to `count` unique binary strings in [min_len, max_len] not in `exclude`."""
    selected: List[str] = []
    seen = set(exclude)

    if include_short_exhaustive_up_to >= 0:
        # Include empty string & very short strings first for Abbadingo prefix coverage
        short_pool: List[str] = []
        for length in range(min_len, min(include_short_exhaustive_up_to, max_len) + 1):
            for i in range(1 << length):
                s = format(i, f"0{length}b") if length > 0 else ""
                if s not in seen:
                    short_pool.append(s)
        rng.shuffle(short_pool)
        for s in short_pool:
            if len(selected) >= count:
                break
            seen.add(s)
            selected.append(s)

    # Calculate theoretical upper bound of distinct strings in range
    total_possible = 0
    for L in range(min_len, max_len + 1):
        total_possible += 1 << L
        if total_possible >= count + len(seen) + 500:
            break

    max_attempts = max(count * 30, 5000)
    attempts = 0
    while len(selected) < count and attempts < max_attempts and len(seen) < total_possible:
        attempts += 1
        s = _random_string(rng, min_len, max_len)
        if s not in seen:
            seen.add(s)
            selected.append(s)

    exclude.update(selected)
    return selected


def generate_abbadingo_dataset(
    dfa: DFA,
    train_size: int = 250,
    test_size: int = 400,
    max_train_len: Optional[int] = None,
    seed: Optional[int] = None,
) -> DatasetBundle:
    """
    Generate an Abbadingo-style dataset from `dfa`:
    - `train`: `train_size` unique strings up to length `max_train_len`
      (includes short prefixes for structural coverage).
    - `test_standard`: `test_size` unseen strings up to length `max_train_len`.
    - `test_2x`: `test_size` unseen strings of length `[2 * max_train_len, 2 * max_train_len + 2]`.
    - `test_5x`: `test_size` unseen strings of length `[5 * max_train_len, 5 * max_train_len + 2]`.
    """
    rng = random.Random(seed)
    n_states = max(2, len(dfa.states))
    # Guarantee enough unique binary strings for disjoint train + test_standard
    min_space_len = int(math.ceil(math.log2(max(4, 2 * (train_size + test_size) + 1))))
    if max_train_len is None:
        # Abbadingo formula: ceil(2 * log2(n)) + 4, expanded if needed to avoid exhaustion
        max_train_len = max(8, min_space_len, min(15, int(math.ceil(2 * math.log2(n_states))) + 4))
    elif (1 << (max_train_len + 1)) - 1 < train_size + test_size:
        max_train_len = int(math.ceil(math.log2(train_size + test_size + 32)))

    used: Set[str] = set()

    # Sample the 7 root prefixes (length <= 2) first so prefix-slicing (train[:sz]) preserves root coverage
    root_core = _sample_unique_strings(
        rng,
        count=min(train_size, 7),
        min_len=0,
        max_len=min(2, max_train_len),
        exclude=used,
        include_short_exhaustive_up_to=2,
    )
    remaining_needed = max(0, train_size - len(root_core))
    short_limit = 3 if train_size >= 60 else -1
    tail_strs = _sample_unique_strings(
        rng,
        count=remaining_needed,
        min_len=0,
        max_len=max_train_len,
        exclude=used,
        include_short_exhaustive_up_to=short_limit,
    )
    rng.shuffle(tail_strs)
    train_strs = root_core + tail_strs
    # Mix root_core into the leading window so small prefix slices (e.g. N=50) always contain them
    lead_window = min(len(train_strs), 35)
    lead_part = train_strs[:lead_window]
    rng.shuffle(lead_part)
    train_strs[:lead_window] = lead_part

    test_std_strs = _sample_unique_strings(
        rng,
        count=test_size,
        min_len=0,
        max_len=max_train_len,
        exclude=used,
    )

    len_2x = 2 * max_train_len
    test_2x_strs = _sample_unique_strings(
        rng,
        count=test_size,
        min_len=len_2x,
        max_len=len_2x + 2,
        exclude=used,
    )

    len_5x = 5 * max_train_len
    test_5x_strs = _sample_unique_strings(
        rng,
        count=test_size,
        min_len=len_5x,
        max_len=len_5x + 2,
        exclude=used,
    )

    def _label(strings: List[str]) -> List[Tuple[str, int]]:
        return [(s, 1 if dfa.accepts(s) else 0) for s in strings]

    return DatasetBundle(
        dfa=dfa,
        train=_label(train_strs),
        test_standard=_label(test_std_strs),
        test_2x=_label(test_2x_strs),
        test_5x=_label(test_5x_strs),
        max_train_len=max_train_len,
    )
