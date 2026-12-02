"""
Fast (numpy) canonical encode2bit values of contiguous, masked and spaced k-mers.

A *pattern* is a string of '1' (sampled) and '0' (skipped) positions laid over a
window of len(pattern) bases (the span). For every window that holds only
A/C/G/T and does not cross a record boundary, the value is

    min(encode2bit(sample(window)), encode2bit(sample(rc(window))))

which is what the package computes, k-mer by k-mer, for

    kmer_split.py -k <span>               + kmer2hash.py -H encode2bit -s <'0' positions>
    kmer_split.py -k <weight> -g <A> <B>  + kmer2hash.py -H encode2bit   (gap patterns)

but without writing k-mers or hash tables to disk. A frame of
kmer_split.py --all-frames is a gap pattern inside a longer window (the
window_length and lead arguments of window_values and canonical_values).

A value of up to 32 used bases is a uint64. Up to 64 used bases (k-mers of
33-40 in the benchmark) it takes two 64-bit words and is stored as a 16-byte
big-endian string, which sorts like the number (the form of the 128-bit
murmur3 values of frame_query_benchmark.py). The functions below accept both.

minimizer_values gives the Kraken 2 minimizers of
    kmer_split.py -k <k> + kmer2hash.py -H encode2bit -m <l> 1 -O kraken2 [-s <zeros> [--mask-first]]
"""
import gzip
from typing import Optional

import numpy as np

from .hashing import KRAKEN2_TOGGLE_MASK

INVALID = 4  # code of N, IUPAC and other non-ACGT characters
WORD_BASES = 32  # 2 bits per base in a uint64
MAX_WEIGHT = 2 * WORD_BASES
WIDE_BYTES = 16  # a value of more than WORD_BASES bases: two big-endian words

_LUT = np.full(256, INVALID, dtype=np.uint8)
for _code, _base in enumerate(b"ACGT"):
    _LUT[_base] = _code
    _LUT[_base + 32] = _code  # lower case: kmer_split upper-cases every line


def read_fasta(path):
    """
    Return the bases of all records of a (gzipped) FASTA file as uint8 codes
    0-3 (A, C, G, T) and INVALID for anything else. Records are joined with an
    INVALID separator, so no window spans two records (as in kmer_split).
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    records, current = [], []
    with opener(path, "rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(b">"):
                if current:
                    records.append(b"".join(current))
                current = []
                continue
            current.append(line)
    if current:
        records.append(b"".join(current))
    return _LUT[np.frombuffer(b"N".join(records), dtype=np.uint8)]


def decode(codes):
    """ Inverse of read_fasta for one record: INVALID becomes 'N' """
    return np.frombuffer(b"ACGTN", dtype=np.uint8)[codes].tobytes().decode()


def parse_pattern(pattern):
    """ Positions of the sampled ('1') bases of a pattern """
    if not pattern or set(pattern) - set("01") or "1" not in pattern:
        raise ValueError(f"pattern must be a string of 0/1 with at least one 1, got {pattern!r}")
    keep = [i for i, c in enumerate(pattern) if c == "1"]
    if len(keep) > MAX_WEIGHT:
        raise ValueError(f"pattern weight {len(keep)} > {MAX_WEIGHT} does not fit into two 64-bit words")
    return keep


def sorted_unique(values):
    """ Same as np.unique for 1-D arrays, but ~20x faster for large uint64
    arrays than np.unique of numpy 2.x """
    values = np.sort(values)
    if len(values) == 0:
        return values
    return values[np.concatenate(([True], values[1:] != values[:-1]))]


def as_ints(values: np.ndarray) -> list[int]:
    """ Values of window_values or minimizer_values (uint64 or 16-byte
    big-endian strings) as Python integers, the numbers encode2bit returns """
    if values.dtype.kind != "S":
        return values.tolist()
    raw = values.tobytes()
    return [int.from_bytes(raw[i:i + WIDE_BYTES], "big") for i in range(0, len(raw), WIDE_BYTES)]


def _valid_windows(codes, window_length):
    """ Boolean array, one entry per window of window_length bases: True if it
    holds no INVALID code (also at skipped positions: kmer_split checks the
    whole window, gaps included) """
    n = len(codes) - window_length + 1
    bad = np.concatenate(([0], np.cumsum(codes == INVALID, dtype=np.int64)))
    return bad[window_length:window_length + n] == bad[:n]


def count_valid_windows(codes, span):
    """ Number of windows of length span without INVALID bases """
    if len(codes) < span:
        return 0
    return int(np.count_nonzero(_valid_windows(codes, span)))


def _strand_bases(codes):
    """ uint64 codes of the forward strand (INVALID as A, such windows are
    dropped) and of its complement (A<->T, C<->G) """
    fwd = np.where(codes == INVALID, 0, codes).astype(np.uint64)
    return fwd, np.uint64(3) - fwd


def _encode(bases, offsets, first, count):
    """
    encode2bit words of count windows starting at first, first + 1, ...: the
    bases at offsets, in this order and the first one most significant, as one
    uint64 word, or as [high word, low word] for more than 32 offsets
    """
    parts = [offsets] if len(offsets) <= WORD_BASES else [offsets[:-WORD_BASES], offsets[-WORD_BASES:]]
    words = []
    tmp = np.empty(count, dtype=np.uint64)
    for part in parts:
        word = np.zeros(count, dtype=np.uint64)
        for j, p in enumerate(part):
            np.left_shift(bases[first + p:first + p + count], np.uint64(2 * (len(part) - 1 - j)), out=tmp)
            word |= tmp
        words.append(word)
    return words


def _less(a, b):
    """ a < b elementwise, for values given as lists of words (most significant first) """
    less = a[-1] < b[-1]
    if len(a) == 2:
        less = (a[0] < b[0]) | ((a[0] == b[0]) & less)
    return less


def _choose(condition, a, b):
    """ Words of a where condition is True, of b elsewhere """
    return [np.where(condition, x, y) for x, y in zip(a, b)]


def _canonical(fwd_bases, rev_bases, offsets, span, first, count):
    """
    Words of the smaller of the two strands of count windows of span bases
    starting at first, first + 1, ..., sampled at offsets: the reverse
    complement of the window holds comp(base[span - 1 - p]) at position p
    """
    fwd = _encode(fwd_bases, offsets, first, count)
    rev = _encode(rev_bases, [span - 1 - p for p in offsets], first, count)
    if len(fwd) == 1:
        return [np.minimum(fwd[0], rev[0], out=fwd[0])]
    return _choose(_less(rev, fwd), rev, fwd)


def _pack(words):
    """ One word as it is (uint64), two words as 16-byte big-endian strings """
    if len(words) == 1:
        return words[0]
    out = np.empty((len(words[0]), 2), dtype=">u8")
    out[:, 0], out[:, 1] = words
    return out.view(f"S{WIDE_BYTES}").ravel()


def _empty(weight):
    return np.empty(0, dtype=np.uint64 if weight <= WORD_BASES else f"S{WIDE_BYTES}")


def window_values(codes: np.ndarray, pattern: str, chunk_size: int = 1 << 22,
                  window_length: Optional[int] = None, lead: int = 0) -> np.ndarray:
    """
    Canonical encode2bit value of every valid window of codes (output of
    read_fasta) under pattern, one value per window in the order of the genome:
    uint64 for up to 32 used bases, else 16-byte big-endian strings.

    By default the window is the pattern. With window_length the pattern lies
    lead bases into a window of window_length bases: the values are still taken
    from the two strands of the bases under the pattern, but only where the
    whole window is valid (a frame of kmer_split.py --all-frames). The valid
    windows depend on window_length only, so the values of the frames of one
    window have the same index.
    """
    keep = parse_pattern(pattern)
    span = len(pattern)
    if window_length is None:
        window_length = span
    if lead < 0 or lead + span > window_length:
        raise ValueError(f"pattern of {span} bases, {lead} bases into the window, "
                         f"does not fit into a window of {window_length}")
    n = len(codes) - window_length + 1
    if n <= 0:
        return _empty(len(keep))
    valid = _valid_windows(codes, window_length)
    fwd_bases, rev_bases = _strand_bases(codes)

    parts = []
    for start in range(0, n, chunk_size):
        count = min(chunk_size, n - start)
        words = _canonical(fwd_bases, rev_bases, keep, span, start + lead, count)
        parts.append(_pack([word[valid[start:start + count]] for word in words]))
    return np.concatenate(parts)


def canonical_values(codes: np.ndarray, pattern: str, chunk_size: int = 1 << 22,
                     window_length: Optional[int] = None, lead: int = 0) -> np.ndarray:
    """ Sorted array of the distinct values of window_values (same arguments) """
    return sorted_unique(window_values(codes, pattern, chunk_size, window_length, lead))


def _toggle(words, weight):
    """ Kraken 2 rank of values of weight bases (hashing.kraken2_rank): the
    lowest word XOR the toggle mask cut to the bits of the value; an involution """
    toggle = KRAKEN2_TOGGLE_MASK & ((1 << 2 * min(weight, WORD_BASES)) - 1)
    return words[:-1] + [words[-1] ^ np.uint64(toggle)]


def _minimum_over(words, candidates, count):
    """ Sliding minimum of values given as words: count entries, entry i the
    smallest of values i .. i + candidates - 1 """
    if len(words) == 1:
        best = words[0][:count].copy()
        for offset in range(1, candidates):
            np.minimum(best, words[0][offset:offset + count], out=best)
        return [best]
    best = [word[:count] for word in words]
    for offset in range(1, candidates):
        value = [word[offset:offset + count] for word in words]
        best = _choose(_less(value, best), value, best)
    return best


def minimizer_values(codes: np.ndarray, kmer_size: int, pattern: str, mask_first: bool,
                     chunk_size: int = 1 << 22) -> np.ndarray:
    """
    Kraken 2 minimizer of every valid window of kmer_size bases of codes, one
    value per window in the order of the genome: the encode2bit value of
    hashing.kraken2_minimizer(kmer, len(pattern), <'0' positions of pattern>,
    mask_first), in the types of window_values.

    pattern lies over the l-mer (l = len(pattern)). Of the k - l + 1 l-mers of a
    window, each canonical, the one with the smallest Kraken 2 rank is chosen:
    with mask_first the l-mers are masked by pattern before they are ranked,
    otherwise the unmasked l-mers are ranked and the chosen one is masked.
    Ranks are equal only for equal canonical l-mers, so ties do not change the value.
    """
    keep = parse_pattern(pattern)
    lmer_size = len(pattern)
    if lmer_size > kmer_size:
        raise ValueError(f"minimizer length {lmer_size} is longer than the k-mer ({kmer_size})")
    n = len(codes) - kmer_size + 1
    if n <= 0:
        return _empty(len(keep))
    valid = _valid_windows(codes, kmer_size)
    fwd_bases, rev_bases = _strand_bases(codes)
    ranked = keep if mask_first else list(range(lmer_size))
    candidates = kmer_size - lmer_size + 1

    parts = []
    for start in range(0, n, chunk_size):
        count = min(chunk_size, n - start)
        lmers = count + candidates - 1  # the l-mers of windows start .. start + count - 1
        ranks = _toggle(_canonical(fwd_bases, rev_bases, ranked, lmer_size, start, lmers), len(ranked))
        if ranked == keep:  # the value is the ranked l-mer itself
            best = _toggle(_minimum_over(ranks, candidates, count), len(keep))
        else:  # masked after the choice: carry the masked l-mer of the best rank along
            values = _canonical(fwd_bases, rev_bases, keep, lmer_size, start, lmers)
            best_rank = [word[:count] for word in ranks]
            best = [word[:count] for word in values]
            for offset in range(1, candidates):
                rank = [word[offset:offset + count] for word in ranks]
                better = _less(rank, best_rank)
                best_rank = _choose(better, rank, best_rank)
                best = _choose(better, [word[offset:offset + count] for word in values], best)
        parts.append(_pack([word[valid[start:start + count]] for word in best]))
    return np.concatenate(parts)


def canonical_minimizers(codes: np.ndarray, kmer_size: int, pattern: str, mask_first: bool,
                         chunk_size: int = 1 << 22) -> np.ndarray:
    """ Sorted array of the distinct values of minimizer_values (same arguments) """
    return sorted_unique(minimizer_values(codes, kmer_size, pattern, mask_first, chunk_size))


def found_in(values: np.ndarray, database: np.ndarray) -> np.ndarray:
    """ Boolean array: which of values (any order, repeats allowed) are in
    database, a sorted array of distinct values """
    if len(database) == 0:
        return np.zeros(len(values), dtype=bool)
    pos = np.searchsorted(database, values)
    pos[pos == len(database)] = len(database) - 1
    return database[pos] == values


def intersection_size(a, b):
    """ |a & b| for sorted arrays of distinct values """
    if len(a) > len(b):
        a, b = b, a
    return int(np.count_nonzero(found_in(a, b)))


def jaccard(a, b):
    """ Jaccard similarity of sorted arrays of distinct values (0 if both are empty, like kmer_infer) """
    inter = intersection_size(a, b)
    union = len(a) + len(b) - inter
    return inter / union if union > 0 else 0.0


def containment(query: np.ndarray, database: np.ndarray) -> float:
    """
    Share of the query values found in the database, |query & database| / |query|,
    for sorted arrays of distinct values (0 for an empty query). Unlike the
    Jaccard similarity it does not fall when the database grows, so it compares
    a query with databases of different sizes.
    """
    return intersection_size(query, database) / len(query) if len(query) > 0 else 0.0
