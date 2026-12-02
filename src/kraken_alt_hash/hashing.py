from collections import defaultdict
from collections.abc import Iterable
from typing import Callable
import random
import mmh3
import numpy as np

class GeneralizedHash:
    """ Create an object of generalized hash """

    def __init__(self, seq: str, hash_func: Callable):
        self.seq = seq
        self.hash_func = hash_func
        self.value = hash_func(seq)

    def _key(self):
        """ Comparison key: the minimum of a multi-valued hash (hash family,
        several minimizers), the value itself otherwise """
        if isinstance(self.value, Iterable) and not isinstance(self.value, (str, bytes)):
            return min(self.value)
        return self.value

    def __eq__(self, other):
        if not isinstance(other, GeneralizedHash):
            return False
        return self._key() == other._key()

            # correct! for example, for list - compare all / min / etc depend on self.hash_func
    def __hash__(self):
        # must agree with __eq__, otherwise equal objects land in different set/dict buckets
        return hash(self._key())

    def __len__(self):
        return len(self.value) if hasattr(self.value, "__len__") else None

class HashTable:
    """ Create an object of generalized hash table """

    def __init__(self, probing = None):
        self.table = defaultdict(list)

    def add(self, gen_id, generalized_hash):
            self.table[generalized_hash.value].append(gen_id)

    def __len__(self):
        return len(self.table)

    def sort(self):
        self.table = dict(sorted(self.table.items()))

    def merge(self, other):
        for key, gen_ids in other.table.items():
            self.table[key].extend(gen_ids)



def rc(seq):
    """ Create the reverse complement of seq """
    DNA_TRANS = str.maketrans("ACGT", "TGCA")
    return seq.translate(DNA_TRANS)[::-1]

def masked_canonical(seq, skip_positions):
    """
    Remove skip_positions from seq and from its reverse complement and return
    the smaller result. This makes a masked k-mer a true spaced seed that is
    identical for both strands (masking an already canonicalised k-mer gives a
    pattern that flips from k-mer to k-mer).
    """
    skip = set(skip_positions)
    fwd = "".join(c for i, c in enumerate(seq) if i not in skip)
    rev = "".join(c for i, c in enumerate(rc(seq)) if i not in skip)
    return fwd if fwd <= rev else rev


lut = np.zeros(256, dtype=np.uint64)
lut[ord('A')] = 0
lut[ord('C')] = 1
lut[ord('G')] = 2
lut[ord('T')] = 3


def encode2bit(seq):
    arr = lut[np.frombuffer(seq.encode('ascii'), dtype=np.uint8)]
    k_effective = len(arr)

    if k_effective == 0: return 0

    if k_effective > 32:
        # more than 64 bits: uint64 would silently wrap around, use Python ints
        val = 0
        for x in arr.tolist():
            val = (val << 2) | x
        return val

    shifts = np.arange(k_effective - 1, -1, -1, dtype=np.uint64)
    powers = np.left_shift(1, 2 * shifts)  # Equivalent to 4**shifts

    return int(np.dot(arr, powers))

def encode2bit_masked(seq, skip_positions=None):
    if skip_positions:
        seq = masked_canonical(seq, skip_positions)
    return encode2bit(seq)

lut_14 = np.zeros(256, dtype=np.uint64)
lut_14[ord('A')], lut_14[ord('C')], lut_14[ord('G')], lut_14[ord('T')] = 1, 2, 3, 4


def polynomial_hash(seq, p=5, m=(1 << 61) - 1):
    arr = lut_14[np.frombuffer(seq.encode('ascii'), dtype=np.uint8)]
    hash_val = 0
    for val in reversed(arr.tolist()):
        hash_val = (hash_val * p + val) % m

    return hash_val


def polynomial_hash_masked(seq, skip_positions=None, p=5, m=(1 << 61) - 1):
    if skip_positions:
        seq = masked_canonical(seq, skip_positions)
    return polynomial_hash(seq, p=p, m=m)

def murmur3(data: str, seed: int = 0) -> int:
    """ 128-bit MurmurHash3 of data as an unsigned integer. The x64 and x86
    variants of the 128-bit hash give different values, so the variant is
    fixed here to keep tables comparable between machines """
    return mmh3.hash128(data, seed=seed, x64arch=True, signed=False)

def murmur3_masked(data: str, skip_positions, seed: int = 0) -> int:
    return murmur3(masked_canonical(data, skip_positions), seed=seed)


def _window_order(order):
    """Sort key for choosing minimizers: plain lexicographic (biased towards
    A-rich l-mers) or the 32-bit murmur3 hash of the l-mer (pseudo-random
    order; it only ranks the windows and is never written to a table)."""
    if order == "lex":
        return None
    if order == "hash":
        return lambda s: mmh3.hash(s, signed=False)
    raise ValueError("order must be 'lex' or 'hash'")


def _check_minimizer_len(seq, w):
    # otherwise every k-mer would get the same empty hash
    if w > len(seq):
        raise ValueError(f"minimizer length {w} is longer than the k-mer ({len(seq)})")


def minimizer_hash(seq: str, w: int, base_hash, var=1, order="lex"):
    _check_minimizer_len(seq, w)
    num_windows = len(seq) - w + 1

    windows = [seq[i:i + w] for i in range(num_windows)]
    windows.sort(key=_window_order(order))

    if var == 1:
        return base_hash(windows[0])

    chosen = windows[:var] if isinstance(var, int) else windows

    return tuple(base_hash(kmer) for kmer in chosen)

def minimizer_hash_masked(seq: str, w: int, skip_positions: list, base_hash, var=1, order="lex"):
    _check_minimizer_len(seq, w)
    num_windows = len(seq) - w + 1
    windows = [seq[i:i + w] for i in range(num_windows)]
    windows.sort(key=_window_order(order))

    # Select minimizers
    if var == 1:
        chosen = [windows[0]]
    else:
        chosen = windows[:var] if isinstance(var, int) else windows

    results = []

    for kmer in chosen:
        results.append(base_hash(masked_canonical(kmer, skip_positions)))

    return results[0] if var == 1 else tuple(results)

# DEFAULT_TOGGLE_MASK of Kraken 2 (src/mmscanner.h). Kraken 2 ranks the l-mers
# by value XOR this constant: the smallest plain value is the A-richest l-mer,
# so a lexicographic order would pick poly-A l-mers far more often than others
# (Wood, Lu & Langmead 2019, Genome Biol 20:257).
KRAKEN2_TOGGLE_MASK = 0xE37E28C4271B5A2D


def kraken2_rank(value: int, weight: int) -> int:
    """
    Rank of an encode2bit value of weight bases among the minimizer candidates:
    the value XOR KRAKEN2_TOGGLE_MASK cut to the 2 * weight bits of the value,
    as Kraken 2 cuts it to the l-mer. Values of more than 32 bases are toggled
    in their lowest 64 bits only.
    """
    return value ^ (KRAKEN2_TOGGLE_MASK & ((1 << 2 * weight) - 1))


def kraken2_minimizer(seq: str, lmer_size: int, skip_positions=None, mask_first: bool = False) -> str:
    """
    Kraken 2 minimizer of the k-mer seq. Every l-mer of seq is made canonical
    with masked_canonical (the smaller of the two strands, so the result does
    not depend on the strand of seq), and the one with the smallest kraken2_rank
    of its encode2bit value is chosen.

    skip_positions mask the l-mer (positions 0..lmer_size - 1). With mask_first
    the l-mers are masked before they are ranked, as Kraken 2 applies its spaced
    seed; otherwise the unmasked l-mers are ranked and only the chosen one is
    masked. Returns the chosen l-mer, masked and canonical.
    """
    _check_minimizer_len(seq, lmer_size)
    skip = list(skip_positions or [])
    ranked_skip = skip if mask_first else []

    def rank(lmer):
        canonical = masked_canonical(lmer, ranked_skip)
        return kraken2_rank(encode2bit(canonical), len(canonical))

    lmers = [seq[i:i + lmer_size] for i in range(len(seq) - lmer_size + 1)]
    return masked_canonical(min(lmers, key=rank), skip)


def universal_hashing(num_functions, m=2 ** 32, seed=None):
    """
    Draw functions h(x) = ((a*x + b) mod p) mod m from a universal family.
    Tables are only comparable if they were hashed with the same functions,
    so pass the same seed when hashing references and tests in separate runs.
    """
    rng = random.Random(seed)
    p = (1 << 61) - 1
    hash_functions = []

    for _ in range(num_functions):
        # p is prime, so any a in [1, p-1] works (forcing a odd could make a == p)
        a = rng.randint(1, p - 1)
        b = rng.randint(0, p - 1)
        h = lambda x, a=a, b=b: ((a * x + b) % p) % m
        hash_functions.append(h)

    return hash_functions

def hash_family(seq, funcs):
    seq = encode2bit(seq)
    return tuple(f(seq) for f in funcs)

def hash_family_masked(seq, skip_positions, funcs:list):
    seq = encode2bit_masked(seq, skip_positions)
    return tuple(f(seq) for f in funcs)
