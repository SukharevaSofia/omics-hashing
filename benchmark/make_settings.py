#!/usr/bin/env python3
"""
Write the table of encode2bit settings tested by encode2bit_benchmark.py.

A setting reads a window of `span` bases and stores the canonical encode2bit
value of some of them. `pattern` is a 0/1 string: '1' = base used, '0' = base
skipped (0-based positions, as in kmer2hash.py -s). Without a minimizer the
pattern lies over the window; with a minimizer of length l it lies over the
l-mer (column `minimizer` = l, span = k).

Masks on n bases (n = k, the minimizer length l, or the k used bases of a
spaced k-mer), each with m = 1..n/2 masked positions:
  prefix_m      first m positions (5' end)
  suffix_m      last m positions (3' end)
  kraken2_m     Kraken 2 spaced seed 1^(n-2m) (01)^m (kraken2-build default: l = 31, m = 7)
  random_m_d    random_draws different random sets of m positions, d = 0, 1, ...
                (random.Random seeded with --random-seed, n and m)

Families, for every k in --k:
  standard              contiguous k-mer (baseline)
  prefix, suffix,       a mask on the k-mer
  kraken2, random
  minimizer             Kraken 2 minimizer of length l = k-1 .. k-N (--minimizer-drop N),
                        kmer2hash.py -m <l> 1 -O kraken2: the canonical l-mers ranked by
                        value XOR the Kraken 2 toggle mask
  mask_then_minimizer   every mask on the l-mers before they are ranked (Kraken 2's spaced seed)
  minimizer_then_mask   every mask on the chosen l-mer
  gap                   spaced k-mer of weight k: A bases, then a gap of B
                        (kmer_split.py -g A B), A in --gap-bases (A < k), B in --gap-sizes
  gap_mask              every mask on the k used bases of a gap pattern, for k in --gap-mask-k

For the mask and minimizer families span = k; for gap and gap_mask k is the
weight before masking and the span is longer.

    python make_settings.py -o settings.tsv
    python make_settings.py --k 25 --gap-bases 1-5 --gap-mask-k 25 -o small.tsv
"""
import argparse
import math
import random
import sys

try:
    from kraken_alt_hash.kmer_split import spaced_offsets
    from kraken_alt_hash.pattern_kmers import MAX_WEIGHT
except ImportError:  # run without installing the package
    sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/src")
    from kraken_alt_hash.kmer_split import spaced_offsets
    from kraken_alt_hash.pattern_kmers import MAX_WEIGHT

COLUMNS = ["setting_id", "family", "k", "param", "span", "weight", "pattern", "minimizer", "mask_order",
           "split_args", "hash_args"]


def int_range(text):
    """ '20-30' -> [20..30], '2,3' -> [2, 3], '5' -> [5] """
    values = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            values.extend(range(int(lo), int(hi) + 1))
        else:
            values.append(int(part))
    return values


def mask_pattern(k, masked):
    return "".join("0" if i in masked else "1" for i in range(k))


def make_row(setting_id, family, k, param, pattern, gap=None, minimizer=False, mask_first=False):
    """
    One row of the settings table. pattern lies over the window, or with
    minimizer over the l-mer of a Kraken 2 minimizer of a k-mer (span = k,
    l = len(pattern)); mask_first masks the l-mers before they are ranked.
    """
    zeros = [str(i) for i, c in enumerate(pattern) if c == "0"]
    mask_args = f" -s {' '.join(zeros)}" if zeros else ""
    span, lmer_size, mask_order = len(pattern), "", ""
    if minimizer:
        span, lmer_size = k, len(pattern)
        if zeros:
            mask_order = "mask_first" if mask_first else "minimizer_first"
        split_args = f"-k {k}"
        hash_args = (f"-H encode2bit -m {lmer_size} 1 -O kraken2{mask_args}"
                     + (" --mask-first" if mask_order == "mask_first" else ""))
    elif gap is None:
        split_args = f"-k {span}"
        hash_args = "-H encode2bit" + mask_args
    else:
        split_args = f"-k {k} -g {gap[0]} {gap[1]}"
        hash_args = "-H encode2bit"
    return {"setting_id": setting_id, "family": family, "k": k, "param": param,
            "span": span, "weight": pattern.count("1"), "pattern": pattern,
            "minimizer": lmer_size, "mask_order": mask_order,
            "split_args": split_args, "hash_args": hash_args}


def random_masks(n: int, masked: int, draws: int, seed: int) -> list[set[int]]:
    """
    draws different sets of `masked` of n positions (all of them if there are
    fewer). The generator is seeded with seed, n and masked, so a mask stays
    the same when the table is generated for other k values.
    """
    rng = random.Random(f"{seed}_{n}_{masked}")
    chosen = []
    while len(chosen) < min(draws, math.comb(n, masked)):
        positions = set(rng.sample(range(n), masked))
        if positions not in chosen:
            chosen.append(positions)
    return chosen


def masks(n: int, random_draws: int, random_seed: int) -> list[tuple[str, str, set[int]]]:
    """ (family, param, masked positions) of every mask on n bases (see the module docstring) """
    sizes = range(1, n // 2 + 1)
    out = [("prefix", str(m), set(range(m))) for m in sizes]
    out += [("suffix", str(m), set(range(n - m, n))) for m in sizes]
    out += [("kraken2", str(m), {n - 2 * m + 2 * i for i in range(m)}) for m in sizes]
    for m in sizes:
        out += [("random", f"{m}_{d}", positions)
                for d, positions in enumerate(random_masks(n, m, random_draws, random_seed))]
    return out


def minimizer_rows(k: int, minimizer_drop: int, random_draws: int, random_seed: int) -> list[dict]:
    """ Kraken 2 minimizers of length k-1 .. k-minimizer_drop (at least 1), alone and with every mask """
    rows = []
    for lmer_size in range(k - 1, max(k - minimizer_drop, 1) - 1, -1):
        rows.append(make_row(f"k{k}_minimizer_{lmer_size}", "minimizer", k, str(lmer_size), "1" * lmer_size,
                             minimizer=True))
        for family, mask_first in (("mask_then_minimizer", True), ("minimizer_then_mask", False)):
            for mask_family, mask_param, masked in masks(lmer_size, random_draws, random_seed):
                param = f"{lmer_size}_{mask_family}_{mask_param}"
                rows.append(make_row(f"k{k}_{family}_{param}", family, k, param, mask_pattern(lmer_size, masked),
                                     minimizer=True, mask_first=mask_first))
    return rows


def gap_rows(k: int, gap_bases: list[int], gap_sizes: list[int], with_masks: bool,
             random_draws: int, random_seed: int) -> list[dict]:
    """
    Spaced k-mers of weight k (kmer_split.py -g A B) and, with_masks, every
    mask on their k used bases. A >= k leaves no gap inside the k-mer (the
    standard k-mer) and is skipped.
    """
    rows = []
    for a in (a for a in gap_bases if a < k):
        for b in gap_sizes:
            used = sorted(spaced_offsets(k, (a, b)))
            gaps = set(range(used[-1] + 1)) - set(used)
            pattern = mask_pattern(used[-1] + 1, gaps)
            rows.append(make_row(f"k{k}_gap_{a}_{b}", "gap", k, f"{a}_{b}", pattern, gap=(a, b)))
            if not with_masks:
                continue
            for mask_family, mask_param, masked in masks(k, random_draws, random_seed):
                param = f"{a}_{b}_{mask_family}_{mask_param}"
                masked_pattern = mask_pattern(len(pattern), gaps | {used[i] for i in masked})
                rows.append(make_row(f"k{k}_gap_mask_{param}", "gap_mask", k, param, masked_pattern))
    return rows


def generate(ks, minimizer_drop, random_draws, random_seed, gap_bases, gap_sizes, gap_mask_ks):
    rows = []
    for k in ks:
        rows.append(make_row(f"k{k}_standard", "standard", k, "", "1" * k))
        for family, param, masked in masks(k, random_draws, random_seed):
            rows.append(make_row(f"k{k}_{family}_{param}", family, k, param, mask_pattern(k, masked)))
        rows += minimizer_rows(k, minimizer_drop, random_draws, random_seed)
        rows += gap_rows(k, gap_bases, gap_sizes, k in gap_mask_ks, random_draws, random_seed)

    ids = [r["setting_id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate setting ids"
    for r in rows:
        assert r["weight"] <= MAX_WEIGHT, f"{r['setting_id']}: weight > {MAX_WEIGHT} does not fit two 64-bit words"
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--k", type=int_range, default=int_range("10-40"), help="k values (default 10-40)")
    p.add_argument("--minimizer-drop", type=int, default=10,
                   help="minimizer lengths k-1 .. k-N (default 10)")
    p.add_argument("--random-draws", type=int, default=3,
                   help="random masks per number of masked positions (default 3)")
    p.add_argument("--random-seed", type=int, default=0, help="seed of the random masks (default 0)")
    p.add_argument("--gap-bases", type=int_range, default=int_range("1-20"), help="gap: A values (default 1-20)")
    p.add_argument("--gap-sizes", type=int_range, default=int_range("1-5"), help="gap: B values (default 1-5)")
    p.add_argument("--gap-mask-k", type=int_range, default=int_range("15,20,25,30,35"),
                   help="k values whose gap patterns also get every mask (default 15,20,25,30,35)")
    p.add_argument("-o", "--output", default="settings.tsv")
    args = p.parse_args()

    rows = generate(args.k, args.minimizer_drop, args.random_draws, args.random_seed,
                    args.gap_bases, args.gap_sizes, args.gap_mask_k)
    with open(args.output, "w") as f:
        f.write("# encode2bit benchmark settings, generated by: make_settings.py "
                + " ".join(sys.argv[1:]) + "\n")
        f.write("# pattern: 1 = base used, 0 = skipped (positions are 0-based), over the window or, "
                "with a minimizer, over the l-mer; split_args/hash_args: equivalent kmer_split.py / "
                "kmer2hash.py options\n")
        f.write("\t".join(COLUMNS) + "\n")
        for r in rows:
            f.write("\t".join(str(r[c]) for c in COLUMNS) + "\n")

    counts = {}
    for r in rows:
        counts[r["family"]] = counts.get(r["family"], 0) + 1
    print(f"Wrote {len(rows)} settings to {args.output}: "
          + ", ".join(f"{f} {n}" for f, n in counts.items()))


if __name__ == "__main__":
    main()
