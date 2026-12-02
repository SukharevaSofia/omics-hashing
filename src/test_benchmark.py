""" Tests of the fast encode2bit engine and the benchmark scripts in benchmark/ """
import gzip
import os
import random
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from kraken_alt_hash import hashing, kmer_split, pattern_kmers

BENCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmark")
sys.path.insert(0, BENCH)
import bench_analysis as ba  # noqa: E402
import frame_jaccard_benchmark as fj  # noqa: E402
import frame_query_all_benchmark as fqa  # noqa: E402
import frame_query_benchmark as fq  # noqa: E402
import make_settings  # noqa: E402
import mt_mf_run  # noqa: E402


def _random_dna(n, rnd, alphabet="ACGT"):
    return "".join(rnd.choice(alphabet) for _ in range(n))


def _write_fasta(path, records):
    with gzip.open(path, "wt") as f:
        for i, seq in enumerate(records):
            f.write(f">r{i}\n")
            for j in range(0, len(seq), 60):
                f.write(seq[j:j + 60] + "\n")


def _pattern(k, gap):
    offsets = set(kmer_split.spaced_offsets(k, gap))
    return "".join("1" if i in offsets else "0" for i in range(max(offsets) + 1))


def _write_matrix(path, rows, refs, tests):
    """ Jaccard matrix in the layout of kmer_infer.py """
    pd.DataFrame(rows, index=tests, columns=refs).to_csv(path)


def _write_settings(path, rows):
    """ settings.tsv in the layout of make_settings.py """
    with open(path, "w") as f:
        f.write("# test\n" + "\t".join(make_settings.COLUMNS) + "\n")
        for r in rows:
            f.write("\t".join(str(r[c]) for c in make_settings.COLUMNS) + "\n")


def _benchmark_args(tmp_path, rows):
    """ encode2bit_benchmark.py arguments for the settings rows, two references and two tests """
    rnd = random.Random(3)
    a, b = _random_dna(2000, rnd), _random_dna(2000, rnd)
    gdir = tmp_path / "genomes"
    gdir.mkdir()
    for name, seq in {"Ref_A": a, "Ref_B": b, "Test_A": a[:1500], "Test_B": b[500:]}.items():
        _write_fasta(gdir / f"{name}.fna.gz", [seq])
    _write_settings(tmp_path / "settings.tsv", rows)
    return ["--settings", tmp_path / "settings.tsv", "--refs", gdir / "Ref_A.fna.gz", gdir / "Ref_B.fna.gz",
            "--tests", gdir / "Test_A.fna.gz", gdir / "Test_B.fna.gz"]


def _hash_ints(values):
    """ 16-byte big-endian hash values (numpy S16 array) as Python integers """
    raw = values.tobytes()
    return [int.from_bytes(raw[i:i + 16], "big") for i in range(0, len(raw), 16)]


@pytest.fixture(scope="module")
def genome(tmp_path_factory):
    """ Two records with lower case bases, N and IUPAC codes """
    rnd = random.Random(1)
    records = [_random_dna(1500, rnd, "ACGTacgt") + "NNRY" + _random_dna(900, rnd),
               _random_dna(700, rnd) + "N" + _random_dna(300, rnd)]
    path = str(tmp_path_factory.mktemp("g") / "g.fna.gz")
    _write_fasta(path, records)
    return path


class TestPatternKmers:
    def test_masks_equal_package(self, genome):
        """ pattern values == kmer_split -k <span> + encode2bit_masked(-s <zeros>) """
        codes = pattern_kmers.read_fasta(genome)
        rnd = random.Random(2)
        for _ in range(25):
            span = rnd.randint(4, 36)
            pattern = "".join(rnd.choice("1110") for _ in range(span))
            if "1" not in pattern:
                continue
            zeros = [i for i, c in enumerate(pattern) if c == "0"]
            expected = {hashing.encode2bit_masked(k, zeros) for k in kmer_split.split_kmers(genome, span)}
            assert set(pattern_kmers.canonical_values(codes, pattern).tolist()) == expected, pattern

    @pytest.mark.parametrize("k,gap", [(20, (1, 1)), (21, (2, 1)), (22, (3, 2)), (25, (5, 7)), (30, (20, 20))])
    def test_gaps_equal_package(self, genome, k, gap):
        """ pattern values == kmer_split -k k -g A B + encode2bit """
        codes = pattern_kmers.read_fasta(genome)
        expected = {hashing.encode2bit(x) for x in kmer_split.split_kmers(genome, k, gap)}
        assert set(pattern_kmers.canonical_values(codes, _pattern(k, gap)).tolist()) == expected

    def test_window_longer_than_pattern_literal(self, tmp_path):
        """ pattern 11011 in a window of 6 bases: frames 0 and 2 of g2_1 with 4 used bases """
        _write_fasta(tmp_path / "g.fna.gz", ["ACGTAC"])
        codes = pattern_kmers.read_fasta(str(tmp_path / "g.fna.gz"))
        # ACGTA -> ACTA = 28, CGTAC -> CGAC = 97
        assert pattern_kmers.canonical_values(codes, "11011").tolist() == [28, 97]
        assert pattern_kmers.canonical_values(codes, "11011", window_length=6).tolist() == [28]
        assert pattern_kmers.canonical_values(codes, "11011", window_length=6, lead=1).tolist() == [97]

    @pytest.mark.parametrize("seq", ["ACGTAN", "ACGTA"])
    def test_whole_window_must_be_valid(self, tmp_path, seq):
        """ an N outside the pattern, or a sequence shorter than the window: no value """
        _write_fasta(tmp_path / "g.fna.gz", [seq])
        codes = pattern_kmers.read_fasta(str(tmp_path / "g.fna.gz"))
        assert pattern_kmers.canonical_values(codes, "11011").tolist() == [28]
        assert pattern_kmers.canonical_values(codes, "11011", window_length=6).tolist() == []

    @pytest.mark.parametrize("lead", [-1, 2])
    def test_pattern_outside_window(self, lead):
        with pytest.raises(ValueError):
            pattern_kmers.canonical_values(np.zeros(8, dtype=np.uint8), "11011", window_length=6, lead=lead)

    @pytest.mark.parametrize("k,gap", [(12, (1, 1)), (12, (2, 1)), (12, (3, 1)), (12, (1, 2))])
    def test_frames_equal_package(self, genome, k, gap):
        """ values of every frame == kmer_split --all-frames + encode2bit """
        codes = pattern_kmers.read_fasta(genome)
        expected = [set() for _ in range(sum(gap))]
        for kmer, phase, _, _ in kmer_split.split_frames(genome, k, gap):
            expected[phase].add(hashing.encode2bit(kmer))
        length = kmer_split.window_length(k, gap)
        for phase, offsets in enumerate(kmer_split.frame_offsets(k, gap)):
            pattern = "".join("1" if p in offsets else "0" for p in range(offsets[0], offsets[-1] + 1))
            values = pattern_kmers.canonical_values(codes, pattern, window_length=length, lead=offsets[0])
            assert set(values.tolist()) == expected[phase] and len(values) > 0

    def test_window_values_literal(self, tmp_path):
        """ one value per window, in genome order; windows of ACGTACGTAC: ACGTAC, CGTACG, GTACGT, TACGTA, ACGTAC """
        _write_fasta(tmp_path / "g.fna.gz", ["ACGTACGTAC", "ACGTACNACGTAC"])
        codes = pattern_kmers.read_fasta(str(tmp_path / "g.fna.gz"))
        # ACTA = 28, CGAC = 97; the second record has two windows without N, both ACGTAC
        assert pattern_kmers.window_values(codes, "11011", window_length=6).tolist() == [28, 97, 97, 28, 28, 28, 28]
        assert pattern_kmers.window_values(codes, "11011", window_length=6, lead=1).tolist() == [
            97, 97, 28, 28, 97, 97, 97]
        assert pattern_kmers.window_values(codes[:5], "11011", window_length=6).tolist() == []

    def test_found_in(self):
        database = np.array([1, 2, 3], dtype=np.uint64)
        values = np.array([3, 1, 3, 9, 0], dtype=np.uint64)
        assert pattern_kmers.found_in(values, database).tolist() == [True, True, True, False, False]
        assert pattern_kmers.found_in(values, database[:0]).tolist() == [False] * 5
        assert pattern_kmers.found_in(values[:0], database).tolist() == []

    def test_small_chunks(self, genome):
        codes = pattern_kmers.read_fasta(genome)
        pattern = "1101100111"
        assert np.array_equal(pattern_kmers.canonical_values(codes, pattern),
                              pattern_kmers.canonical_values(codes, pattern, chunk_size=7))

    def test_strand_symmetric(self, tmp_path):
        rnd = random.Random(3)
        seq = _random_dna(2000, rnd)
        _write_fasta(tmp_path / "f.fna.gz", [seq])
        _write_fasta(tmp_path / "r.fna.gz", [kmer_split.rc(seq)])
        f, r = (pattern_kmers.read_fasta(str(tmp_path / n)) for n in ("f.fna.gz", "r.fna.gz"))
        for pattern in ("1" * 21, "0011111111111111111", "111111111111111101010101", "1101001110110"):
            assert np.array_equal(pattern_kmers.canonical_values(f, pattern),
                                  pattern_kmers.canonical_values(r, pattern))

    def test_jaccard_and_unique(self):
        rnd = np.random.default_rng(4)
        a = rnd.integers(0, 50, 40).astype(np.uint64)
        b = rnd.integers(0, 50, 40).astype(np.uint64)
        ua, ub = pattern_kmers.sorted_unique(a), pattern_kmers.sorted_unique(b)
        assert np.array_equal(ua, np.unique(a))
        sa, sb = set(a.tolist()), set(b.tolist())
        assert pattern_kmers.jaccard(ua, ub) == pytest.approx(len(sa & sb) / len(sa | sb))
        empty = np.empty(0, dtype=np.uint64)
        assert pattern_kmers.jaccard(empty, ub) == 0.0 and pattern_kmers.jaccard(empty, empty) == 0.0

    def test_containment(self):
        query = np.array([1, 2, 3], dtype=np.uint64)
        database = np.array([2, 3, 4, 5], dtype=np.uint64)
        empty = np.empty(0, dtype=np.uint64)
        assert pattern_kmers.containment(query, database) == pytest.approx(2 / 3)
        assert pattern_kmers.containment(database, query) == 0.5
        assert pattern_kmers.containment(query, query) == 1.0
        assert pattern_kmers.containment(empty, database) == 0.0 and pattern_kmers.containment(query, empty) == 0.0

    def test_sixteen_byte_values_with_zero_bytes(self):
        """ numpy pads byte strings with zero bytes: 128-bit values that
        contain or end with zero bytes must stay distinct and ordered """
        numbers = [0, 1, 1 << 8, 1 << 120, (1 << 120) + 1, (1 << 127) + (1 << 64)]
        as_array = lambda ints: np.frombuffer(b"".join(n.to_bytes(16, "big") for n in ints), dtype="S16")  # noqa: E731
        a = pattern_kmers.sorted_unique(as_array(numbers[::-1] + numbers[:3]))
        b = pattern_kmers.sorted_unique(as_array([5, 1 << 120, 1 << 8]))
        assert _hash_ints(a) == numbers
        assert pattern_kmers.intersection_size(a, b) == 2
        assert pattern_kmers.containment(b, a) == pytest.approx(2 / 3)

    def test_bad_patterns(self):
        for pattern in ("", "0000", "1201", "1" * 65):
            with pytest.raises(ValueError):
                pattern_kmers.parse_pattern(pattern)

    def test_wide_value_literal(self, tmp_path):
        """ 33 used bases: C + 32 A = 4**32 = 2**64 (forward) < 32 T + G (reverse complement) """
        _write_fasta(tmp_path / "g.fna.gz", ["C" + "A" * 32])
        codes = pattern_kmers.read_fasta(str(tmp_path / "g.fna.gz"))
        values = pattern_kmers.canonical_values(codes, "1" * 33)
        assert values.dtype == np.dtype("S16") and _hash_ints(values) == [2 ** 64]
        assert pattern_kmers.as_ints(values) == [2 ** 64]

    def test_wide_masks_equal_package(self, genome):
        """ 33-45 used bases == kmer_split -k <span> + encode2bit_masked, which uses Python integers """
        codes = pattern_kmers.read_fasta(genome)
        rnd = random.Random(9)
        for _ in range(10):
            span = rnd.randint(36, 50)
            pattern = "".join(rnd.choice("11110") for _ in range(span))
            if not 33 <= pattern.count("1") <= 64:
                continue
            zeros = [i for i, c in enumerate(pattern) if c == "0"]
            expected = {hashing.encode2bit_masked(k, zeros) for k in kmer_split.split_kmers(genome, span)}
            assert set(_hash_ints(pattern_kmers.canonical_values(codes, pattern))) == expected, pattern

    @pytest.mark.parametrize("k,gap", [(36, (2, 1)), (40, (1, 1)), (40, (20, 5))])
    def test_wide_gaps_equal_package(self, genome, k, gap):
        codes = pattern_kmers.read_fasta(genome)
        expected = {hashing.encode2bit(x) for x in kmer_split.split_kmers(genome, k, gap)}
        assert set(_hash_ints(pattern_kmers.canonical_values(codes, _pattern(k, gap)))) == expected

    def test_wide_values_strand_symmetric(self, tmp_path):
        seq = _random_dna(2000, random.Random(10))
        _write_fasta(tmp_path / "f.fna.gz", [seq])
        _write_fasta(tmp_path / "r.fna.gz", [kmer_split.rc(seq)])
        f, r = (pattern_kmers.read_fasta(str(tmp_path / n)) for n in ("f.fna.gz", "r.fna.gz"))
        for pattern in ("1" * 40, "0" * 3 + "1" * 37, "1" * 30 + "01" * 5):
            assert np.array_equal(pattern_kmers.canonical_values(f, pattern), pattern_kmers.canonical_values(r, pattern))

    def test_wide_values_jaccard(self):
        as_array = lambda ints: np.frombuffer(b"".join(n.to_bytes(16, "big") for n in ints), dtype="S16")  # noqa: E731
        a, b = as_array([1, 2 ** 64, 2 ** 70]), as_array([2 ** 64, 2 ** 70, 2 ** 71])
        assert pattern_kmers.jaccard(a, b) == 0.5

    def test_as_ints(self):
        assert pattern_kmers.as_ints(np.array([3, 1], dtype=np.uint64)) == [3, 1]
        wide = np.frombuffer((2 ** 64 + 5).to_bytes(16, "big") + (7).to_bytes(16, "big"), dtype="S16")
        assert pattern_kmers.as_ints(wide) == [2 ** 64 + 5, 7]


class TestMinimizers:
    """ minimizer_values == kmer_split.py -k <k> + kmer2hash.py -H encode2bit -m <l> 1 -O kraken2 """

    @pytest.mark.parametrize("seq,lmer_pattern,mask_first,expected", [
        # canonical 2-mers of TTAC: AA = 0, TA = 12, AC = 1; Kraken 2 ranks 13, 1, 12
        ("TTAC", "11", False, [12]),
        # canonical 3-mers of GTCA: GAC = 33 (rank 12), TCA = 52 (rank 25)
        ("GTCA", "111", False, [33]),
        # GAC chosen, then position 0 masked: AC = 1
        ("GTCA", "011", False, [1]),
        # masked first: AC = 1 (rank 12), CA = 4 (rank 9)
        ("GTCA", "011", True, [4]),
    ])
    def test_literal(self, tmp_path, seq, lmer_pattern, mask_first, expected):
        _write_fasta(tmp_path / "g.fna.gz", [seq])
        codes = pattern_kmers.read_fasta(str(tmp_path / "g.fna.gz"))
        assert pattern_kmers.canonical_minimizers(codes, 4, lmer_pattern, mask_first).tolist() == expected

    @pytest.mark.parametrize("k,lmer_pattern,mask_first", [
        (15, "1" * 11, False), (20, "0001111111111111", False), (20, "0001111111111111", True),
        (21, "1" * 13 + "01" * 3, True), (21, "1" * 13 + "01" * 3, False), (12, "1", False),
        (40, "1" * 34, False), (40, "1" * 30 + "0" * 4 + "1" * 2, True), (36, "1" * 36, False),
    ])
    def test_equal_package(self, genome, k, lmer_pattern, mask_first):
        """ lower case, N, IUPAC codes and two records in the genome """
        codes = pattern_kmers.read_fasta(genome)
        zeros = [i for i, c in enumerate(lmer_pattern) if c == "0"]
        expected = {hashing.encode2bit(hashing.kraken2_minimizer(kmer, len(lmer_pattern), zeros, mask_first))
                    for kmer in kmer_split.split_kmers(genome, k)}
        values = pattern_kmers.canonical_minimizers(codes, k, lmer_pattern, mask_first)
        assert set(pattern_kmers.as_ints(values)) == expected and len(expected) > 0

    @pytest.mark.parametrize("mask_first", [False, True])
    def test_strand_symmetric(self, tmp_path, mask_first):
        seq = _random_dna(2000, random.Random(11))
        _write_fasta(tmp_path / "f.fna.gz", [seq])
        _write_fasta(tmp_path / "r.fna.gz", [kmer_split.rc(seq)])
        f, r = (pattern_kmers.read_fasta(str(tmp_path / n)) for n in ("f.fna.gz", "r.fna.gz"))
        for k, lmer_pattern in ((25, "0111111111111111111111"), (38, "1" * 33 + "0")):
            assert np.array_equal(pattern_kmers.canonical_minimizers(f, k, lmer_pattern, mask_first),
                                  pattern_kmers.canonical_minimizers(r, k, lmer_pattern, mask_first))

    def test_small_chunks(self, genome):
        codes = pattern_kmers.read_fasta(genome)
        for mask_first in (False, True):
            assert np.array_equal(pattern_kmers.canonical_minimizers(codes, 21, "110111111111111111", mask_first),
                                  pattern_kmers.canonical_minimizers(codes, 21, "110111111111111111", mask_first,
                                                                     chunk_size=7))

    @pytest.mark.parametrize("seq", ["", "ACG", "ACNTA", "acgNa"])
    def test_no_valid_window(self, tmp_path, seq):
        """ empty, shorter than k, or an N in every window of 4 bases """
        _write_fasta(tmp_path / "g.fna.gz", [seq])
        codes = pattern_kmers.read_fasta(str(tmp_path / "g.fna.gz"))
        assert pattern_kmers.canonical_minimizers(codes, 4, "111", False).tolist() == []

    def test_lower_case_and_records(self, tmp_path):
        """ gtca is GTCA; a k-mer never spans the two records """
        _write_fasta(tmp_path / "g.fna.gz", ["gtca", "TTAC"])
        codes = pattern_kmers.read_fasta(str(tmp_path / "g.fna.gz"))
        # GAC = 33, and of TTAC the canonical 3-mers TTA -> TAA = 48 (rank 29) and TAC -> GTA = 44 (rank 1)
        assert pattern_kmers.minimizer_values(codes, 4, "111", False).tolist() == [33, 44]

    def test_minimizer_longer_than_kmer_raises(self):
        with pytest.raises(ValueError):
            pattern_kmers.minimizer_values(np.zeros(8, dtype=np.uint8), 4, "11111", False)


class TestMakeSettings:
    # k 10, 11, 25, 40; minimizers k-1 .. k-10; 3 random masks per size; gaps A 1-20, B 1-5; gap masks at k 25
    rows = make_settings.generate([10, 11, 25, 40], 10, 3, 0, list(range(1, 21)), list(range(1, 6)), [25])
    by_id = {r["setting_id"]: r for r in rows}

    def test_counts(self):
        counts = pd.Series([r["family"] for r in self.rows]).value_counts()
        # masks of m = 1..k/2 positions: k/2 = 5, 5, 12, 20
        assert counts["standard"] == 4 and counts["prefix"] == counts["suffix"] == counts["kraken2"] == 42
        assert counts["random"] == 3 * 42
        # l = 9..1, 10..1, 24..15, 39..30
        assert counts["minimizer"] == 9 + 10 + 10 + 10
        # masks on an l-mer: 6 * (l / 2) for l >= 3, 3 + 2 for l = 2 (only 2 different random masks)
        assert counts["mask_then_minimizer"] == counts["minimizer_then_mask"] == 119 + 149 + 570 + 1020
        # A < k only: 9, 10, 20, 20 values of A, 5 of B
        assert counts["gap"] == 5 * (9 + 10 + 20 + 20)
        assert counts["gap_mask"] == 100 * 6 * 12

    def test_mask_patterns(self):
        assert self.by_id["k25_prefix_3"]["pattern"] == "000" + "1" * 22
        assert self.by_id["k25_suffix_3"]["pattern"] == "1" * 22 + "000"
        assert self.by_id["k40_kraken2_7"]["pattern"] == "1" * 26 + "01" * 7
        assert self.by_id["k25_kraken2_12"]["pattern"] == "1" + "01" * 12
        assert self.by_id["k25_random_4_2"]["weight"] == 21

    def test_minimizer_rows(self):
        plain = self.by_id["k25_minimizer_20"]
        assert (plain["pattern"], plain["span"], plain["minimizer"], plain["mask_order"]) == ("1" * 20, 25, 20, "")
        assert plain["hash_args"] == "-H encode2bit -m 20 1 -O kraken2" and plain["split_args"] == "-k 25"
        first = self.by_id["k25_mask_then_minimizer_20_prefix_2"]
        assert first["pattern"] == "00" + "1" * 18 and first["mask_order"] == "mask_first"
        assert first["hash_args"] == "-H encode2bit -m 20 1 -O kraken2 -s 0 1 --mask-first"
        last = self.by_id["k25_minimizer_then_mask_20_suffix_1"]
        assert last["pattern"] == "1" * 19 + "0" and last["mask_order"] == "minimizer_first"
        assert last["hash_args"] == "-H encode2bit -m 20 1 -O kraken2 -s 19"
        assert "k10_minimizer_1" in self.by_id and "k10_minimizer_0" not in self.by_id
        assert "k25_minimizer_25" not in self.by_id and "k25_minimizer_14" not in self.by_id

    def test_gap_rows(self):
        assert self.by_id["k25_gap_2_1"]["pattern"] == _pattern(25, (2, 1))
        # used bases 0, 1, 3, 4, ...: the first three masked
        assert self.by_id["k25_gap_mask_2_1_prefix_3"]["pattern"] == "0000" + _pattern(25, (2, 1))[4:]
        assert self.by_id["k25_gap_mask_2_1_prefix_3"]["split_args"] == f"-k {len(_pattern(25, (2, 1)))}"
        assert "k10_gap_10_1" not in self.by_id and "k10_gap_9_5" in self.by_id  # A >= k has no gap
        assert "k40_gap_mask_2_1_prefix_3" not in self.by_id

    def test_columns_agree(self):
        for r in self.rows:
            assert r["weight"] == r["pattern"].count("1")
            if r["minimizer"]:
                assert r["span"] == r["k"] and r["minimizer"] == len(r["pattern"]) < r["k"]
            else:
                assert r["span"] == len(r["pattern"])
            if r["family"] in ("gap", "gap_mask"):
                assert r["weight"] <= r["k"] < r["span"]
            elif not r["minimizer"]:
                assert r["span"] == r["k"]

    def test_random_masks(self):
        masks = make_settings.random_masks(10, 2, 3, 0)
        assert len(masks) == 3 and len({frozenset(m) for m in masks}) == 3
        assert all(len(m) == 2 and m <= set(range(10)) for m in masks)
        assert make_settings.random_masks(2, 1, 3, 0) in ([{0}, {1}], [{1}, {0}])  # only two exist
        assert make_settings.random_masks(25, 5, 3, 0) != make_settings.random_masks(25, 5, 3, 1)

    def test_random_masks_do_not_change(self):
        # recorded in settings.tsv as k20_random_3_0: a new mask here would change what the id means
        assert make_settings.random_masks(20, 3, 1, 0) == [{3, 12, 16}]


def _run(script, *args):
    return subprocess.run([sys.executable, os.path.join(BENCH, script), *map(str, args)],
                          capture_output=True, text=True)


class TestBenchmarkScripts:
    def test_benchmark_equals_cli_pipeline(self, tmp_path):
        """ Jaccard matrices of the benchmark == kmer_split.py -> kmer2hash.py -> kmer_infer.py """
        rnd = random.Random(5)
        a, b = _random_dna(3000, rnd), _random_dna(3000, rnd)
        mutate = lambda s: "".join(c if rnd.random() > 0.02 else rnd.choice("ACGT") for c in s)  # noqa: E731
        genomes = {"Ref_A": a, "Test_A": mutate(a), "Ref_B": b, "Test_B": mutate(b[:1500] + a[:1500])}
        gdir = tmp_path / "genomes"
        gdir.mkdir()
        for name, seq in genomes.items():
            _write_fasta(gdir / f"{name}.fna.gz", [seq])
        settings = tmp_path / "settings.tsv"
        gap_masked = list(_pattern(21, (2, 1)))
        for i in [i for i, c in enumerate(gap_masked) if c == "1"][-2:]:
            gap_masked[i] = "0"
        rows = [make_settings.make_row("k21_single_3", "single", 21, "3", "1" * 3 + "0" + "1" * 17),
                make_settings.make_row("k21_gap_2_1", "gap", 21, "2_1", _pattern(21, (2, 1)), gap=(2, 1)),
                make_settings.make_row("k21_gap_mask_2_1_suffix_2", "gap_mask", 21, "2_1_suffix_2",
                                       "".join(gap_masked)),
                make_settings.make_row("k34_standard", "standard", 34, "", "1" * 34),
                make_settings.make_row("k21_minimizer_then_mask_17_prefix_2", "minimizer_then_mask", 21,
                                       "17_prefix_2", "00" + "1" * 15, minimizer=True),
                make_settings.make_row("k21_mask_then_minimizer_17_kraken2_3", "mask_then_minimizer", 21,
                                       "17_kraken2_3", "1" * 11 + "01" * 3, minimizer=True, mask_first=True)]
        _write_settings(settings, rows)
        refs, tests = [gdir / "Ref_A.fna.gz", gdir / "Ref_B.fna.gz"], [gdir / "Test_A.fna.gz", gdir / "Test_B.fna.gz"]
        r = _run("encode2bit_benchmark.py", "--settings", settings, "--refs", *refs, "--tests", *tests,
                 "--out", tmp_path / "res", "--verify-bp", 1000)
        assert r.returncode == 0, r.stderr

        pkg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kraken_alt_hash")
        for row in rows:
            out = tmp_path / row["setting_id"]
            subprocess.run([sys.executable, os.path.join(pkg, "kmer_split.py"), *row["split_args"].split(),
                            "-f", *[gdir / f"{n}.fna.gz" for n in genomes], "-o", out / "kmers"],
                           check=True, capture_output=True)
            subprocess.run([sys.executable, os.path.join(pkg, "kmer2hash.py"), *row["hash_args"].split(),
                            "-f", *(out / "kmers").glob("*_kmers.txt"), "-o", out / "hashes"],
                           check=True, capture_output=True)
            subprocess.run([sys.executable, os.path.join(pkg, "kmer_infer.py"),
                            "-r", out / "hashes" / "Ref_A.csv", out / "hashes" / "Ref_B.csv",
                            "-t", out / "hashes" / "Test_A.csv", out / "hashes" / "Test_B.csv",
                            "-o", out / "jaccard.csv"], check=True, capture_output=True)
            cli = pd.read_csv(out / "jaccard.csv", index_col=0)
            cli.index = [i.replace(".csv", "") for i in cli.index]
            cli.columns = [c.replace(".csv", "") for c in cli.columns]
            fast = pd.read_csv(tmp_path / "res" / "jaccard" / f"{row['setting_id']}.csv", index_col=0)
            pd.testing.assert_frame_equal(fast, cli.loc[fast.index, fast.columns])

        # results are reused on a second run
        r = _run("encode2bit_benchmark.py", "--settings", settings, "--refs", *refs, "--tests", *tests,
                 "--out", tmp_path / "res")
        assert "6 already done" in r.stdout

    def test_workers_write_the_same_results(self, tmp_path):
        """ settings run in 3 processes give the same files as in one process """
        rows = [make_settings.make_row("k12_standard", "standard", 12, "", "1" * 12),
                make_settings.make_row("k12_gap_3_1", "gap", 12, "3_1", _pattern(12, (3, 1)), gap=(3, 1)),
                make_settings.make_row("k15_minimizer_12", "minimizer", 15, "12", "1" * 12, minimizer=True),
                make_settings.make_row("k34_standard", "standard", 34, "", "1" * 34)]
        args = _benchmark_args(tmp_path, rows)
        for workers in (1, 3):
            r = _run("encode2bit_benchmark.py", *args, "--out", tmp_path / f"w{workers}", "--workers", workers)
            assert r.returncode == 0, r.stderr
        timing = ["seconds", "jaccard_seconds_total"]
        for sid in (row["setting_id"] for row in rows):
            one, three = (tmp_path / w / "jaccard" / f"{sid}.csv" for w in ("w1", "w3"))
            assert one.read_bytes() == three.read_bytes()
            stats = [pd.read_csv(tmp_path / w / "stats" / f"{sid}.tsv", sep="\t").drop(columns=timing)
                     for w in ("w1", "w3")]
            pd.testing.assert_frame_equal(*stats)

    def test_failed_setting_in_a_worker(self, tmp_path):
        """ a setting that fails in a worker process is reported, the others are written """
        rows = [make_settings.make_row("k12_standard", "standard", 12, "", "1" * 12),
                make_settings.make_row("k65_standard", "standard", 65, "", "1" * 65),  # > 64 used bases
                make_settings.make_row("k13_standard", "standard", 13, "", "1" * 13)]
        r = _run("encode2bit_benchmark.py", *_benchmark_args(tmp_path, rows), "--out", tmp_path / "res",
                 "--workers", 2)
        assert r.returncode == 1
        assert "k65_standard: FAILED" in r.stderr and "1 settings failed: k65_standard" in r.stderr
        assert sorted(os.listdir(tmp_path / "res" / "jaccard")) == ["k12_standard.csv", "k13_standard.csv"]

    def test_workers_must_be_positive(self, tmp_path):
        rows = [make_settings.make_row("k12_standard", "standard", 12, "", "1" * 12)]
        r = _run("encode2bit_benchmark.py", *_benchmark_args(tmp_path, rows), "--out", tmp_path / "res",
                 "--workers", 0)
        assert r.returncode == 2 and "--workers must be at least 1" in r.stderr


@pytest.fixture(scope="module")
def frame_query_run(tmp_path_factory):
    """ frame_query_benchmark.py on two references and their mutated copies
    (Test_B is one third A); returns the genome folder and the output folder """
    rnd = random.Random(8)
    gdir = tmp_path_factory.mktemp("frame_query")
    a, b = _random_dna(3000, rnd), _random_dna(3000, rnd)
    mutate = lambda s: "".join(c if rnd.random() > 0.02 else rnd.choice("ACGT") for c in s)  # noqa: E731
    genomes = {"Ref_A": a, "Ref_B": b, "Test_A": mutate(a), "Test_B": mutate(b[:2000] + a[:1000])}
    for name, seq in genomes.items():
        _write_fasta(gdir / f"{name}.fna.gz", [seq])
    r = _run("frame_query_benchmark.py", "--refs", gdir / "Ref_A.fna.gz", gdir / "Ref_B.fna.gz",
             "--tests", gdir / "Test_A.fna.gz", gdir / "Test_B.fna.gz", "--out", gdir / "out",
             "--weight", 12, "--gaps", "1_1", "3_1")
    assert r.returncode == 0, r.stderr
    return gdir, gdir / "out"


@pytest.fixture(scope="module")
def frame_query_benchmark_results(frame_query_run):
    """ encode2bit_benchmark.py on the genomes of frame_query_run, with the
    contiguous 12-mer and g3_1 of weight 12; returns the results folder and settings.tsv """
    gdir = frame_query_run[0]
    settings = gdir / "settings.tsv"
    _write_settings(settings, [make_settings.make_row("k12_standard", "standard", 12, "", "1" * 12),
                               make_settings.make_row("k12_gap_3_1", "gap", 12, "3_1", _pattern(12, (3, 1)),
                                                      gap=(3, 1))])
    r = _run("encode2bit_benchmark.py", "--settings", settings, "--refs", gdir / "Ref_A.fna.gz",
             gdir / "Ref_B.fna.gz", "--tests", gdir / "Test_A.fna.gz", gdir / "Test_B.fna.gz",
             "--out", gdir / "benchmark")
    assert r.returncode == 0, r.stderr
    return gdir / "benchmark", settings


class TestFrameQuery:
    @pytest.mark.parametrize("gap,weight,expected", [
        ((1, 1), 3, ["101010", "010101"]),
        ((2, 1), 6, ["110110110", "101101101", "011011011"]),
        ((3, 1), 6, ["11101110", "11011101", "10111011", "01110111"]),
        ((1, 2), 3, ["100100100", "001001001", "010010010"]),
    ])
    def test_frame_patterns(self, gap, weight, expected):
        assert fq.frame_patterns(*gap, weight) == expected

    def test_frame_zero_is_the_pipeline_pattern(self):
        gaps = [(1, 1), (2, 1), (3, 1), (1, 2)]
        frames = [fq.frame_patterns(*gap, 30) for gap in gaps]
        assert [f[0].rstrip("0") for f in frames] == [_pattern(30, gap) for gap in gaps]
        assert [len(f[0].rstrip("0")) for f in frames] == [59, 44, 39, 88]
        assert [[len(p) for p in f] for f in frames] == [[60] * 2, [45] * 3, [40] * 4, [90] * 3]
        assert all(p.count("1") == 30 for f in frames for p in f)

    def test_database_literal(self, tmp_path):
        """ g2_1 with 4 used bases on ACGTACGTAC """
        _write_fasta(tmp_path / "g.fna.gz", ["ACGTACGTAC"])
        codes = pattern_kmers.read_fasta(str(tmp_path / "g.fna.gz"))
        # frame 0 only, as kmer_split -g 2 1 (windows of 5 bases): ACTA = 28, CGAC = 97
        assert fq.build_database(codes, ["11011"], "encode2bit").tolist() == [28, 97]
        # windows of 6 bases: frame 1 adds AGTC = 45, CTAG = 114 and TCGA = 216, frame 2 is frame 0 one base further on
        assert fq.build_database(codes, ["110110", "101101", "011011"], "encode2bit").tolist() == [28, 45, 97, 114, 216]

    def test_database_needs_the_whole_window(self, tmp_path):
        """ 5 bases hold the pattern of frame 0, but not the window of 6 bases of the frames """
        _write_fasta(tmp_path / "g.fna.gz", ["ACGTA"])
        codes = pattern_kmers.read_fasta(str(tmp_path / "g.fna.gz"))
        assert fq.build_database(codes, ["11011"], "encode2bit").tolist() == [28]
        assert fq.build_database(codes, ["110110", "101101", "011011"], "encode2bit").tolist() == []

    @pytest.mark.parametrize("hash_name,hash_func", [("encode2bit", hashing.encode2bit), ("murmur3", hashing.murmur3)])
    def test_database_equals_package(self, genome, hash_name, hash_func):
        """ all frames == kmer_split --all-frames + the hash function of kmer2hash """
        codes = pattern_kmers.read_fasta(genome)
        kmers = {kmer for kmer, _, _, _ in kmer_split.split_frames(genome, 12, (3, 1))}
        database = fq.build_database(codes, fq.frame_patterns(3, 1, 12), hash_name)
        values = _hash_ints(database) if hash_name == "murmur3" else database.tolist()
        assert values == sorted(hash_func(kmer) for kmer in kmers)

    def test_murmur3_values(self):
        # 0 and 27 are encode2bit of AAAA and ACGT
        values = fq.murmur3_values(np.array([0, 27], dtype=np.uint64), 4)
        assert _hash_ints(values) == sorted([hashing.murmur3("AAAA"), 118752654067643491542773586912256222494])
        assert len(fq.murmur3_values(np.empty(0, dtype=np.uint64), 4)) == 0

    @pytest.mark.parametrize("k,gap", [(21, None), (21, (2, 1))])
    def test_murmur3_equals_package(self, genome, k, gap):
        """ murmur3 values == kmer_split -k k (-g A B) + hashing.murmur3 """
        codes = pattern_kmers.read_fasta(genome)
        expected = sorted({hashing.murmur3(kmer) for kmer in kmer_split.split_kmers(genome, k, gap)})
        assert _hash_ints(fq.hashed_values(codes, _pattern(k, gap), "murmur3")) == expected

    def test_unknown_hash(self):
        with pytest.raises(ValueError):
            fq.hashed_values(np.zeros(8, dtype=np.uint8), "1111", "sha1")

    @pytest.mark.parametrize("hash_name", ["encode2bit", "murmur3"])
    def test_frames_strand_symmetric(self, tmp_path, hash_name):
        rnd = random.Random(7)
        seq = _random_dna(1500, rnd)
        _write_fasta(tmp_path / "f.fna.gz", [seq])
        _write_fasta(tmp_path / "r.fna.gz", [kmer_split.rc(seq)])
        f, r = (pattern_kmers.read_fasta(str(tmp_path / n)) for n in ("f.fna.gz", "r.fna.gz"))
        frames = fq.frame_patterns(3, 1, 12)  # frames 1 and 2 are not palindromic
        assert np.array_equal(fq.build_database(f, frames, hash_name), fq.build_database(r, frames, hash_name))

    def test_cli_table(self, frame_query_run):
        table = pd.read_csv(frame_query_run[1] / "metrics.csv")
        assert list(table.columns) == [
            "pattern", "database", "hash", "weight", "span", "window_length", "frames", "distinct_frames", "db_size",
            "db_megabytes", "query_size", "db_build_seconds", "query_seconds",
            "MT", "MF", "separation", "mean_margin", "min_margin", "top1_accuracy"]
        variants = [("k12", "one_frame"), ("g1_1", "one_frame"), ("g1_1", "all_frames"),
                    ("g3_1", "one_frame"), ("g3_1", "all_frames")]
        assert list(zip(table["pattern"], table["database"], table["hash"])) == [
            (*v, h) for v in variants for h in ("encode2bit", "murmur3")]
        assert table["span"].tolist() == [12, 12, 23, 23, 23, 23, 15, 15, 15, 15]
        assert table["window_length"].tolist() == [12, 12, 23, 23, 24, 24, 15, 15, 16, 16]
        assert (table["top1_accuracy"] == 1).all() and (table["MT"] > table["MF"]).all()

    def test_cli_database_size(self, frame_query_run):
        table = pd.read_csv(frame_query_run[1] / "metrics.csv")
        table = table[table["hash"] == "encode2bit"].set_index(["pattern", "database"])
        assert table.loc[("g1_1", "all_frames"), ["frames", "distinct_frames"]].tolist() == [2, 1]
        assert table.loc[("g3_1", "all_frames"), ["frames", "distinct_frames"]].tolist() == [4, 3]
        # g1_1: the second frame is frame 0 one base further on, nothing new in the database
        assert table.loc[("g1_1", "all_frames"), "db_size"] == table.loc[("g1_1", "one_frame"), "db_size"]
        assert table.loc[("g3_1", "all_frames"), "db_size"] > 2.9 * table.loc[("g3_1", "one_frame"), "db_size"]
        assert table.loc[("g3_1", "all_frames"), "query_size"] == table.loc[("g3_1", "one_frame"), "query_size"]

    @pytest.mark.parametrize("variant", ["k12_one_frame", "g3_1_one_frame", "g3_1_all_frames"])
    def test_cli_hash_function_does_not_change_matrix(self, frame_query_run, variant):
        matrices = [pd.read_csv(frame_query_run[1] / "containment" / f"{variant}_{h}.csv", index_col=0)
                    for h in ("encode2bit", "murmur3")]
        pd.testing.assert_frame_equal(*matrices)

    def test_cli_matrix_equals_package_sets(self, frame_query_run):
        """ C of the all-frames database == k-mer sets of kmer_split with and without --all-frames """
        gdir, out = frame_query_run
        matrix = pd.read_csv(out / "containment" / "g3_1_all_frames_encode2bit.csv", index_col=0)
        assert list(matrix.index) == ["Test_A", "Test_B"] and list(matrix.columns) == ["Ref_A", "Ref_B"]
        for test in matrix.index:
            query = set(kmer_split.split_kmers(str(gdir / f"{test}.fna.gz"), 12, (3, 1)))
            for ref in matrix.columns:
                database = {kmer for kmer, _, _, _ in kmer_split.split_frames(str(gdir / f"{ref}.fna.gz"), 12, (3, 1))}
                assert matrix.loc[test, ref] == pytest.approx(len(query & database) / len(query))

    def test_cli_more_frames_never_lower_containment(self, frame_query_run):
        one, every = (pd.read_csv(frame_query_run[1] / "containment" / f"g3_1_{d}_encode2bit.csv", index_col=0)
                      for d in ("one_frame", "all_frames"))
        assert (every >= one).all().all()

    def test_plot_variant_kind(self):
        pytest.importorskip("matplotlib")
        import frame_query_plot
        table = pd.DataFrame({"database": ["one_frame", "one_frame", "all_frames"],
                              "span": [30, 44, 44], "weight": [30, 30, 30]})
        assert frame_query_plot.variant_kind(table).tolist() == ["control", "one_frame", "all_frames"]

    @pytest.mark.parametrize("benchmark", [None, "jaccard", "containment"])
    def test_plot(self, frame_query_run, frame_query_benchmark_results, tmp_path, benchmark):
        pytest.importorskip("matplotlib")
        args = ["--metrics", frame_query_run[1] / "metrics.csv", "--out", tmp_path / "mt_vs_mf.png"]
        if benchmark == "jaccard":
            pd.DataFrame({"family": ["standard", "gap"], "k": [12, 12], "MT": [0.6, 0.5],
                          "MF": [0.2, 0.1]}).to_csv(tmp_path / "benchmark.csv", index=False)
            args += ["--benchmark-metrics", tmp_path / "benchmark.csv"]
        if benchmark == "containment":
            results, settings = frame_query_benchmark_results
            args += ["--benchmark-results", results, "--settings", settings]
        r = _run("frame_query_plot.py", *args)
        assert r.returncode == 0, r.stderr
        assert (tmp_path / "mt_vs_mf.png").stat().st_size > 0

    def test_plot_results_need_settings(self, frame_query_run, frame_query_benchmark_results, tmp_path):
        r = _run("frame_query_plot.py", "--metrics", frame_query_run[1] / "metrics.csv",
                 "--benchmark-results", frame_query_benchmark_results[0], "--out", tmp_path / "mt_vs_mf.png")
        assert r.returncode != 0 and "go together" in r.stderr

    @pytest.mark.parametrize("setting_id,pattern", [("k12_standard", "k12"), ("k12_gap_3_1", "g3_1")])
    def test_benchmark_containment_equals_frame_zero_database(self, frame_query_run, frame_query_benchmark_results,
                                                              setting_id, pattern):
        """ containment derived from the benchmark's Jaccard == containment counted by frame_query_benchmark.py """
        results = frame_query_benchmark_results[0]
        jaccard = pd.read_csv(results / "jaccard" / f"{setting_id}.csv", index_col=0)
        derived = ba.containment_matrix(jaccard, ba.load_genome_sizes(str(results), setting_id))
        counted = pd.read_csv(frame_query_run[1] / "containment" / f"{pattern}_one_frame_encode2bit.csv", index_col=0)
        pd.testing.assert_frame_equal(derived, counted.loc[derived.index, derived.columns], check_exact=False)

    def test_containment_metrics_one_row_per_setting(self, frame_query_benchmark_results):
        results, settings = frame_query_benchmark_results
        table = ba.containment_metrics(str(results), ba.load_settings(settings))
        assert table["setting_id"].tolist() == ["k12_standard", "k12_gap_3_1"]
        assert table["family"].tolist() == ["standard", "gap"]
        assert ((table["MT"] > 0) & (table["MT"] <= 1)).all()

    def test_containment_metrics_need_every_setting(self, frame_query_benchmark_results, tmp_path):
        results = frame_query_benchmark_results[0]
        settings = tmp_path / "settings.tsv"
        _write_settings(settings, [make_settings.make_row("k12_gap_1_1", "gap", 12, "1_1", _pattern(12, (1, 1)),
                                                          gap=(1, 1))])
        with pytest.raises(ValueError, match="no Jaccard matrix"):
            ba.containment_metrics(str(results), ba.load_settings(settings))


@pytest.fixture(scope="module")
def frame_query_all_run(frame_query_run):
    """ frame_query_all_benchmark.py on the genomes of frame_query_run """
    gdir = frame_query_run[0]
    r = _run("frame_query_all_benchmark.py", "--refs", gdir / "Ref_A.fna.gz", gdir / "Ref_B.fna.gz",
             "--tests", gdir / "Test_A.fna.gz", gdir / "Test_B.fna.gz", "--out", gdir / "out_all",
             "--weight", 12, "--gaps", "1_1", "3_1")
    assert r.returncode == 0, r.stderr
    return gdir, gdir / "out_all"


def _package_scores(test, ref, k, gap):
    """ one_frame, hit and soft scores of a query from the k-mers of kmer_split --all-frames """
    database = {kmer for kmer, _, _, _ in kmer_split.split_frames(ref, k, gap)}
    windows = {}
    for kmer, phase, record, position in kmer_split.split_frames(test, k, gap):
        windows.setdefault((record, position), {})[phase] = kmer in database
    found = list(windows.values())
    return {"one_frame": sum(w[0] for w in found) / len(found),
            "hit": sum(any(w.values()) for w in found) / len(found),
            "soft": sum(sum(w.values()) / len(w) for w in found) / len(found)}


class TestFrameQueryAll:
    """ frame_query_all_benchmark.py: all frames in the database and in the query, scored per window """

    def _codes(self, tmp_path, name, seq):
        _write_fasta(tmp_path / f"{name}.fna.gz", [seq])
        return pattern_kmers.read_fasta(str(tmp_path / f"{name}.fna.gz"))

    def test_frame_values_literal(self, tmp_path):
        """ rows = frames 110110, 101101, 011011; columns = the 5 windows of ACGTACGTAC """
        codes = self._codes(tmp_path, "g", "ACGTACGTAC")
        # ACTA = 28, AGTC = 45, CGAC = 97, CTAG = 114, TCGA = 216
        assert fqa.frame_values(codes, fq.frame_patterns(2, 1, 4)).tolist() == [
            [28, 97, 97, 28, 28], [45, 114, 45, 216, 45], [97, 97, 28, 28, 97]]
        assert fqa.frame_values(codes[:5], fq.frame_patterns(2, 1, 4)).shape == (3, 0)

    @pytest.mark.parametrize("hash_name", ["encode2bit", "murmur3"])
    @pytest.mark.parametrize("query,found_frames", [
        # database: ACGTACGTAC, g2_1 with 4 used bases = {ACTA, AGTC, CGAC, CTAG, TCGA}
        # ATGTAC -> ATTA, AGTC, GTCA; TGTACG -> GTCA, CTAA, CGAC: frame 0 misses, another frame hits
        ("ATGTACG", [[False, False], [True, False], [False, True]]),
        # AGTTCA -> AGTC, ATTA, GTCA; GTTCAC -> GTCA, GGAC, GTAA: nothing of the second window
        ("AGTTCAC", [[True, False], [False, False], [False, False]]),
        ("acgtacg", [[True, True], [True, True], [True, True]]),
    ])
    def test_lookup_toy(self, tmp_path, query, found_frames, hash_name):
        frames = fq.frame_patterns(2, 1, 4)
        database = fq.build_database(self._codes(tmp_path, "ref", "ACGTACGTAC"), frames, hash_name)
        values = fqa.frame_values(self._codes(tmp_path, "query", query), frames)
        assert fqa.lookup(*fqa.query_hashes(values, 4, hash_name), database).tolist() == found_frames
        assert fqa.lookup(*fqa.query_hashes(values[:1], 4, hash_name), database).tolist() == found_frames[:1]

    def test_window_scores(self):
        # the two windows of ATGTACG above: each has one of three frames in the database
        found = np.array([[False, False], [True, False], [False, True]])
        assert fqa.window_scores(found) == {"hit": 1.0, "soft": pytest.approx(1 / 3)}
        assert fqa.window_scores(found[:1]) == {"hit": 0.0, "soft": 0.0}
        # AGTTCAC: one frame of the first window only
        found = np.array([[True, False], [False, False], [False, False]])
        assert fqa.window_scores(found) == {"hit": 0.5, "soft": pytest.approx(1 / 6)}
        assert fqa.window_scores(found[:1]) == {"hit": 0.5, "soft": 0.5}

    def test_window_scores_without_windows(self):
        assert fqa.window_scores(np.zeros((3, 0), dtype=bool)) == {"hit": 0.0, "soft": 0.0}

    def test_unknown_hash(self):
        with pytest.raises(ValueError):
            fqa.query_hashes(np.zeros((1, 2), dtype=np.uint64), 4, "sha1")

    def test_g1_1_second_frame_is_the_first_one_base_on(self, tmp_path):
        """ g1_1: frame 1 of a window is frame 0 of the next window """
        rnd = random.Random(5)
        values = fqa.frame_values(self._codes(tmp_path, "g", _random_dna(300, rnd)), fq.frame_patterns(1, 1, 12))
        assert values.shape == (2, 300 - 24 + 1) and np.array_equal(values[1, :-1], values[0, 1:])

    def test_query_hashes_literal(self):
        """ a repeated k-mer has one hash; 27 = ACGT, 0 = AAAA """
        values = np.array([[27, 0], [0, 27]], dtype=np.uint64)
        hashes, index = fqa.query_hashes(values, 4, "encode2bit")
        assert hashes.tolist() == [0, 27] and index.tolist() == [[1, 0], [0, 1]]
        digests, index = fqa.query_hashes(values, 4, "murmur3")
        assert _hash_ints(digests) == [hashing.murmur3("AAAA"), hashing.murmur3("ACGT")]
        assert index.tolist() == [[1, 0], [0, 1]]

    @pytest.mark.parametrize("gap", [(1, 1), (2, 1), (3, 1), (1, 2)])
    def test_scores_strand_symmetric(self, tmp_path, gap):
        """ a query and its reverse complement get the same scores """
        rnd = random.Random(6)
        ref = _random_dna(1500, rnd)
        query = "".join(c if rnd.random() > 0.03 else rnd.choice("ACGT") for c in ref[200:1200])
        frames = fq.frame_patterns(*gap, 12)
        database = fq.build_database(self._codes(tmp_path, "ref", ref), frames, "encode2bit")
        scores = [fqa.window_scores(fqa.lookup(
            *fqa.query_hashes(fqa.frame_values(self._codes(tmp_path, name, seq), frames), 12, "encode2bit"), database))
            for name, seq in (("f", query), ("r", kmer_split.rc(query)))]
        assert scores[0] == pytest.approx(scores[1]) and 0 < scores[0]["soft"] < scores[0]["hit"] < 1

    def test_cli_table(self, frame_query_all_run):
        table = pd.read_csv(frame_query_all_run[1] / "metrics.csv")
        assert list(table.columns) == [
            "pattern", "query", "score", "hash", "weight", "window_length", "frames", "db_size",
            "query_windows", "query_hashes", "query_distinct", "query_seconds",
            "MT", "MF", "separation", "mean_margin", "min_margin", "top1_accuracy"]
        variants = [("k12", "one_frame", "hit")] + [
            (g, *v) for g in ("g1_1", "g3_1")
            for v in (("one_frame", "hit"), ("all_frames", "hit"), ("all_frames", "soft"))]
        encode2bit = table[table["hash"] == "encode2bit"]
        assert list(zip(encode2bit["pattern"], encode2bit["query"], encode2bit["score"])) == variants
        assert len(table) == 2 * len(variants)
        assert encode2bit["window_length"].tolist() == [12, 24, 24, 24, 16, 16, 16]
        assert encode2bit["frames"].tolist() == [1, 1, 2, 2, 1, 4, 4]
        # genomes of 3000 bases: 3000 - window_length + 1 windows, frames hashes per window
        assert encode2bit["query_windows"].tolist() == [2989, 2977, 2977, 2977, 2985, 2985, 2985]
        assert encode2bit["query_hashes"].tolist() == [2989, 2977, 5954, 5954, 2985, 11940, 11940]
        assert (table["top1_accuracy"] == 1).all() and (table["MT"] > table["MF"]).all()

    @pytest.mark.parametrize("variant", ["k12_one_frame_hit", "g3_1_one_frame_hit", "g3_1_all_frames_hit",
                                         "g3_1_all_frames_soft"])
    def test_cli_hash_function_does_not_change_matrix(self, frame_query_all_run, variant):
        matrices = [pd.read_csv(frame_query_all_run[1] / "containment" / f"{variant}_{h}.csv", index_col=0)
                    for h in ("encode2bit", "murmur3")]
        pd.testing.assert_frame_equal(*matrices)

    @pytest.mark.parametrize("gap", ["1_1", "3_1"])
    def test_cli_matrices_equal_package(self, frame_query_all_run, gap):
        """ C matrices == scores counted from the k-mers of kmer_split --all-frames """
        gdir, out = frame_query_all_run
        read = lambda name: pd.read_csv(out / "containment" / f"g{gap}_{name}_encode2bit.csv", index_col=0)  # noqa: E731
        matrices = {"one_frame": read("one_frame_hit"), "hit": read("all_frames_hit"), "soft": read("all_frames_soft")}
        assert list(matrices["hit"].index) == ["Test_A", "Test_B"]
        assert list(matrices["hit"].columns) == ["Ref_A", "Ref_B"]
        for test in ("Test_A", "Test_B"):
            for ref in ("Ref_A", "Ref_B"):
                expected = _package_scores(str(gdir / f"{test}.fna.gz"), str(gdir / f"{ref}.fna.gz"),
                                           12, tuple(int(x) for x in gap.split("_")))
                for name, value in expected.items():
                    assert matrices[name].loc[test, ref] == pytest.approx(value)

    def test_cli_more_frames_more_hits(self, frame_query_all_run):
        read = lambda name: pd.read_csv(  # noqa: E731
            frame_query_all_run[1] / "containment" / f"g3_1_{name}_encode2bit.csv", index_col=0)
        one, hit, soft = read("one_frame_hit"), read("all_frames_hit"), read("all_frames_soft")
        assert (hit >= one).all().all() and (hit >= soft).all().all()
        assert hit.loc["Test_A", "Ref_A"] > one.loc["Test_A", "Ref_A"]


@pytest.fixture(scope="module")
def frame_jaccard_run(frame_query_run):
    """ frame_jaccard_benchmark.py on the genomes of frame_query_run """
    gdir = frame_query_run[0]
    r = _run("frame_jaccard_benchmark.py", "--refs", gdir / "Ref_A.fna.gz", gdir / "Ref_B.fna.gz",
             "--tests", gdir / "Test_A.fna.gz", gdir / "Test_B.fna.gz", "--out", gdir / "out_jaccard",
             "--weight", 12, "--gaps", "1_1", "3_1")
    assert r.returncode == 0, r.stderr
    return gdir, gdir / "out_jaccard"


class TestFrameJaccard:
    def test_frame_sets(self):
        assert fj.frame_sets(6, "2_1") == {"one_frame": ["11011011"],
                                           "all_frames": ["110110110", "101101101", "011011011"]}

    @pytest.mark.parametrize("test_seq,variant,expected,test_size", [
        # g2_1 with 4 used bases: ACGTACGTAC has the values 28, 97 (frame 0) and 45, 114, 216 (frame 1);
        # its first 6 bases have 28, 97 and 45 (one window of 6 bases)
        ("ACGTAC", "all_frames", 3 / 5, 3),
        ("ACGTAC", "one_frame", 1.0, 2),
        ("acgtac", "all_frames", 3 / 5, 3),
        ("GTACGTACGT", "all_frames", 1.0, 5),  # the reverse complement
        ("ACGTA", "all_frames", 0.0, 0),  # shorter than the window of 6 bases
        ("ACGNACGTAC", "all_frames", 3 / 5, 3),  # only the last window of 6 bases, ACGTAC, holds no N
        ("ACNTAC", "one_frame", 0.0, 0),  # the N of ACNTA is at the base 11011 skips: still no value
    ])
    def test_jaccard_matrix_literal(self, tmp_path, test_seq, variant, expected, test_size):
        _write_fasta(tmp_path / "ref.fna.gz", ["ACGTACGTAC"])
        _write_fasta(tmp_path / "test.fna.gz", [test_seq])
        genomes = {"Ref_X": pattern_kmers.read_fasta(str(tmp_path / "ref.fna.gz")),
                   "Test_X": pattern_kmers.read_fasta(str(tmp_path / "test.fna.gz"))}
        matrix, sizes = fj.jaccard_matrix(genomes, ["Ref_X"], ["Test_X"], fj.frame_sets(4, "2_1")[variant])
        assert matrix.loc["Test_X", "Ref_X"] == pytest.approx(expected)
        assert sizes.to_dict() == {"Ref_X": 5 if variant == "all_frames" else 2, "Test_X": test_size}

    def test_jaccard_matrix_records_do_not_join(self, tmp_path):
        """ ACGTA + CGTAC in two records hold no window of 6 bases """
        _write_fasta(tmp_path / "ref.fna.gz", ["ACGTACGTAC"])
        _write_fasta(tmp_path / "test.fna.gz", ["ACGTA", "CGTAC"])
        genomes = {name: pattern_kmers.read_fasta(str(tmp_path / f"{name}.fna.gz")) for name in ("ref", "test")}
        matrix, sizes = fj.jaccard_matrix(genomes, ["ref"], ["test"], fj.frame_sets(4, "2_1")["all_frames"])
        assert matrix.loc["test", "ref"] == 0.0 and sizes["test"] == 0

    def test_cli_table(self, frame_jaccard_run):
        table = pd.read_csv(frame_jaccard_run[1] / "metrics.csv")
        assert table.columns[:8].tolist() == ["pattern", "variant", "weight", "span", "window_length", "frames",
                                              "distinct_frames", "distinct_values"]
        assert {"MT", "MF", "separation", "min_margin", "close_min_margin"} <= set(table.columns)
        assert list(zip(table["pattern"], table["variant"])) == [
            ("g1_1", "one_frame"), ("g1_1", "all_frames"), ("g3_1", "one_frame"), ("g3_1", "all_frames")]
        assert table["span"].tolist() == [23, 23, 15, 15]
        assert table["window_length"].tolist() == [23, 24, 15, 16]
        assert table["frames"].tolist() == [1, 2, 1, 4] and table["distinct_frames"].tolist() == [1, 1, 1, 3]
        assert (table["top1_accuracy"] == 1).all()

    def test_cli_one_frame_equals_benchmark(self, frame_jaccard_run, frame_query_benchmark_results):
        """ frame 0 on both sides == the Jaccard matrix and sizes of encode2bit_benchmark.py """
        results = frame_query_benchmark_results[0]
        expected = pd.read_csv(results / "jaccard" / "k12_gap_3_1.csv", index_col=0)
        matrix = pd.read_csv(frame_jaccard_run[1] / "jaccard" / "g3_1_one_frame.csv", index_col=0)
        pd.testing.assert_frame_equal(matrix, expected.loc[matrix.index, matrix.columns])
        sizes = pd.read_csv(frame_jaccard_run[1] / "stats" / "g3_1_one_frame.tsv", sep="\t", index_col=0)
        assert sizes["distinct_values"].to_dict() == ba.load_genome_sizes(str(results), "k12_gap_3_1").to_dict()

    def test_cli_all_frames_equals_package_sets(self, frame_jaccard_run):
        """ all frames on both sides == Jaccard of the k-mer sets of kmer_split --all-frames """
        gdir, out = frame_jaccard_run
        matrix = pd.read_csv(out / "jaccard" / "g3_1_all_frames.csv", index_col=0)
        assert list(matrix.index) == ["Test_A", "Test_B"] and list(matrix.columns) == ["Ref_A", "Ref_B"]
        kmers = {name: {kmer for kmer, _, _, _ in kmer_split.split_frames(str(gdir / f"{name}.fna.gz"), 12, (3, 1))}
                 for name in ["Ref_A", "Ref_B", "Test_A", "Test_B"]}
        for test in matrix.index:
            for ref in matrix.columns:
                shared = len(kmers[test] & kmers[ref])
                assert matrix.loc[test, ref] == pytest.approx(shared / len(kmers[test] | kmers[ref]))

    def test_cli_one_distinct_frame_changes_nothing(self, frame_jaccard_run):
        """ g1_1: the second frame is frame 0 one base further on """
        one, every = (pd.read_csv(frame_jaccard_run[1] / "jaccard" / f"g1_1_{v}.csv", index_col=0)
                      for v in ("one_frame", "all_frames"))
        pd.testing.assert_frame_equal(one, every)


class TestAnalysis:
    def test_metrics_match_by_species_name(self):
        # rows and columns in a different order
        df = pd.DataFrame([[0.1, 0.9, 0.2], [0.3, 0.2, 0.4], [0.8, 0.1, 0.05]],
                          index=["Test_A", "Test_B", "Test_C"], columns=["Ref_C", "Ref_A", "Ref_B"])
        m = ba.matrix_metrics(df)
        assert m["MT"] == pytest.approx((0.9 + 0.4 + 0.8) / 3)
        assert m["top1_accuracy"] == 1 and m["macro_f1"] == 1
        assert m["min_margin"] == pytest.approx(0.4 - 0.3)
        rows = ba.per_test_table("x", df)
        assert [r["correct"] for r in rows] == [True, True, True]
        df.loc["Test_B", "Ref_C"] = 0.5  # now B is closer to C than to its own reference
        m = ba.matrix_metrics(df)
        assert m["top1_accuracy"] == pytest.approx(2 / 3) and m["min_margin"] == pytest.approx(-0.1)
        assert m["macro_f1"] < 1

    def test_separation_ranks_better_separation_higher(self):
        good = pd.DataFrame([[0.9, 0.1], [0.1, 0.9]], index=["Test_A", "Test_B"], columns=["Ref_A", "Ref_B"])
        bad = pd.DataFrame([[0.9, 0.6], [0.6, 0.9]], index=good.index, columns=good.columns)
        assert ba.matrix_metrics(good)["separation"] > ba.matrix_metrics(bad)["separation"]
        # the old multiclass_f1 score MT / (1 - MF) ranked them the other way round
        assert 0.9 / (1 - 0.1) < 0.9 / (1 - 0.6)

    def test_outgroup(self):
        df = pd.DataFrame(np.eye(3) * 0.8 + 0.1, index=["Test_A", "Test_B", "Test_P.aeruginosa"],
                          columns=["Ref_A", "Ref_B", "Ref_P.aeruginosa"])
        assert ba.matrix_metrics(df, "aeruginosa")["close_MF"] == pytest.approx(0.1)
        assert np.isnan(ba.matrix_metrics(df, "nomatch")["close_MF"])

    def test_numpy_metrics_equal_sklearn(self):
        skm = pytest.importorskip("sklearn.metrics")
        rng = np.random.default_rng(6)
        for _ in range(300):
            n = int(rng.integers(4, 25))
            labels = rng.random(n) < 0.3
            if labels.sum() in (0, n):
                continue
            scores = rng.integers(0, 6, n) / 5.0
            assert ba.roc_auc(labels, scores) == pytest.approx(skm.roc_auc_score(labels, scores))
            assert ba.average_precision(labels, scores) == pytest.approx(skm.average_precision_score(labels, scores))
            fpr, tpr, _ = skm.roc_curve(labels, scores, drop_intermediate=False)
            assert np.allclose(ba.roc_points(labels, scores), (fpr, tpr))
            yt, yp = rng.choice(list("abcd"), 6), rng.choice(list("abcde"), 6)
            expected = skm.precision_recall_fscore_support(yt, yp, labels=sorted(set(yt) | set(yp)),
                                                           average="macro", zero_division=0)[:3]
            assert ba.macro_scores(yt, yp) == pytest.approx(expected)

    def test_containment_matrix(self):
        # Test_A = {1,2,3}, Ref_A = {2,3,4}, Ref_B = {1,...,6}: both Jaccard values are 0.5,
        # but Test_A is 2/3 contained in Ref_A and fully contained in Ref_B
        jaccard = pd.DataFrame([[0.5, 0.5]], index=["Test_A"], columns=["Ref_A", "Ref_B"])
        sizes = pd.Series({"Ref_B": 6, "Test_A": 3, "Ref_A": 3})
        expected = pd.DataFrame([[2 / 3, 1.0]], index=["Test_A"], columns=["Ref_A", "Ref_B"])
        pd.testing.assert_frame_equal(ba.containment_matrix(jaccard, sizes), expected)

    def test_containment_matrix_of_disjoint_genomes_is_zero(self):
        jaccard = pd.DataFrame([[0.0]], index=["Test_A"], columns=["Ref_A"])
        sizes = pd.Series({"Test_A": 3, "Ref_A": 4})
        assert ba.containment_matrix(jaccard, sizes).loc["Test_A", "Ref_A"] == 0

    def test_scripts_on_every_family(self, frame_query_run, tmp_path):
        """ make_settings.py -> encode2bit_benchmark.py -> classification_metrics.py and summary_heatmap.py """
        pytest.importorskip("seaborn")
        gdir, settings = frame_query_run[0], tmp_path / "settings.tsv"
        r = _run("make_settings.py", "--k", 12, "--minimizer-drop", 1, "--random-draws", 1, "--gap-bases", "1-2",
                 "--gap-sizes", 1, "--gap-mask-k", 12, "-o", settings)
        assert r.returncode == 0, r.stderr
        r = _run("encode2bit_benchmark.py", "--settings", settings, "--refs", gdir / "Ref_A.fna.gz",
                 gdir / "Ref_B.fna.gz", "--tests", gdir / "Test_A.fna.gz", gdir / "Test_B.fna.gz",
                 "--out", tmp_path / "res", "--verify-bp", 0)
        assert r.returncode == 0, r.stderr
        r = _run("classification_metrics.py", "--results", tmp_path / "res", "--settings", settings,
                 "--out", tmp_path / "metrics", "--outgroup", "")
        assert r.returncode == 0, r.stderr
        families = set(pd.read_csv(tmp_path / "metrics" / "metrics.csv")["family"])
        assert families == {"standard", "prefix", "suffix", "kraken2", "random", "minimizer",
                            "mask_then_minimizer", "minimizer_then_mask", "gap", "gap_mask"}
        assert (tmp_path / "metrics" / "families_MT.png").stat().st_size > 0
        r = _run("summary_heatmap.py", "--results", tmp_path / "res", "--settings", settings,
                 "--out", tmp_path / "heatmaps", "--outgroup", "")
        assert r.returncode == 0, r.stderr
        assert any((tmp_path / "heatmaps").glob("*.png"))

    def test_baselines(self):
        rows = make_settings.generate([20, 21, 22], 2, 1, 0, [1], [1], [])
        settings = pd.DataFrame(rows).set_index("setting_id", drop=False)
        by_k, by_weight = ba.baseline_ids(settings, "k"), ba.baseline_ids(settings, "weight")
        assert by_k["k22_prefix_2"] == "k22_standard" and by_weight["k22_prefix_2"] == "k20_standard"
        assert by_k["k21_gap_1_1"] == "k21_standard" and by_weight["k20_prefix_1"] is None
        assert by_k["k22_minimizer_21"] == "k22_standard" and by_weight["k22_minimizer_21"] == "k21_standard"


@pytest.fixture(scope="module")
def mt_mf_results(frame_query_run):
    """ mt_mf_run.py on the genomes of frame_query_run: two hashes, all modes and one gap pattern """
    gdir = frame_query_run[0]
    args = ["--refs", gdir / "Ref_B.fna.gz", gdir / "Ref_A.fna.gz", "--tests", gdir / "Test_A.fna.gz",
            gdir / "Test_B.fna.gz", "--out", gdir / "mt_mf", "--hashes", "encode2bit", "murmur3", "--gaps", "2_1"]
    r = _run("mt_mf_run.py", *args)
    assert r.returncode == 0, r.stderr
    return gdir, gdir / "mt_mf", args, r.stdout


def _engine_matrix(gdir, pattern):
    """ Jaccard matrix of the numpy engine for the genomes of frame_query_run, labelled like kmer_infer.py """
    values = {name: pattern_kmers.canonical_values(pattern_kmers.read_fasta(gdir / f"{name}.fna.gz"), pattern)
              for name in ("Ref_A", "Ref_B", "Test_A", "Test_B")}
    return pd.DataFrame([[pattern_kmers.jaccard(values[t], values[r]) for r in ("Ref_A", "Ref_B")]
                         for t in ("Test_A", "Test_B")],
                        index=["Test_A.csv", "Test_B.csv"], columns=["Ref_A.csv", "Ref_B.csv"])


class TestMtMf:
    def _matrix(self):
        """ Test_A is classified correctly, Test_B is closer to Ref_A; the columns are not in the order of the rows """
        return pd.DataFrame([[0.1, 0.9, 0.3], [0.4, 0.5, 0.0]], index=["Test_A.csv", "Test_B.csv"],
                            columns=["Ref_B.csv", "Ref_A.csv", "Ref_C.csv"])

    def test_configurations(self):
        table = mt_mf_run.configurations(["encode2bit", "hash_family"], ["2_1"], 30, 3)
        assert list(table.columns) == mt_mf_run.COLUMNS
        assert table["configuration"].tolist() == [
            "encode2bit_standard", "encode2bit_s_7_14_21", "encode2bit_m_25_1", "encode2bit_both_m_25_1_s_7_14_21",
            "encode2bit_standard_g_2_1", "hash_family_standard", "hash_family_s_7_14_21", "hash_family_m_25_1",
            "hash_family_both_m_25_1_s_7_14_21", "hash_family_standard_g_2_1"]
        rows = table.set_index("configuration")
        assert rows.loc["encode2bit_standard", ["split_args", "hash_args"]].tolist() == ["-k 30", "-H encode2bit"]
        assert rows.loc["encode2bit_standard_g_2_1", "split_args"] == "-k 30 -g 2 1"
        assert rows.loc["hash_family_both_m_25_1_s_7_14_21", "hash_args"] == "-H hash_family -p 3 -m 25 1 -s 7 14 21"
        assert rows.loc["hash_family_both_m_25_1_s_7_14_21", "parameters"] == "-k 30 -p 3 -m 25 1 -s 7 14 21"
        assert rows.loc["hash_family_standard_g_2_1", ["hash", "mode"]].tolist() == ["hash_family", "standard_g_2_1"]

    def test_genome_name(self):
        assert mt_mf_run.genome_name("some/dir/Ref_E.coli_K-12.fna.gz") == "Ref_E.coli_K-12"

    def test_run_writes_only_the_results(self, mt_mf_results):
        _, out, _, stdout = mt_mf_results
        assert sorted(os.listdir(out)) == ["configurations.tsv", "jaccard", "stats"]
        table = pd.read_csv(out / "configurations.tsv", sep="\t")
        assert sorted(os.listdir(out / "jaccard")) == sorted(f"{c}.csv" for c in table["configuration"])
        assert len(table) == 10 and stdout.count("done") == 10

    @pytest.mark.parametrize("configuration,pattern", [
        ("encode2bit_standard", "1" * 30),
        ("encode2bit_s_7_14_21", "".join("0" if i in (7, 14, 21) else "1" for i in range(30))),
        ("encode2bit_standard_g_2_1", _pattern(30, (2, 1))),
        ("murmur3_standard", "1" * 30),
    ])
    def test_run_equals_engine(self, mt_mf_results, configuration, pattern):
        """ matrices of the pipeline == Jaccard of the numpy engine (murmur3 has no collisions here) """
        gdir, out, _, _ = mt_mf_results
        matrix = pd.read_csv(out / "jaccard" / f"{configuration}.csv", index_col=0)
        assert list(matrix.index) == ["Test_A.csv", "Test_B.csv"]
        expected = _engine_matrix(gdir, pattern)
        pd.testing.assert_frame_equal(matrix[expected.columns], expected)

    def test_table_rows(self, tmp_path):
        path = tmp_path / "g.csv"
        path.write_text("# Hash function: murmur3\n# Hash family seed: 0\nHash,OrganismID\n5,['g']\n7,['g']\n9,['g']\n")
        assert mt_mf_run.table_rows(str(path)) == 3

    def test_run_writes_stats(self, mt_mf_results):
        _, out, _, _ = mt_mf_results
        table = pd.read_csv(out / "configurations.tsv", sep="\t")
        assert sorted(os.listdir(out / "stats")) == sorted(f"{c}.tsv" for c in table["configuration"])
        for configuration in table["configuration"]:
            stats = pd.read_csv(out / "stats" / f"{configuration}.tsv", sep="\t")
            assert list(stats.columns) == ["configuration", "genome", "distinct_hashes", "table_bytes",
                                           "split_seconds", "hash_seconds"]
            assert stats["genome"].tolist() == ["Ref_A", "Ref_B", "Test_A", "Test_B"]
            assert (stats["configuration"] == configuration).all()
            assert (stats["table_bytes"] > 0).all() and (stats["hash_seconds"] > 0).all()

    def test_run_stats_size_equals_engine(self, mt_mf_results):
        """ distinct_hashes of encode2bit_standard == number of distinct values of the numpy engine """
        gdir, out, _, _ = mt_mf_results
        stats = pd.read_csv(out / "stats" / "encode2bit_standard.tsv", sep="\t").set_index("genome")
        for name in ("Ref_A", "Ref_B", "Test_A", "Test_B"):
            values = pattern_kmers.canonical_values(pattern_kmers.read_fasta(gdir / f"{name}.fna.gz"), "1" * 30)
            assert stats.loc[name, "distinct_hashes"] == len(values) > 0

    def test_run_minimizer_changes_the_matrix(self, mt_mf_results):
        _, out, _, _ = mt_mf_results
        standard = pd.read_csv(out / "jaccard" / "encode2bit_standard.csv", index_col=0)
        minimizer = pd.read_csv(out / "jaccard" / "encode2bit_m_25_1.csv", index_col=0)
        assert not np.allclose(standard, minimizer)

    def test_run_skips_finished_configurations(self, mt_mf_results):
        _, out, args, _ = mt_mf_results
        before = (out / "jaccard" / "murmur3_standard.csv").stat().st_mtime_ns
        r = _run("mt_mf_run.py", *args)
        assert r.returncode == 0, r.stderr
        assert "done" not in r.stdout
        assert (out / "jaccard" / "murmur3_standard.csv").stat().st_mtime_ns == before

    def test_run_fails_on_a_missing_genome(self, mt_mf_results, tmp_path):
        gdir = mt_mf_results[0]
        r = _run("mt_mf_run.py", "--refs", gdir / "Ref_A.fna.gz", "--tests", gdir / "Test_missing.fna.gz",
                 "--out", tmp_path / "out", "--hashes", "encode2bit")
        assert r.returncode != 0
        assert not os.listdir(tmp_path / "out" / "jaccard")

    def test_per_species(self):
        pytest.importorskip("matplotlib")
        import mt_mf_metrics
        table = mt_mf_metrics.per_species(self._matrix())
        assert list(table.index) == ["A", "B"]
        assert table["MT"].tolist() == pytest.approx([0.9, 0.4])
        assert table["MF"].tolist() == pytest.approx([0.2, 0.25])

    def test_metrics_table(self, tmp_path):
        pytest.importorskip("matplotlib")
        import mt_mf_metrics
        self._matrix().to_csv(tmp_path / "encode2bit_standard.csv")
        configurations = mt_mf_run.configurations(["encode2bit"], [], 30, 2).head(1)
        table = mt_mf_metrics.metrics_table(configurations, tmp_path)
        assert list(table.columns) == ["configuration", "hash", "mode", "parameters", "MT", "MF", "R", "mean_margin",
                                       "min_margin", "top1_accuracy", "MT_A", "MT_B", "MF_A", "MF_B"]
        row = table.iloc[0]
        assert row[["configuration", "hash", "mode", "parameters"]].tolist() == [
            "encode2bit_standard", "encode2bit", "standard", "-k 30"]
        assert row[["MT", "MF", "R", "mean_margin", "min_margin", "top1_accuracy"]].tolist() == pytest.approx(
            [0.65, 0.225, 0.5, 0.25, -0.1, 0.5])
        assert row[["MT_A", "MT_B", "MF_A", "MF_B"]].tolist() == pytest.approx([0.9, 0.4, 0.2, 0.25])

    def test_metrics_table_needs_every_matrix(self, tmp_path):
        pytest.importorskip("matplotlib")
        import mt_mf_metrics
        with pytest.raises(FileNotFoundError):
            mt_mf_metrics.metrics_table(mt_mf_run.configurations(["encode2bit"], [], 30, 2), tmp_path)

    def test_size_and_speed(self, tmp_path):
        pytest.importorskip("matplotlib")
        import mt_mf_metrics
        (tmp_path / "encode2bit_standard.tsv").write_text(
            "configuration\tgenome\tdistinct_hashes\ttable_bytes\tsplit_seconds\thash_seconds\n"
            "encode2bit_standard\tRef_A\t100\t2000000\t1.0\t2.0\n"
            "encode2bit_standard\tRef_B\t300\t3120000\t2.0\t4.5\n"
            "encode2bit_standard\tTest_A\t9999\t99000000\t50.0\t90.0\n")
        configurations = mt_mf_run.configurations(["encode2bit"], [], 30, 2).head(1)
        table = mt_mf_metrics.size_and_speed(configurations, tmp_path)
        assert list(table.columns) == ["configuration", "db_size", "db_megabytes", "split_seconds", "hash_seconds"]
        assert table.iloc[0]["configuration"] == "encode2bit_standard"
        assert table.iloc[0][["db_size", "db_megabytes", "split_seconds", "hash_seconds"]].tolist() == pytest.approx(
            [200, 2.6, 1.5, 3.25])

    def test_size_and_speed_needs_every_stats_file(self, tmp_path):
        pytest.importorskip("matplotlib")
        import mt_mf_metrics
        with pytest.raises(FileNotFoundError):
            mt_mf_metrics.size_and_speed(mt_mf_run.configurations(["encode2bit"], [], 30, 2), tmp_path)

    def test_point_labels(self):
        pytest.importorskip("matplotlib")
        import mt_mf_metrics
        table = pd.DataFrame({"hash": ["encode2bit", "murmur3", "encode2bit", "murmur3", "encode2bit", "murmur3"],
                              "mode": ["standard", "standard", "m_25_1", "m_25_1", "standard_g_1_1", "standard_g_1_1"],
                              "MT": [0.9, 0.9, 0.9, 0.8, 0.7, 0.7], "MF": [0.2, 0.2, 0.2, 0.2, 0.1, 0.1]})
        points = mt_mf_metrics.point_labels(table)
        assert points["label"].tolist() == ["standard: all 2 hashes\nm_25_1: encode2bit", "m_25_1: murmur3",
                                            "standard_g_1_1: all 2 hashes"]
        assert points["spaced"].tolist() == [False, False, True]
        assert points["MT"].tolist() == pytest.approx([0.9, 0.8, 0.7])

    def test_metrics_cli(self, mt_mf_results):
        pytest.importorskip("matplotlib")
        _, out, _, _ = mt_mf_results
        results = out.parent / "mt_mf_copy"
        # a copy: the other tests check that the run folder holds only the results of the run
        shutil.copytree(out, results)
        r = _run("mt_mf_metrics.py", "--results", results)
        assert r.returncode == 0, r.stderr
        table = pd.read_csv(results / "metrics.csv")
        assert len(table) == 10 and {"MT_A", "MT_B", "MF_A", "MF_B"} <= set(table.columns)
        same = table.set_index("configuration")
        assert same.loc["encode2bit_standard", "MT"] == pytest.approx(same.loc["murmur3_standard", "MT"])
        for name in ("mt_vs_1-mf.png", "mt_vs_1-mf.svg"):
            assert (results / name).stat().st_size > 0

    def test_metrics_cli_without_stats(self, mt_mf_results, tmp_path):
        """ a results folder made before the stats files existed: metrics.csv as before """
        pytest.importorskip("matplotlib")
        results = tmp_path / "mt_mf"
        shutil.copytree(mt_mf_results[1], results)
        shutil.rmtree(results / "stats")
        r = _run("mt_mf_metrics.py", "--results", results)
        assert r.returncode == 0, r.stderr
        assert "db_size" not in pd.read_csv(results / "metrics.csv").columns
        assert not (results / "db_size_and_speed.png").exists()

    def test_metrics_cli_with_stats(self, mt_mf_results, tmp_path):
        pytest.importorskip("matplotlib")
        results = tmp_path / "mt_mf"
        shutil.copytree(mt_mf_results[1], results)
        r = _run("mt_mf_metrics.py", "--results", results)
        assert r.returncode == 0, r.stderr
        table = pd.read_csv(results / "metrics.csv")
        assert list(table.columns[-4:]) == ["db_size", "db_megabytes", "split_seconds", "hash_seconds"]
        assert len(table) == 10 and (table["db_size"] > 0).all()
        for name in ("db_size_and_speed.png", "db_size_and_speed.svg"):
            assert (results / name).stat().st_size > 0


class TestMatrixMetrics:
    def test_score_matrices_literal(self):
        pytest.importorskip("seaborn")
        import matrix_metrics
        matrix = pd.DataFrame([[0.9, 0.2], [0.4, 0.8]], index=["Test_a.csv", "Test_b.csv"],
                              columns=["Ref_a.csv", "Ref_b.csv"])
        metrics, per_test = matrix_metrics.score_matrices({"run": matrix}, "")
        assert list(metrics.columns) == ["matrix", *ba.matrix_metrics(matrix)]
        row = metrics.iloc[0]
        assert row["matrix"] == "run"
        assert row[["MT", "MF", "separation", "mean_margin", "min_margin", "top1_accuracy"]].tolist() == pytest.approx(
            [0.85, 0.3, 0.55, 0.55, 0.4, 1.0])
        assert per_test["matrix"].tolist() == ["run", "run"]
        assert per_test["margin"].tolist() == pytest.approx([0.7, 0.4])

    def test_cli_round_trip(self, tmp_path):
        """ kmer_split.py -> kmer2hash.py -> kmer_infer.py -> matrix_metrics.py """
        pytest.importorskip("seaborn")
        rnd = random.Random(11)
        a, b = _random_dna(2000, rnd), _random_dna(2000, rnd)
        mutate = lambda s: "".join(c if rnd.random() > 0.02 else rnd.choice("ACGT") for c in s)  # noqa: E731
        names = ["Ref_a", "Ref_b", "Test_a", "Test_b"]
        for name, seq in zip(names, [a, b, mutate(a), mutate(b)]):
            _write_fasta(tmp_path / f"{name}.fna.gz", [seq])
        tables = tmp_path / "tables"
        steps = [["kmer_split", "-k", 21, "-f", *[tmp_path / f"{n}.fna.gz" for n in names], "-o", tmp_path / "kmers"],
                 ["kmer2hash", "-H", "encode2bit", "-f", *[tmp_path / "kmers" / f"{n}_kmers.txt" for n in names],
                  "-o", tables],
                 ["kmer_infer", "-r", tables / "Ref_a.csv", tables / "Ref_b.csv",
                  "-t", tables / "Test_a.csv", tables / "Test_b.csv", "-o", tmp_path / "run1.csv"]]
        for module, *args in steps:
            r = subprocess.run([sys.executable, "-m", f"kraken_alt_hash.{module}", *map(str, args)],
                               capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
        r = _run("matrix_metrics.py", "--matrices", tmp_path / "run1.csv", "--out", tmp_path / "out")
        assert r.returncode == 0, r.stderr
        for name in ("metrics.csv", "per_test.csv", "heatmap.png", "margins.png"):
            assert (tmp_path / "out" / name).stat().st_size > 0
        metrics = pd.read_csv(tmp_path / "out" / "metrics.csv")
        assert metrics["matrix"].tolist() == ["run1"] and metrics.loc[0, "top1_accuracy"] == 1.0

    def test_cli_rejects_two_matrices_with_one_name(self, tmp_path):
        for folder in ("x", "y"):
            (tmp_path / folder).mkdir()
            _write_matrix(tmp_path / folder / "run.csv", [[0.9, 0.2], [0.4, 0.8]],
                          ["Ref_a.csv", "Ref_b.csv"], ["Test_a.csv", "Test_b.csv"])
        r = _run("matrix_metrics.py", "--matrices", tmp_path / "x" / "run.csv", tmp_path / "y" / "run.csv",
                 "--out", tmp_path / "out")
        assert r.returncode != 0 and "two matrices named run" in r.stderr

    def test_cli_rejects_a_test_without_its_reference(self, tmp_path):
        _write_matrix(tmp_path / "run.csv", [[0.9, 0.2], [0.4, 0.8]],
                      ["Ref_a.csv", "Ref_b.csv"], ["Test_a.csv", "Test_c.csv"])
        r = _run("matrix_metrics.py", "--matrices", tmp_path / "run.csv", "--out", tmp_path / "out")
        assert r.returncode != 0 and "Test_c.csv" in r.stderr
        assert not (tmp_path / "out").exists()


@pytest.fixture(scope="module")
def frame_query_grid_run(frame_query_run):
    """ Both frame-query benchmarks on the genomes of frame_query_run, one folder
    per gap pattern as for a grid; returns the genome folder """
    gdir = frame_query_run[0]
    genomes = ["--refs", gdir / "Ref_A.fna.gz", gdir / "Ref_B.fna.gz",
               "--tests", gdir / "Test_A.fna.gz", gdir / "Test_B.fna.gz"]
    for gap in ("1_1", "2_1", "1_2"):
        for script, folder in (("frame_query_benchmark.py", "query1"), ("frame_query_all_benchmark.py", "query_all")):
            r = _run(script, *genomes, "--out", gdir / "grid" / folder / f"g{gap}", "--weight", 12,
                     "--gaps", gap, "--hashes", "encode2bit")
            assert r.returncode == 0, r.stderr
    return gdir


class TestFrameQueryGrid:
    def test_gap_numbers(self):
        import frame_query_grid
        assert frame_query_grid.gap_numbers("g10_5") == (10, 5)
        with pytest.raises(ValueError, match="k30"):
            frame_query_grid.gap_numbers("k30")

    def test_collect_keeps_the_control_once(self, tmp_path):
        import frame_query_grid
        for folder, pattern, seconds in (("g2_1", "g2_1", 1.0), ("g10_1", "g10_1", 2.0)):
            (tmp_path / folder).mkdir()
            pd.DataFrame({"pattern": ["k30", pattern], "database": ["one_frame", "one_frame"],
                          "hash": ["encode2bit"] * 2, "db_build_seconds": [seconds, 3.0]}
                         ).to_csv(tmp_path / folder / "metrics.csv", index=False)
        table = frame_query_grid.collect(str(tmp_path), frame_query_grid.QUERY1_KEYS)
        assert table["pattern"].tolist() == ["k30", "g2_1", "g10_1"]
        # the control of the first folder in name order (g10_1)
        assert table.loc[0, "db_build_seconds"] == 2.0

    def test_collect_needs_results(self, tmp_path):
        import frame_query_grid
        with pytest.raises(FileNotFoundError):
            frame_query_grid.collect(str(tmp_path), frame_query_grid.QUERY1_KEYS)

    def test_grid_table_literal(self):
        import frame_query_grid
        query1 = pd.DataFrame({
            "pattern": ["k30", "g2_1", "g2_1"], "database": ["one_frame", "one_frame", "all_frames"],
            "hash": ["encode2bit"] * 3, "distinct_frames": [1, 1, 2], "db_size": [100, 101, 202],
            "MT": [0.9, 0.8, 0.85], "MF": [0.1, 0.2, 0.25], "min_margin": [0.5, 0.4, 0.3]})
        query_all = pd.DataFrame({
            "pattern": ["k30", "g2_1", "g2_1", "g2_1"], "query": ["one_frame", "one_frame", "all_frames", "all_frames"],
            "score": ["hit", "hit", "hit", "soft"], "hash": ["encode2bit"] * 4,
            "query_distinct": [90, 91, 180, 180], "MT": [0.9, 0.7, 0.75, 0.7],
            "MF": [0.1, 0.2, 0.3, 0.2], "min_margin": [0.5, 0.35, 0.2, 0.35]})
        row = frame_query_grid.grid_table(query1, query_all, "encode2bit").iloc[0].to_dict()
        assert row == {"pattern": "g2_1", "X": 2, "Y": 1, "frames": 3, "distinct_frames": 2,
                       "db_size_one": 101, "db_size_all": 202, "query_distinct_one": 91, "query_distinct_all": 180,
                       "db_one_MT": 0.8, "db_one_MF": 0.2, "db_one_min_margin": 0.4,
                       "db_all_MT": 0.85, "db_all_MF": 0.25, "db_all_min_margin": 0.3,
                       "query_one_MT": 0.7, "query_one_MF": 0.2, "query_one_min_margin": 0.35,
                       "query_hit_MT": 0.75, "query_hit_MF": 0.3, "query_hit_min_margin": 0.2,
                       "query_soft_MT": 0.7, "query_soft_MF": 0.2, "query_soft_min_margin": 0.35}

    def test_grid_array(self):
        import frame_query_grid
        grid = pd.DataFrame({"X": [1, 2, 1], "Y": [1, 1, 3]})
        array, xs, ys = frame_query_grid.grid_array(grid, pd.Series([0.1, 0.2, 0.3]))
        assert xs == [1, 2] and ys == [1, 3]
        np.testing.assert_array_equal(array, [[0.1, 0.3], [0.2, np.nan]])

    def test_cli(self, frame_query_grid_run, tmp_path):
        grid_dir = frame_query_grid_run / "grid"
        r = _run("frame_query_grid.py", "--query1", grid_dir / "query1", "--query-all", grid_dir / "query_all",
                 "--out", tmp_path)
        assert r.returncode == 0, r.stderr
        for name in ("query1_metrics.csv", "query_all_metrics.csv", "grid.csv", "grid.png", "grid.svg"):
            assert (tmp_path / name).stat().st_size > 0
        grid = pd.read_csv(tmp_path / "grid.csv")
        assert grid["pattern"].tolist() == ["g1_1", "g1_2", "g2_1"]
        assert grid["frames"].tolist() == [2, 3, 3] and grid["distinct_frames"].tolist() == [1, 1, 2]
        # one distinct frame: the database with all frames is the database of frame 0
        x1 = grid[grid["X"] == 1]
        assert (x1["db_size_all"] == x1["db_size_one"]).all() and (x1["db_all_MT"] == x1["db_one_MT"]).all()
        query1 = pd.read_csv(tmp_path / "query1_metrics.csv")
        assert (query1["pattern"] == "k12").sum() == 1

    def test_cli_equals_one_run_of_all_patterns(self, frame_query_grid_run, tmp_path):
        """ the grid of one-pattern folders holds the metrics of one run with all patterns """
        gdir = frame_query_grid_run
        r = _run("frame_query_benchmark.py", "--refs", gdir / "Ref_A.fna.gz", gdir / "Ref_B.fna.gz",
                 "--tests", gdir / "Test_A.fna.gz", gdir / "Test_B.fna.gz", "--out", tmp_path / "together",
                 "--weight", 12, "--gaps", "1_1", "1_2", "2_1", "--hashes", "encode2bit")
        assert r.returncode == 0, r.stderr
        r = _run("frame_query_grid.py", "--query1", gdir / "grid" / "query1", "--query-all",
                 gdir / "grid" / "query_all", "--out", tmp_path / "grid")
        assert r.returncode == 0, r.stderr
        columns = ["pattern", "database", "db_size", "MT", "MF", "min_margin"]
        together = pd.read_csv(tmp_path / "together" / "metrics.csv")[columns]
        collected = pd.read_csv(tmp_path / "grid" / "query1_metrics.csv")[columns]
        pd.testing.assert_frame_equal(collected, together)

    def test_cli_unknown_hash_results(self, frame_query_grid_run, tmp_path):
        grid_dir = frame_query_grid_run / "grid"
        r = _run("frame_query_grid.py", "--query1", grid_dir / "query1", "--query-all", grid_dir / "query_all",
                 "--out", tmp_path, "--hash", "murmur3")
        assert r.returncode != 0 and "murmur3" in r.stderr
