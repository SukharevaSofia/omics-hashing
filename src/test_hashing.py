from kraken_alt_hash import hashing
from functools import partial
import pytest

from kraken_alt_hash.hashing import encode2bit, GeneralizedHash, HashTable


class TestHashing:
    """Check the initialization and for equality of two GeneralizedHash objects"""
    seq1 = "ACTGGTCAGCAGCTACGACGACACGACTACGACGG"
    seq2 = "ACTGGTCAGCAACTACTTACATCGACTACGACTTG"

    @pytest.mark.parametrize("function", [hashing.murmur3, partial(hashing.murmur3_masked, skip_positions=(7,)),
                                          hashing.encode2bit, partial(hashing.encode2bit_masked, skip_positions=(7,)),
                                          hashing.polynomial_hash, partial(hashing.polynomial_hash_masked, skip_positions=(7,)),
                                          partial(hashing.hash_family, funcs=hashing.universal_hashing(5)),
                                          partial(hashing.hash_family_masked, funcs=hashing.universal_hashing(5), skip_positions=(7,))])
    def test_generalized_hash(self, function):
        hash1 = hashing.GeneralizedHash(self.seq1, function)
        hash2 = hashing.GeneralizedHash(self.seq2, function)

        # test initialization
        assert isinstance(hash1, GeneralizedHash) and isinstance(hash2, GeneralizedHash)
        assert hasattr(hash1, "value") and  hasattr(hash2, "value")
        assert hasattr(hash1, "seq") and hasattr(hash2, "seq")
        assert hasattr(hash1, "hash_func") and hasattr(hash2, "hash_func")

        #test for equality of hashes
        result = hash1.value == hash2.value
        assert not result


class TestHashtable:
    seq1 = "ACTGGTCAGCAGCTACGACGACACGACTACGACGG"
    seq2 = "ACTGGTCAGCAACTACTTACATCGACTACGACTTG"
    seq3 = "ACTGGTCAGCAGTTACGACGACACGACTACGACGG"
    seq4 = "ACTGACCAGCAACTACTTACATCGACTACGACTTG"

    def test_hash_table(self):
        ht = hashing.HashTable()
        ht2 = hashing.HashTable()

        #check initialization
        assert isinstance(ht, HashTable)
        assert hasattr(ht, "table")

        #check that len method works correctly
        assert len(ht) == 0

        #check that add method works correctly
        ht.add('seq1', hashing.GeneralizedHash(self.seq1, hashing.murmur3))
        ht.add('seq2', hashing.GeneralizedHash(self.seq3, hashing.murmur3))
        assert len(ht) == 2
        ht2.add('seq2', hashing.GeneralizedHash(self.seq2, hashing.murmur3))
        ht2.add('seq4', hashing.GeneralizedHash(self.seq4, hashing.murmur3))
        assert len(ht2) == 2

        # check that merge works
        ht.merge(ht2)
        assert len(ht) == 4

        #check that sort works
        ht.sort()
        assert list(ht.table.keys()) == sorted(ht.table.keys())



# ---------------------------------------------------------------- regression tests for the fixes
import gzip
import random
from kraken_alt_hash import kmer_split


def _write_fna(path, records):
    with gzip.open(path, "wt") as f:
        for i, seq in enumerate(records):
            f.write(f">r{i}\n")
            for j in range(0, len(seq), 60):
                f.write(seq[j:j + 60] + "\n")


def _random_dna(n, seed=0):
    rnd = random.Random(seed)
    return "".join(rnd.choice("ACGT") for _ in range(n))


class TestFixes:
    def test_generalized_hash_eq_compares_other(self):
        a = hashing.GeneralizedHash("x", lambda s: (1, 2, 3))
        b = hashing.GeneralizedHash("y", lambda s: (7, 8, 9))
        assert not (a == b)          # used to be True (min(self) == min(self))
        assert a == hashing.GeneralizedHash("z", lambda s: (1, 5, 6))

    @pytest.mark.parametrize("k,gap", [(21, None), (21, (1, 1)), (21, (2, 1)), (22, (3, 1)), (20, (2, 1))])
    def test_spaced_kmers_strand_symmetric(self, tmp_path, k, gap):
        g = _random_dna(3000)
        _write_fna(tmp_path / "a.fna.gz", [g])
        _write_fna(tmp_path / "b.fna.gz", [kmer_split.rc(g)])
        A = set(kmer_split.split_kmers(str(tmp_path / "a.fna.gz"), k, gap))
        B = set(kmer_split.split_kmers(str(tmp_path / "b.fna.gz"), k, gap))
        assert A == B and len(A) > 0

    def test_ambiguous_bases_skipped(self, tmp_path):
        seq = "ACGTACGTAC" + "N" + "GTACGTACGT"
        _write_fna(tmp_path / "n.fna.gz", [seq])
        kmers = list(kmer_split.split_kmers(str(tmp_path / "n.fna.gz"), 5))
        assert all(set(x) <= set("ACGT") for x in kmers)
        assert len(kmers) == 2 * (10 - 5 + 1)   # windows overlapping the N are dropped

    def test_records_do_not_overlap(self, tmp_path):
        _write_fna(tmp_path / "r.fna.gz", ["ACGTA", "CGTAC"])
        assert len(list(kmer_split.split_kmers(str(tmp_path / "r.fna.gz"), 5))) == 2

    @pytest.mark.parametrize("func", [hashing.murmur3_masked, hashing.encode2bit_masked, hashing.polynomial_hash_masked])
    def test_masked_hash_strand_symmetric(self, func):
        s = _random_dna(30, seed=3)
        skip = (3, 7, 12)
        assert func(s, skip_positions=skip) == func(kmer_split.rc(s), skip_positions=skip)

    def test_masked_minimizer_runs_and_orders(self):
        s = _random_dna(30, seed=5)
        for order in ("lex", "hash"):
            v1 = hashing.minimizer_hash(s, 10, hashing.encode2bit, var=2, order=order)
            v2 = hashing.minimizer_hash_masked(s, 10, [2, 5], hashing.encode2bit, var=2, order=order)
            assert len(v1) == 2 and len(v2) == 2
        with pytest.raises(ValueError):
            hashing.minimizer_hash(s, 10, hashing.encode2bit, order="nope")


# ---------------------------------------------------------------- regression tests for the pipeline fixes
import os
import subprocess
import sys
import mmh3
from kraken_alt_hash import kmer2hash, kmer_infer


def _run(module, *args):
    return subprocess.run([sys.executable, "-m", f"kraken_alt_hash.{module}", *map(str, args)],
                          capture_output=True, text=True)


def _run_script(module, *args):
    """ python <module>.py from inside the package folder, the form used in the README """
    return subprocess.run([sys.executable, f"{module}.py", *map(str, args)],
                          cwd=os.path.dirname(os.path.abspath(kmer_split.__file__)), capture_output=True, text=True)


class TestPipelineFixes:
    def test_spaced_header_not_hashed(self, tmp_path):
        _write_fna(tmp_path / "g.fna.gz", [_random_dna(500, seed=7)])
        r = _run("kmer_split", "-k", 21, "-g", 2, 1, "-f", tmp_path / "g.fna.gz", "-o", tmp_path)
        assert r.returncode == 0, r.stderr
        kmers = set(kmer_split.split_kmers(str(tmp_path / "g.fna.gz"), 21, (2, 1)))
        ht = kmer2hash.kmer2hash(str(tmp_path / "g_kmers.txt"), hashing.encode2bit)
        assert set(ht.table) == {hashing.encode2bit(k) for k in kmers}   # "Spaced pattern: ..." used to be hashed

    def test_csv_header_and_comments_not_loaded(self, tmp_path):
        p = tmp_path / "t.csv"
        p.write_text("# Hash function: murmur3\n# Iteration index: 1\nHash,OrganismID\n5,['a']\n7,['a']\n")
        assert kmer_infer.load_hashes_from_csv(str(p)) == {"5", "7"}   # "Hash" used to be loaded as a hash

    def test_hash_family_comparable_across_runs(self, tmp_path):
        _write_fna(tmp_path / "g.fna.gz", [_random_dna(500, seed=8)])
        _run("kmer_split", "-k", 21, "-f", tmp_path / "g.fna.gz", "-o", tmp_path)
        for out in ("r1", "r2"):
            r = _run("kmer2hash", "-H", "hash_family", "-p", 3, "-f", tmp_path / "g_kmers.txt", "-o", tmp_path / out)
            assert r.returncode == 0, r.stderr
        r1 = kmer_infer.load_hashes_from_csv(str(tmp_path / "r1" / "g.csv"))
        r2 = kmer_infer.load_hashes_from_csv(str(tmp_path / "r2" / "g.csv"))
        assert r1 == r2 and len(r1) > 0   # Jaccard of a genome with itself used to be ~0

    def test_universal_hashing_seed(self):
        f1, f2, f3 = (hashing.universal_hashing(3, seed=s) for s in (1, 1, 2))
        x = 123456789
        assert [f(x) for f in f1] == [f(x) for f in f2] != [f(x) for f in f3]

    def test_encode2bit_long_kmers_do_not_overflow(self):
        for s in ("C" + "A" * 32, "A" * 33, _random_dna(40, seed=9), _random_dna(32, seed=9)):
            assert hashing.encode2bit(s) == int(s.translate(str.maketrans("ACGT", "0123")), 4)

    def test_murmur3_uses_seed(self):
        assert hashing.murmur3("ACGT") == hashing.murmur3("ACGT", seed=0)
        assert hashing.murmur3("ACGT", seed=1) != hashing.murmur3("ACGT", seed=2)
        assert hashing.murmur3_masked("ACGTAC", (1,), seed=1) != hashing.murmur3_masked("ACGTAC", (1,), seed=2)

    def test_generalized_hash_hash_agrees_with_eq(self):
        a = hashing.GeneralizedHash("x", lambda s: (1, 2, 3))
        b = hashing.GeneralizedHash("y", lambda s: (1, 5, 6))
        assert a == b and len({a, b}) == 1

    def test_minimizer_longer_than_kmer_raises(self):
        with pytest.raises(ValueError):
            hashing.minimizer_hash("ACGT", 5, hashing.encode2bit)
        with pytest.raises(ValueError):
            hashing.minimizer_hash_masked("ACGT", 5, [1], hashing.encode2bit)

    @pytest.mark.parametrize("args", [["-H", "hash_family"], ["-H", "murmur3", "-p", "3"],
                                      ["-H", "rc"], ["-H", "rolling_hash", "-s", "3"]])
    def test_cli_rejects_bad_hash_options(self, tmp_path, args):
        r = _run("kmer2hash", *args, "-f", tmp_path / "x_kmers.txt", "-o", tmp_path / "o")
        assert r.returncode == 2, r.stderr   # argparse usage error instead of a traceback

    def test_iterations_report_timing(self, tmp_path):
        (tmp_path / "g_kmers.txt").write_text("K-mer size: 5\nACGTA\nCCGTA\n")
        r = _run("kmer2hash", "-H", "murmur3", "-n", 2, "-f", tmp_path / "g_kmers.txt", "-o", tmp_path / "o")
        assert r.returncode == 0, r.stderr
        assert "Hashed in" in r.stdout and "Mean hashing time" in r.stdout


# ---------------------------------------------------------------- 128-bit murmur3
class TestMurmur3:
    """-H murmur3 is the 128-bit MurmurHash3 (x64 variant) as an unsigned integer"""

    def test_literal_values(self):
        # MurmurHash3_x64_128 with seed 0: h1 = e34bbc7bbc071b6c, h2 = 7a433ca9c49a9347
        assert hashing.murmur3("The quick brown fox jumps over the lazy dog") == 0x7a433ca9c49a9347e34bbc7bbc071b6c
        assert hashing.murmur3("ACGT") == 118752654067643491542773586912256222494
        assert hashing.murmur3("ACGT", seed=1) == 56491544685779767932915357165283949563

    def test_masked_literal_value(self):
        # "ACGTAC" without position 1: "AGTAC" (forward) < "GACGT" (reverse complement)
        assert hashing.murmur3_masked("ACGTAC", (1,)) == 51178148562234441951834164573087500622
        assert hashing.murmur3_masked("ACGTAC", (1,)) == hashing.murmur3("AGTAC")

    def test_values_are_unsigned_128_bit(self):
        kmers = [_random_dna(25, seed=s) for s in range(200)]
        values = [hashing.murmur3(k) for k in kmers]
        assert all(0 <= v < 2 ** 128 for v in values)
        assert max(values) >= 2 ** 127   # the top bit is used: not the 32-bit hash, not signed
        # both 64-bit halves of the x64 variant, the second one in the high bits
        assert values == [(h2 << 64) | h1 for h1, h2 in (mmh3.hash64(k, signed=False) for k in kmers)]

    @pytest.mark.parametrize("options,expected", [
        # k-mers ACGTA and CCGTA
        ([], {"28241482163599545566247188306328190892", "259915566723697905932043390539870642626"}),
        # masked, position 1 skipped: AGTA and CGTA
        (["-s", 1], {"214271361958486344330504261411454379409", "257156753625779016359290446458708465949"}),
        # one minimizer of length 4: ACGT and CCGT
        (["-m", 4, 1], {"118752654067643491542773586912256222494", "113229864631190104185354034735536022864"}),
    ])
    def test_table_holds_exact_128_bit_values(self, tmp_path, options, expected):
        (tmp_path / "g_kmers.txt").write_text("K-mer size: 5\nACGTA\nCCGTA\n")
        r = _run("kmer2hash", "-H", "murmur3", *options, "-f", tmp_path / "g_kmers.txt", "-o", tmp_path / "o")
        assert r.returncode == 0, r.stderr
        assert kmer_infer.load_hashes_from_csv(str(tmp_path / "o" / "g.csv")) == expected


class TestKraken2Minimizer:
    """-O kraken2: canonical l-mers ranked by value XOR the Kraken 2 toggle mask"""

    def test_rank_literal(self):
        # 2 bases: the lowest 4 bits of the toggle mask, 0xD = 13
        assert hashing.kraken2_rank(0, 2) == 13 and hashing.kraken2_rank(12, 2) == 1
        # more than 32 bases: only the lowest 64 bits are toggled
        assert hashing.kraken2_rank(1 << 64, 33) == (1 << 64) + 0xE37E28C4271B5A2D

    def test_toggle_mask_decides_literal(self):
        # canonical 2-mers of TTAC: AA = 0, TA = 12, AC = 1; ranks 13, 1, 12 -> TA (lexicographic order: AA)
        assert hashing.kraken2_minimizer("TTAC", 2) == "TA"

    @pytest.mark.parametrize("skip,mask_first,expected", [
        # canonical 3-mers of GTCA: GAC = 33 (rank 12) and TCA = 52 (rank 25)
        ([], False, "GAC"),
        # GAC is chosen, then masked: AC (forward) < TC (reverse complement)
        ([0], False, "AC"),
        # masked first: AC = 1 (rank 12) and CA = 4 (rank 9)
        ([0], True, "CA"),
    ])
    def test_mask_order_literal(self, skip, mask_first, expected):
        assert hashing.kraken2_minimizer("GTCA", 3, skip, mask_first) == expected

    @pytest.mark.parametrize("mask_first", [False, True])
    def test_strand_symmetric(self, mask_first):
        for seed in range(20):
            s = _random_dna(30, seed=seed)
            assert (hashing.kraken2_minimizer(s, 24, [1, 4, 23], mask_first)
                    == hashing.kraken2_minimizer(kmer_split.rc(s), 24, [1, 4, 23], mask_first))

    def test_minimizer_longer_than_kmer_raises(self):
        with pytest.raises(ValueError):
            hashing.kraken2_minimizer("ACGT", 5)

    @pytest.mark.parametrize("options,expected", [
        ([], {"33"}),                          # GAC
        (["-s", 0], {"1"}),                    # AC
        (["-s", 0, "--mask-first"], {"4"}),    # CA
    ])
    def test_cli_table_literal(self, tmp_path, options, expected):
        (tmp_path / "g_kmers.txt").write_text("K-mer size: 4\nGTCA\n")
        r = _run("kmer2hash", "-H", "encode2bit", "-m", 3, 1, "-O", "kraken2", *options,
                 "-f", tmp_path / "g_kmers.txt", "-o", tmp_path / "o")
        assert r.returncode == 0, r.stderr
        assert kmer_infer.load_hashes_from_csv(str(tmp_path / "o" / "g.csv")) == expected

    @pytest.mark.parametrize("options", [["-O", "kraken2"], ["-m", 3, 2, "-O", "kraken2"],
                                         ["-m", 3, 1, "-O", "kraken2", "--mask-first"],
                                         ["-m", 3, 1, "-s", 0, "--mask-first"]])
    def test_cli_rejects_bad_options(self, tmp_path, options):
        r = _run("kmer2hash", "-H", "encode2bit", *options, "-f", tmp_path / "g_kmers.txt", "-o", tmp_path / "o")
        assert r.returncode == 2, r.stderr


# ---------------------------------------------------------------- all frames of a gap pattern
class TestAllFrames:
    """kmer_split.py --all-frames: every frame of a gap pattern in a window of fixed length"""

    @pytest.mark.parametrize("gap,expected", [((1, 1), 60), ((2, 1), 45), ((3, 1), 40), ((1, 2), 90)])
    def test_window_length(self, gap, expected):
        assert kmer_split.window_length(30, gap) == expected

    @pytest.mark.parametrize("k,gap", [(30, (4, 1)), (5, (2, 1)), (4, (0, 1)), (4, (1, -1))])
    def test_window_length_rejects_bad_patterns(self, k, gap):
        with pytest.raises(ValueError):
            kmer_split.window_length(k, gap)

    @pytest.mark.parametrize("gap,expected", [
        ((1, 1), [[0, 2, 4, 6], [1, 3, 5, 7]]),
        ((2, 1), [[0, 1, 3, 4], [0, 2, 3, 5], [1, 2, 4, 5]]),
        ((1, 2), [[0, 3, 6, 9], [2, 5, 8, 11], [1, 4, 7, 10]]),
    ])
    def test_frame_offsets(self, gap, expected):
        assert kmer_split.frame_offsets(4, gap) == expected

    @pytest.mark.parametrize("gap", [(1, 1), (2, 1), (3, 1), (1, 2)])
    def test_frame_zero_is_the_one_frame_pattern(self, gap):
        frames = kmer_split.frame_offsets(30, gap)
        assert frames[0] == kmer_split.spaced_offsets(30, gap)
        assert len(frames) == sum(gap) and all(len(offsets) == 30 for offsets in frames)

    def test_g1_1_literal(self, tmp_path):
        _write_fna(tmp_path / "g.fna.gz", ["ACTGACTG"])
        frames = list(kmer_split.split_frames(str(tmp_path / "g.fna.gz"), 4, (1, 1)))
        assert frames == [("ATAT", 0, 0, 0), ("CGCG", 1, 0, 0)]

    def test_g2_1_three_frames_per_window(self, tmp_path):
        """ windows of 6 bases: ACGTAC, CGTACG, GTACGT, TACGTA, ACGTAC """
        _write_fna(tmp_path / "g.fna.gz", ["ACGTACGTAC"])
        frames = list(kmer_split.split_frames(str(tmp_path / "g.fna.gz"), 4, (2, 1)))
        assert [(phase, position) for _, phase, _, position in frames] == [
            (phase, position) for position in range(5) for phase in range(3)]
        assert frames[:3] == [("ACTA", 0, 0, 0), ("AGTC", 1, 0, 0), ("CGAC", 2, 0, 0)]
        assert [kmer for kmer, phase, _, _ in frames if phase == 0] == ["ACTA", "CGAC", "CGAC", "ACTA", "ACTA"]
        # frame 1 = 101101 is never built without --all-frames; GACT of GTACGT is AGTC on the other strand
        assert [kmer for kmer, phase, _, _ in frames if phase == 1] == ["AGTC", "CTAG", "AGTC", "TCGA", "AGTC"]
        assert [kmer for kmer, phase, _, _ in frames if phase == 2] == ["CGAC", "CGAC", "ACTA", "ACTA", "CGAC"]

    @pytest.mark.parametrize("k,gap,leads", [
        # frames that start with a used base (frame 0) or in the gap, and their first used position
        (12, (3, 1), {0: 0, 3: 1}),
        (6, (1, 2), {0: 0, 1: 2, 2: 1}),
    ])
    def test_outer_frames_are_the_one_frame_kmers(self, tmp_path, k, gap, leads):
        _write_fna(tmp_path / "g.fna.gz", [_random_dna(500, seed=11)])
        path = str(tmp_path / "g.fna.gz")
        one_frame = list(kmer_split.split_kmers(path, k, gap))
        frames = list(kmer_split.split_frames(path, k, gap))
        windows = 500 - kmer_split.window_length(k, gap) + 1
        assert [position for _, phase, _, position in frames if phase == 0] == list(range(windows))
        for phase, lead in leads.items():
            assert [kmer for kmer, p, _, _ in frames if p == phase] == one_frame[lead:lead + windows]

    def test_inner_frame_equals_masked_kmers(self, tmp_path):
        """ frame 1 of g2_1 (101101...) == the 18-mers of the windows with every third position masked """
        _write_fna(tmp_path / "g.fna.gz", [_random_dna(500, seed=12)])
        path = str(tmp_path / "g.fna.gz")
        frame = [kmer for kmer, phase, _, _ in kmer_split.split_frames(path, 12, (2, 1)) if phase == 1]
        masked = [hashing.masked_canonical(kmer, (1, 4, 7, 10, 13, 16)) for kmer in kmer_split.split_kmers(path, 18)]
        assert frame == masked and len(frame) == 500 - 18 + 1

    @pytest.mark.parametrize("gap", [(1, 1), (2, 1), (3, 1), (1, 2)])
    def test_strand_symmetric(self, tmp_path, gap):
        g = _random_dna(2000, seed=13)
        _write_fna(tmp_path / "a.fna.gz", [g])
        _write_fna(tmp_path / "b.fna.gz", [kmer_split.rc(g)])
        A = sorted(kmer for kmer, _, _, _ in kmer_split.split_frames(str(tmp_path / "a.fna.gz"), 12, gap))
        B = sorted(kmer for kmer, _, _, _ in kmer_split.split_frames(str(tmp_path / "b.fna.gz"), 12, gap))
        assert A == B and len(A) == sum(gap) * (2000 - kmer_split.window_length(12, gap) + 1)

    @pytest.mark.parametrize("seq,expected", [
        ("ACTGACTGNACTGACT", [("ATAT", 0, 0, 0), ("CGCG", 1, 0, 0)]),   # only the first window has no N
        ("ACTGACTN", []),             # the N is skipped by frame 0, but the window is dropped as a whole
        ("ACTGACTR", []),             # IUPAC code
        ("ACTGACT", []),              # shorter than the window of 8
        ("", []),
        ("actgactg", [("ATAT", 0, 0, 0), ("CGCG", 1, 0, 0)]),
    ])
    def test_edge_cases(self, tmp_path, seq, expected):
        _write_fna(tmp_path / "g.fna.gz", [seq])
        assert list(kmer_split.split_frames(str(tmp_path / "g.fna.gz"), 4, (1, 1))) == expected

    def test_records_and_positions(self, tmp_path):
        """ windows stay inside a record; record and position locate the window """
        _write_fna(tmp_path / "g.fna.gz", ["ACTGACTG", "ACTG", "CACTGACTG"])
        frames = list(kmer_split.split_frames(str(tmp_path / "g.fna.gz"), 4, (1, 1)))
        assert frames == [("ATAT", 0, 0, 0), ("CGCG", 1, 0, 0),
                          ("CCGC", 0, 2, 0), ("ATAT", 1, 2, 0), ("ATAT", 0, 2, 1), ("CGCG", 1, 2, 1)]

    @pytest.mark.parametrize("run", [_run, _run_script])
    def test_round_trip(self, tmp_path, run):
        """ kmer_split --all-frames -> kmer2hash -> kmer_infer reader """
        _write_fna(tmp_path / "g.fna.gz", ["ACTGACTG"])
        r = run("kmer_split", "-k", 4, "-g", 1, 1, "--all-frames", "-f", tmp_path / "g.fna.gz", "-o", tmp_path)
        assert r.returncode == 0, r.stderr
        assert (tmp_path / "g_kmers.txt").read_text() == (
            "K-mer size: 4\nSpaced pattern: 1010101\nWindow length: 8\n"
            "Columns: kmer phase record position\nATAT\t0\t0\t0\nCGCG\t1\t0\t0\n")
        r = run("kmer2hash", "-H", "encode2bit", "-f", tmp_path / "g_kmers.txt", "-o", tmp_path / "tables")
        assert r.returncode == 0, r.stderr
        # encode2bit of ATAT and CGCG
        assert kmer_infer.load_hashes_from_csv(str(tmp_path / "tables" / "g.csv")) == {"51", "102"}

    def test_cli_needs_a_gap_pattern(self, tmp_path):
        _write_fna(tmp_path / "g.fna.gz", ["ACTGACTG"])
        r = _run("kmer_split", "-k", 4, "--all-frames", "-f", tmp_path / "g.fna.gz", "-o", tmp_path)
        assert r.returncode == 2 and "--all-frames requires -g" in r.stderr
        assert not (tmp_path / "g_kmers.txt").exists()

    def test_cli_needs_whole_repeats(self, tmp_path):
        _write_fna(tmp_path / "g.fna.gz", ["ACTGACTG"])
        r = _run("kmer_split", "-k", 5, "-g", 2, 1, "--all-frames", "-f", tmp_path / "g.fna.gz", "-o", tmp_path)
        assert r.returncode != 0 and "-k a multiple of bases" in r.stderr
        assert not (tmp_path / "g_kmers.txt").exists()


class TestMissingInput:
    """ A missing input file stops the step with an error: a skipped genome would corrupt the matrix """

    def test_kmer_split_fails(self, tmp_path):
        _write_fna(tmp_path / "g.fna.gz", ["ACGTACGT"])
        r = _run("kmer_split", "-k", 4, "-f", tmp_path / "g.fna.gz", tmp_path / "missing.fna.gz",
                 "-o", tmp_path / "kmers")
        assert r.returncode != 0 and "missing.fna.gz" in r.stderr

    def test_kmer2hash_cli_fails(self, tmp_path):
        r = _run("kmer2hash", "-H", "encode2bit", "-f", tmp_path / "missing_kmers.txt", "-o", tmp_path / "tables")
        assert r.returncode != 0 and "missing_kmers.txt" in r.stderr
        assert not (tmp_path / "tables" / "missing.csv").exists()

    def test_kmer2hash_function_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            kmer2hash.kmer2hash(str(tmp_path / "missing_kmers.txt"), hashing.encode2bit)

    @pytest.mark.parametrize("missing", ["-r", "-t"])
    def test_kmer_infer_fails(self, tmp_path, missing):
        table = tmp_path / "a.csv"
        table.write_text("# Hash function: encode2bit\nHash,OrganismID\n27,['a']\n")
        files = {"-r": table, "-t": table, missing: tmp_path / "missing.csv"}
        r = _run("kmer_infer", "-r", files["-r"], "-t", files["-t"], "-o", tmp_path / "jaccard.csv")
        assert r.returncode != 0 and "missing.csv" in r.stderr
        assert not (tmp_path / "jaccard.csv").exists()
