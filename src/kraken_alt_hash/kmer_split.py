import argparse
import gzip
import os
from collections.abc import Iterator


def rc(seq):
    """ Create the reverse complement of seq """
    DNA_TRANS = str.maketrans("ACGT", "TGCA")
    return seq.translate(DNA_TRANS)[::-1]


def spaced_offsets(k, gap=None):
    """
    Return the list of positions (offsets) sampled from a window.

    gap = (n_bases, gap_size):
      (1, 1) -> 1010101...
      (2, 1) -> 110110110...
    k is the number of sampled nucleotides (the weight of the pattern),
    so the window span is larger than k when gaps are used.
    If gap is None, a contiguous k-mer is used.
    """
    if gap is None:
        return list(range(k))

    n_bases, gap_size = gap
    if n_bases < 1 or gap_size < 0:
        raise ValueError("-g needs: bases >= 1 and gap size >= 0")

    unit = n_bases + gap_size
    offsets = []
    pos = 0
    while len(offsets) < k:
        if pos % unit < n_bases:
            offsets.append(pos)
        pos += 1
    return offsets


def window_length(k: int, gap: tuple[int, int]) -> int:
    """
    Length L of the window of the all-frames mode, for k sampled nucleotides
    and the pattern gap = (n_bases, gap_size): k / n_bases repeats of n_bases
    sampled and gap_size skipped positions. With a whole number of repeats
    every frame of the pattern samples exactly k nucleotides of the window.
    """
    n_bases, gap_size = gap
    if n_bases < 1 or gap_size < 0 or k % n_bases:
        raise ValueError("--all-frames needs: bases >= 1, gap size >= 0 and -k a multiple of bases "
                         f"(got -k {k} -g {n_bases} {gap_size})")
    return k // n_bases * (n_bases + gap_size)

def frame_offsets(k: int, gap: tuple[int, int]) -> list[list[int]]:
    """
    Return, for each of the n_bases + gap_size frames of the pattern
    gap = (n_bases, gap_size), the offsets sampled from a window of
    window_length(k, gap) positions. Frame (phase) f takes the offsets p with
    (p + f) % (n_bases + gap_size) < n_bases:
      k = 4, gap = (2, 1), window of 6 -> 110110, 101101, 011011
    Frame 0 is spaced_offsets(k, gap).
    """
    n_bases, gap_size = gap
    unit = n_bases + gap_size
    length = window_length(k, gap)
    return [[p for p in range(length) if (p + phase) % unit < n_bases] for phase in range(unit)]

ACGT = frozenset("ACGT")


def canonical_spaced(window, offsets):
    """
    Strand-independent (spaced) k-mer of a window.

    The pattern is applied to the window AND to its reverse complement and the
    lexicographically smaller sample is returned. (Taking min(kmer, rc(kmer))
    of the sampled string is only correct for palindromic patterns: otherwise
    the same locus gives different k-mers on the two strands.)
    """
    fwd = "".join(window[i] for i in offsets)
    rev_window = rc(window)
    rev = "".join(rev_window[i] for i in offsets)
    return fwd if fwd <= rev else rev


def valid_windows(fasta_file: str, span: int) -> Iterator[tuple[int, int, str]]:
    """
    Yield (record, position, window) for every window of span bases of a
    gzipped FASTA file: the 0-based index of the record, the 0-based start of
    the window in that record and the upper-cased bases. Windows do not cross
    records, and windows with ambiguous bases (N, IUPAC codes) are skipped.
    """
    with gzip.open(fasta_file, "rt") as f:
        record = -1
        position = 0  # start of `window` in the record
        window = ""
        for line in f:
            line_seq = line.strip().upper()
            if not line_seq:
                continue
            if line_seq.startswith(">"):
                record += 1
                position = 0
                window = ""  # new record: don't build k-mers across records
                continue

            window += line_seq

            start = 0
            while start + span <= len(window):
                sub = window[start:start + span]
                start += 1
                if not ACGT.issuperset(sub):
                    continue  # ambiguous base inside the window
                yield record, position + start - 1, sub

            window = window[start:]  # keep the last span-1 characters
            position += start

def split_kmers(fasta_file, k, gap=None):
    """ Return the generator of canonical (spaced) kmers; windows with
    ambiguous bases (N, IUPAC codes) are skipped """
    offsets = spaced_offsets(k, gap)
    span = offsets[-1] + 1  # length of the window covered by the pattern

    for _, _, window in valid_windows(fasta_file, span):
        yield canonical_spaced(window, offsets)

def split_frames(fasta_file: str, k: int, gap: tuple[int, int]) -> Iterator[tuple[str, int, int, int]]:
    """
    Yield (kmer, phase, record, position) for all frames of every window of
    window_length(k, gap) bases: n_bases + gap_size canonical spaced k-mers per
    window, in the order of the phase. record and position locate the window
    (see valid_windows); windows with ambiguous bases are skipped as a whole.

    A frame is made strand-independent on the bases it covers: its pattern,
    without the skipped positions at the two ends of the window, is applied to
    both strands of that segment (canonical_spaced). Frame 0 is then the k-mer
    of split_kmers at the same position, and a frame that starts in the gap is
    the k-mer of split_kmers 1..gap_size positions further on. (Applying a
    pattern together with its end gaps to both strands of the whole window
    reads the reverse strand shifted by those gaps, and gives k-mers that the
    one-frame mode never produces.)
    """
    frames = []
    for offsets in frame_offsets(k, gap):
        first = offsets[0]
        frames.append((first, offsets[-1] + 1, [o - first for o in offsets]))

    for record, position, window in valid_windows(fasta_file, window_length(k, gap)):
        for phase, (first, end, offsets) in enumerate(frames):
            yield canonical_spaced(window[first:end], offsets), phase, record, position


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description='Split fasta files into canonical (optionally spaced) k-mers'
    )

    parser.add_argument('-f', '--fasta_files', nargs='+', required=True)
    parser.add_argument('-o', '--output', required=True)
    parser.add_argument('-k', '--kmer_size', type=int, required=True,
                        help='Number of sampled nucleotides in a k-mer')
    parser.add_argument('-g', '--gap', nargs=2, type=int,
                        metavar=('BASES', 'GAP'), default=None,
                        help='Spaced pattern: BASES nucleotides followed by a '
                             'gap of GAP positions. E.g. "-g 1 1" -> 1010101..., '
                             '"-g 2 1" -> 110110110...')
    parser.add_argument('--all-frames', action='store_true',
                        help='With -g: write all BASES + GAP frames of the pattern for '
                             'every window of L = k * (BASES + GAP) / BASES positions, as '
                             'tab-separated lines: k-mer, phase, record, position')

    args = parser.parse_args()

    kmer_size = args.kmer_size
    gap = tuple(args.gap) if args.gap else None

    if args.all_frames and gap is None:
        parser.error("--all-frames requires -g BASES GAP")

    # Validate pattern early
    offsets = spaced_offsets(kmer_size, gap)
    if args.all_frames:
        frames_window = window_length(kmer_size, gap)

    for fasta_path in args.fasta_files:

        if not os.path.exists(fasta_path):
            raise FileNotFoundError(f"FASTA file not found: {fasta_path}")

        print(f"Processing: {fasta_path}...")

        base_name = os.path.basename(fasta_path).split('.fna.gz')[0]
        output_name = os.path.join(args.output, f"{base_name}_kmers.txt")

        if not os.path.exists(args.output):
            os.makedirs(args.output)

        with open(output_name, 'w') as f:
            f.write(f"K-mer size: {kmer_size}\n")
            if gap:
                pattern = "".join("1" if i in set(offsets) else "0"
                                  for i in range(offsets[-1] + 1))
                f.write(f"Spaced pattern: {pattern}\n")
            if args.all_frames:
                f.write(f"Window length: {frames_window}\n")
                f.write("Columns: kmer phase record position\n")
                for kmer, phase, record, position in split_frames(fasta_path, kmer_size, gap):
                    f.write(f"{kmer}\t{phase}\t{record}\t{position}\n")
            else:
                for kmer in split_kmers(fasta_path, kmer_size, gap):
                    f.write(kmer + '\n')

        print(f"  Saved to {output_name}")
