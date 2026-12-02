import os
import time
import argparse
import functools
from collections import defaultdict
import pandas as pd
try:
    from kraken_alt_hash import hashing
    from kraken_alt_hash.hashing import HashTable, GeneralizedHash
except ImportError:  # run as a plain script from inside the folder
    import hashing
    from hashing import HashTable, GeneralizedHash

def kmer2hash(filename, hash_func):
    """ Transform a .txt file with kmers into a hash table"""
    ht = HashTable()
    gen_id = os.path.basename(filename).replace('_kmers.txt', '')

    if not os.path.exists(filename):
        raise FileNotFoundError(f"k-mer file not found: {filename}")

    with open(filename, 'r') as f:
        for line in f:
            # the k-mer is the first column: kmer_split.py --all-frames adds phase, record and position
            kmer = line.strip().split('\t')[0]
            # skip blank lines and kmer_split.py headers ("K-mer size: 21", "Spaced pattern: ...")
            if not kmer or ':' in kmer:
                continue
            kmer_hash = GeneralizedHash(kmer, hash_func)
            ht.add(gen_id, kmer_hash)
    ht.sort()

    return ht


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Read k-mer files, create hash tables and write down them into csv files.',
    )

    parser.add_argument('-f', '--kmer_files', nargs='+', required=True)
    parser.add_argument('-o', '--output', required=True)
    parser.add_argument('-H', '--hash_function', required=True, choices=['murmur3', 'encode2bit', 'polynomial_hash', 'hash_family'], help='Hash function to use (murmur3 is the 128-bit MurmurHash3, hash_family requires -p)')
    parser.add_argument('-s', '--seed', nargs='+', type=int, required=False, default=None, help='Enable masked mode, provide a list of positions to exclude from hashing')
    parser.add_argument('-m', '--minimizer', nargs=2, type=int, required=False, default=None, help='Enable minimizer modem requires two integers: the len of a minimizer and the number of minimizers that will be used for hashing')
    parser.add_argument('-p', '--polyhash', type=int, required=False, default=None, help='Number of hash functions to create, required for and only used with -H hash_family')
    parser.add_argument('-O', '--order', choices=['lex', 'hash', 'kraken2'], default='lex', help='Minimizer ordering: lexicographic (default), 32-bit murmur3 hash of the l-mer, or kraken2 (canonical l-mers ranked by value XOR the Kraken 2 toggle mask, one minimizer per k-mer)')
    parser.add_argument('--mask-first', action='store_true', help='With -O kraken2 and -s: mask the l-mers before ranking them (Kraken 2 spaced seed); default: mask only the chosen l-mer')
    parser.add_argument('-n', '--iterations', type=int, required=False, default=1, help='Number of iterations for speed benchmarking')
    parser.add_argument('-S', '--global_seed', type=int, default=0, required=False, help='Seed of the hash family (default: 0). Tables are only comparable if hashed with the same seed')

    args = parser.parse_args()

    if args.hash_function == 'hash_family' and args.polyhash is None:
        parser.error("-H hash_family requires -p <number of hash functions>")
    if args.polyhash is not None and args.hash_function != 'hash_family':
        parser.error("-p only works with -H hash_family")
    if args.order == 'kraken2' and (args.minimizer is None or args.minimizer[1] != 1):
        parser.error("-O kraken2 needs -m <minimizer length> 1 (one minimizer per k-mer)")
    if args.mask_first and (args.order != 'kraken2' or args.seed is None):
        parser.error("--mask-first only works with -O kraken2 and -s")

    if not os.path.exists(args.output):
        os.makedirs(args.output)

    if args.polyhash is not None:
        functions = hashing.universal_hashing(args.polyhash, seed=args.global_seed)

        if args.seed is not None:
            base = lambda seq: hashing.hash_family_masked(seq, args.seed, functions)
        else:
            base = lambda seq: hashing.hash_family(seq, functions)

    elif args.seed is not None:
        raw_hash_func = getattr(hashing, args.hash_function + '_masked')
        base = functools.partial(raw_hash_func, skip_positions=args.seed)

    else:
        base = getattr(hashing, args.hash_function)

    if args.minimizer is not None:
        w_size, num_var = args.minimizer

        if args.polyhash is not None:
            minimizer_base = lambda seq: hashing.hash_family(seq, functions)
        else:
            minimizer_base = getattr(hashing, args.hash_function)

        if args.order == 'kraken2':
            selected_hash_func = lambda seq: minimizer_base(
                hashing.kraken2_minimizer(seq, w_size, args.seed, args.mask_first))
        elif args.seed is not None:

            selected_hash_func = lambda seq: hashing.minimizer_hash_masked(
                seq, base_hash=minimizer_base, skip_positions=args.seed, w=w_size, var=num_var,
                order=args.order
            )
        else:
            selected_hash_func = lambda seq: hashing.minimizer_hash(
                seq, base_hash=minimizer_base, w=w_size, var=num_var, order=args.order
            )
    else:
        selected_hash_func = base

    iters = args.iterations if args.iterations else 1
    timings = defaultdict(list)

    for i in range(iters):
        if iters > 1:
            print(f"\n--- Iteration {i + 1}/{iters} ---")

        for input_file in args.kmer_files:
            print(f"Processing: {input_file}...")

            start = time.perf_counter()
            hash_table_obj = kmer2hash(input_file, selected_hash_func)
            elapsed = time.perf_counter() - start

            timings[input_file].append(elapsed)
            print(f"  Hashed in {elapsed:.3f} s")
            base_name = os.path.basename(input_file).rsplit('_kmers.txt', 1)[0]

            suffix = f"_n{i + 1}" if iters > 1 else ""
            output_file = os.path.join(args.output, f"{base_name}{suffix}.csv")

            df = pd.DataFrame(list(hash_table_obj.table.items()), columns=['Hash', 'OrganismID'])

            with open(output_file, 'w') as f:
                f.write(f"# Hash function: {args.hash_function}\n")
                if args.polyhash is not None:
                    f.write(f"# Hash family seed: {args.global_seed}\n")
                if iters > 1:
                    f.write(f"# Iteration index: {i + 1}\n")
                df.to_csv(f, index=False)

            print(f"  Saved to {output_file}")

    if iters > 1:
        print(f"\nMean hashing time over {iters} iterations:")
        for input_file, t in timings.items():
            print(f"  {input_file}: {sum(t) / len(t):.3f} s")