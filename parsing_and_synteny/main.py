import argparse
import pickle

from parsing import initialize_GFF3
from synteny import find_synteny


def main():
    """
    Claude prompted by Divyata
    Find synteny blocks between arabidopsis and a input genome.

    Matches each input gene to its closest arabidopsis gene by 3-mer
    composition, then groups the matches into synteny blocks.

    Usage: python main.py gff3_path fasta_path ref_path [options]
    Options: --tmer_bound, --match_bound, --gap_threshold, --min_genes
    """
    p = argparse.ArgumentParser(description="find synteny blocks against arabidopsis")
    p.add_argument("gff3_path", help="annotation file of the input genome")
    p.add_argument("fasta_path", help="gene sequences of the input genome")
    p.add_argument("ref_path", help="pickled 3-mer reference dictionary")
    p.add_argument("--tmer_bound", type=int, default=10)
    p.add_argument("--match_bound", type=int, default=10)
    p.add_argument("--gap_threshold", type=int, default=5_000_000)
    p.add_argument("--min_genes", type=int, default=3)
    args = p.parse_args()

    with open(args.ref_path, "rb") as f:
        ref = pickle.load(f)

    # parse the input genome and match each gene to an arabidopsis gene
    genome = initialize_GFF3(args.gff3_path, args.fasta_path, ref,
                             args.tmer_bound, args.match_bound)
    print("genes kept:", sum(1 for _ in genome))

    # find synteny blocks (arabidopsis database vs. input genome)
    blocks = find_synteny([genome], genome, args.gap_threshold, args.min_genes)
    print("blocks:", len(blocks))
    for b in sorted(blocks, key=lambda b: len(b.pairs), reverse=True):
        print(b.arth_chrom.node_id, b.arth_start, b.arth_end, "->",
              b.gene_chrom.node_id, b.gene_start, b.gene_end,
              len(b.pairs), "genes")

if __name__ == "__main__":
    main()

#see README in main folder for instructions
