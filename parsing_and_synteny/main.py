import argparse
import pickle
from parsing import initialize_GFF3
from synteny import find_synteny

def main():
    p = argparse.ArgumentParser(description="find synteny blocks against arabidopsis")
    p.add_argument("gff3_path", help="annotation file of the target genome")
    p.add_argument("fasta_path", help="gene sequences of the target genome")
    p.add_argument("ref_path", help="pickled 3-mer reference dictionary")
    p.add_argument("--tmer_bound", type=int, default=10)
    p.add_argument("--match_bound", type=int, default=10)
    p.add_argument("--gap_threshold", type=int, default=5_000_000)
    p.add_argument("--min_gene_threshold", type=int, default=3)
    args = p.parse_args()

    with open(args.ref_path, "rb") as f:
        ref = pickle.load(f)

    genome = initialize_GFF3(args.gff3_path, args.fasta_path, ref,
                             args.tmer_bound, args.match_bound)
    blocks = find_synteny([genome], genome, args.gap_threshold, args.min_genes)
    print("blocks:", len(blocks))
    for b in sorted(blocks, key=lambda b: len(b.pairs), reverse=True):
        print(b.arth_chrom.node_id, b.arth_start, b.arth_end, "->",
              b.gene_chrom.node_id, b.gene_start, b.gene_end,
              len(b.pairs), "genes")
