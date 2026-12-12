import re
from collections import Counter
from datatypes import Genome, Chromosome, Arth_Gene


def best_match(ref_dict: dict, gene_dict: dict, tmer_bound: int, match_bound: int):
    """
    Claude prompted by Divyata
    Return the ID of the single closest reference gene (highest 3-mer count), or None.
    """
    match_list = []
    for tmer in gene_dict:
        for num_tmer in range(max(0, gene_dict[tmer] - tmer_bound // 2),
                              gene_dict[tmer] + tmer_bound // 2 + 1):
            match = ref_dict.get(tmer, {}).get(num_tmer)
            if match:
                match_list += match

    n = len(gene_dict)
    counts = Counter(match_list)
    passing = {g: c for g, c in counts.items() if n - match_bound <= c <= n}
    if not passing:
        return None
    return max(passing, key=passing.get)


HEADER = re.compile(r"(chr\w+):(\d+)-(\d+) (FORWARD|REVERSE)")

def load_arth_genes(fasta_path: str) -> dict:
    """
    Claude prompted by Divyata
    Read the TAIR FASTA headers into {gene ID: Arth_Gene}, one shared Chromosome per chr.
    """
    genome = Genome("Arabidopsis")
    chromosomes = {}
    arth_genes = {}
    with open(fasta_path) as f:
        for line in f:
            if not line.startswith(">"):
                continue
            gene_id = line[1:].split()[0]
            m = HEADER.search(line)
            if m is None:
                continue
            chrom_id, start, end, strand = m.groups()
            if chrom_id not in chromosomes:
                chromosomes[chrom_id] = Chromosome(chrom_id, genome.root, None)
                genome.add_node(chromosomes[chrom_id], genome.root)
            arth = Arth_Gene(gene_id, chromosomes[chrom_id])
            arth.start = int(start)
            arth.end = int(end)
            arth.strand = (strand == "FORWARD")
            genome.add_node(arth, chromosomes[chrom_id])
            arth_genes[gene_id] = arth
    return arth_genes
