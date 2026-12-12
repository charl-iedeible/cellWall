from datatypes import Node, Genome, Chromosome, Gene
from arth_matches import best_match, load_arth_genes
from getCandidates import get_3mer_dict
from Bio import SeqIO
import re

arth_genes = load_arth_genes("arth_genes_of_interest.fa")

def load_gene_seqs(fasta_path: str) -> dict:
    """
    Claude prompted by Divyata
    Read a fasta file and return a dictionary that maps each gene id to
    the record of its longest transcript.
    """
    best = {}
    for rec in SeqIO.parse(fasta_path, "fasta"):
        m = re.search(r"gene:(\S+)", rec.description)
        gene_id = re.sub(r"\.\d+$", "", m.group(1)) if m else rec.id
        if gene_id not in best or len(rec) > len(best[gene_id]):
            best[gene_id] = rec
    return best

# define genome from GFF3
def initialize_GFF3(filename_GFF3: str, filename_FASTA: str, cell_wall_genes: dict, tmer_bound: int, match_bound: int) -> Genome:
    """
    Divyata with basic structure by Charlie and dubugging by Claude
    Build a Genome from a gff3 file, keeping only genes that match an
    arabidopsis gene by 3-mer composition.
    """
    # turn FASTA into dictionary

    genome_seqs = load_gene_seqs(filename_FASTA)
   
    # initialize a genome object to append appropriate line data to
   
    species_name = 'test_species'#filename.split("/")[-1].split("_gca")[0]
    genome = Genome(species_name=species_name)

    searching = True
    initializing = False
    adding = False

    # line by line, determine if we are searching for parent, initializing parent, or adding nodes

    with open(filename_GFF3) as file:
        for line in file:
            line = line.rstrip()

            if searching:
                # check if beginning of new parent ('###')
                if line == '###':
                    searching = False
                    initializing = True
                    continue
                if line[0] != '#':
                    fields = line.split('\t')
                    attributes = parse_attributes(fields[8])
                    gene_id = attributes.get('ID', '')
                    if gene_id[:6] == 'region':
                        chromo_id = gene_id.split(':')[1]
                        chromo_len = int(fields[4]) - int(fields[3])
                        current_chromo = Chromosome(chromo_id, genome.root, chromo_len)
                        genome.add_node(current_chromo, genome.root)
               
            elif initializing:
                if line[0] == '#':
                    continue
                fields = line.split("\t")  # split tab string into fields
                attributes = parse_attributes(fields[8])   # get dictionary of attributes
                # check if a gene or new chomosome
                gene_id = attributes.get("ID", "")
                if gene_id[:4] == 'gene':
                    querey_seq = genome_seqs.get(gene_id.split(':')[1])
                    if querey_seq:
                        best = best_match(cell_wall_genes, get_3mer_dict(querey_seq.seq), tmer_bound, match_bound)
                        if best is not None:
                            initializing = False
                            adding = True
                            # initialize gene object and append to chromosome object
                            gene_id = gene_id.split(":")[1]
                            current_gene = Gene(gene_id, current_chromo)
                            current_gene.start = int(fields[3])
                            current_gene.end = int(fields[4])
                            current_gene.strand = (fields[6] == '+')
                            current_gene.arth_match = arth_genes.get(best)
                            current_gene.sequence = str(querey_seq.seq)
                            genome.add_node(current_gene, current_chromo)
                        else:
                            initializing = False
                            searching = True
                       
                elif gene_id[:6] == 'region':
                    # initialize chromosome and append to genome object
                    chromo_id = gene_id.split(":")[1]
                    chromo_len = int(fields[4]) - int(fields[3])
                    current_chromo = Chromosome(chromo_id, genome.root, chromo_len)
                    genome.add_node(current_chromo, genome.root)
                    # stay in initializing phase to add genes

            elif adding:
                if line[0] == '#':
                    adding = False
                    initializing = True
                    continue
                fields = line.split("\t")  # split tab string into fields
                if fields[2] == 'mRNA':
                    length = int(fields[4]) - int(fields[3])
                    if current_gene.start == 0 or length > current_gene.end - current_gene.start:
                        current_gene.start = int(fields[3])
                        current_gene.end = int(fields[4])
                        current_gene.strand = (fields[6] == '+')
    return genome          

# parse attributes of line
def parse_attributes(attributes: str) -> dict:
    """
    Divyata and Charlie with dubugging by Claude
    Take the attribute column of a gff3 line and return a dictionary that
    maps each attribute name to its value.
    """
    pairs = {}
    # split lines by semi-colon, then equal sign
    for pair in attributes.split(';'):
        if '=' in pair:
            key, value = pair.split('=',1)
            pairs[key] = value
    return pairs
