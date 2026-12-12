from datatypes import Genome, Chromosome, Gene, SyntenyBlock

def build_dict(database: list[Genome]) -> dict:
    """
    Divyata
    Go through every gene in the genomes and return a dictionary that maps
    each arabidopsis gene to the list of genes (with their genomes) matched to it.
    """
    gene_dict = {}
    for genome in database:
        for gene in genome:
            if gene.arth_match is not None:
                arth_gene = gene.arth_match
                if arth_gene in gene_dict:
                    gene_dict[arth_gene].append((gene, genome))
                else:
                    gene_dict[arth_gene] = [(gene, genome)]
    return gene_dict

def match_pairs(gene_dict, input_genome: Genome) -> list[tuple]:
    """
    Divyata
    Keep only the matches that belong to the input genome and return them as
    tuples with the chromosome, start and end of the arabidopsis gene, the
    same three things for the matched gene, and then the two gene objects.
    """
    match_pairs = []
    for arth_gene, gene_matches in gene_dict.items():
        for input_gene, genome in gene_matches:
            if genome == input_genome:
                match = (arth_gene.parent, arth_gene.start, arth_gene.end, input_gene.parent, input_gene.start, input_gene.end, arth_gene, input_gene)
                match_pairs.append(match)
    return match_pairs

def chromosome_pairs(match_pairs: list[tuple]) -> dict:
    """
    Divyata
    Group the matches by which arabidopsis chromosome and which input
    chromosome they are on, and return a dictionary of those matches.
    """
    chrom_pairs = {}
    for match in match_pairs:
        chrom_pair = (match[0],match[3])
        if chrom_pair in chrom_pairs:
            chrom_pairs[chrom_pair].append(match)
        else:
            chrom_pairs[chrom_pair] = [match]
    return chrom_pairs

def find_blocks(chrom_pairs: dict, gap_threshold: int, min_gene_threshold: int) -> list[SyntenyBlock]:
    """
    Divyata with debugging by Claude
    For each chromosome pair, sort the matches by arabidopsis position and
    add neighboring genes to the blocks while the gap between genes stays within the
    threshold on both genomes, then return the blocks that are long enough.
    """
    blocks = []
    for (arth_chrom,input_chrom), matches in chrom_pairs.items():
        sorted_matches = sorted(matches, key=lambda match: match[1])
        block = []
        for match in sorted_matches:
            if len(block) == 0:
                block.append(match)
            else:
                prev = block[-1]
                arth_gap = match[1] - prev[2]  #arth_start - prev arth_end
                gene_gap = match[4] - prev[5]  #gene_start - prev gene_end
                if 0 <= arth_gap <= gap_threshold and 0 <= gene_gap <= gap_threshold:
                    block.append(match)
                else:
                    if len(block) >= min_gene_threshold:
                        blocks.append(create_block(arth_chrom, input_chrom, block))
                    block = [match]
        if len(block) >= min_gene_threshold:
            blocks.append(create_block(arth_chrom, input_chrom, block))
    return blocks

def create_block(arth_chrom, input_chrom, matches) -> SyntenyBlock:
    """
    Divyata with debugging by Claude
    Turn one block of matches into a synteny block that records the
    start and end on of the block on both chromosomes and the list of matched gene pairs.
    """
    arth_start = min(m[1] for m in matches)
    arth_end = max(m[2] for m in matches)
    input_start = min(m[4] for m in matches)
    input_end = max(m[5] for m in matches)
    pairs = [(m[6], m[7]) for m in matches]
    synteny_block = SyntenyBlock(arth_chrom, input_chrom, arth_start, arth_end, input_start, input_end, pairs)
    return synteny_block

def find_synteny(database: list[Genome], input_genome: Genome, gap_threshold: int, min_gene_threshold: int) -> list[SyntenyBlock]:
    """
    Divyata
    Find the synteny blocks between arabidopsis and the input genome by
    running the functions above and returning the blocks that are found.
    """
    gene_dict = build_dict(database)
    matches = match_pairs(gene_dict, input_genome)
    pairs = chromosome_pairs(matches)
    synteny_blocks = find_blocks(pairs, gap_threshold, min_gene_threshold)
    return synteny_blocks
