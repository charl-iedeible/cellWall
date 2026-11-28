import pyhmmer
import os
import pandas as pd
import pickle
from pathlib import Path

def big_boy_hmmscan():
    # make intermediates folder and hits_by_sequence
    Path("intermediates/hits_by_sequence").mkdir(parents=True, exist_ok=True)
    
    genome_folders = [x for x in os.listdir("inputs/") if os.path.isdir("inputs/"+x)]
    
    for genome in genome_folders:
        peptide_fasta = f"inputs/{genome}/{genome}_pep.fa"
        
        # using the fasta file, perform a scan over all HMM models
        # to match peptides in the target genomes to arabidopsis cell wall protein families

        # should be digital as described here https://pyhmmer.readthedocs.io/en/latest/examples/active_site.html#Loading-digitized-sequences
        with pyhmmer.easel.SequenceFile(peptide_fasta, digital=True) as sequences:
            
            with pyhmmer.plan7.HMMPressedFile("hmms/pressed") as hmm_db:                
                hits_by_sequence = list(pyhmmer.hmmer.hmmscan(sequences, hmm_db))

            with open(f"intermediates/hits_by_sequence/{genome}_hits_by_sequence.pkl", "wb+") as f:
                pickle.dump(hits_by_sequence, f)

        # results in list of lists of "Hit" objects
        print(genome, "number of hits:", sum([len(list(hits)) for hits in hits_by_sequence]))

def main():
    # only need to run once, writes to intermediates/hits_by_sequence/{genome}_hits_by_sequence.pkl files
    big_boy_hmmscan()


    ######################################################################
    # analyze results of big_boy_hmmscan
    # with open(f"intermediates/hits_by_sequence/alin_hits_by_sequence.pkl", "rb") as f:
    #     alin = pickle.load(f)

    # print(len(alin))
    # print([x for x in alin[0]])

    # # list out some of the hits
    # for hits in alin[0:20]:
    #     all_hit = list(hits)
    #     if len(all_hit) > 0:
    #         for hit in all_hit:
    #             # E value is bonferroni-corrected p-value times number of "targets"
    #             print(hits.query.name, hit.name, hit.score, hit.evalue, hit.pvalue * alin[0].Z, sep = "\t")


    ###################################################################
    # # convert alin to a dictionary of arabidopsis genes -> similar target genes for use in synteny analysis
    # # read in hmm_ids (family names) to arabidopsis genes
    # with open("hmm_to_arabidopsis_gene.pkl", "rb") as f:
    #     hmm_to_arabidopsis_gene = pickle.load(f)

    # # for every arabidopsis gene, contains a set of genes from the given genome that is evolutionarily related (found with hmmscan)
    #     arabidopsis_gene_to_target_gene: dict[str, set] = {}

    # # for every hit in alin, add the hit to arab_gene_to_target_gene, converting family name to arabidopsis genes
    # # and adding the gene to each of the arabidopsis genes
    # for hits in alin:
    #     all_hit = list(hits)
    #     if len(all_hit) > 0:
    #         for hit in all_hit:
    #             # convert the protein family name (hmm id) to set of arabidopsis genes
    #             arab_genes = hmm_to_arabidopsis_gene[hit.name]
    #             # print(arab_genes)

    #             # add the target gene to each of the arabidopsis genes
    #             for arab_gene in arab_genes:
    #                 if arab_gene not in arabidopsis_gene_to_target_gene:
    #                     arabidopsis_gene_to_target_gene[arab_gene] = set()
    #                 arabidopsis_gene_to_target_gene[arab_gene].add(hits.query.name)
    # print(len(arabidopsis_gene_to_target_gene.keys()))



    # print([len(x) for x in arabidopsis_gene_to_target_gene.values()])
    # # display first three items to show what the dict is
    # # print(dict(list(arabidopsis_gene_to_target_gene.items())[0:3]))

    # # this output is crazy, some genes have 1600 associated genes!! lots of overlap... need to fix but will do later once this code is done

    #####################################################
    # re-do above, but for all genomes and saving to file
    # i.e. convert alin to a dictionary of arabidopsis genes -> similar target genes for use in synteny analysis

    # convert each to a dictionary of arabidopsis genes -> similar target genes for use in synteny analysis
    # read in hmm_ids (family names) to arabidopsis genes
    with open("hmm_to_arabidopsis_gene.pkl", "rb") as f:
        hmm_to_arabidopsis_gene = pickle.load(f)

    # make output folder
    Path("intermediates/arabidopsis_gene_to_target_genes").mkdir(parents=True, exist_ok=True)

    hits_by_sequence_in_target_genome_files = [x for x in os.listdir("intermediates/hits_by_sequence") if x.endswith("hits_by_sequence.pkl")]
    for genome_pkl in hits_by_sequence_in_target_genome_files:
        print(genome_pkl)
        with open("intermediates/hits_by_sequence/" + genome_pkl, "rb") as f:
            target_genome_hits = pickle.load(f)

        # for every arabidopsis gene, contains a set of genes from the given genome that is evolutionarily related (found with hmmscan)
        arabidopsis_gene_to_target_genes: dict[str, set] = {}

        for hits in target_genome_hits:
            all_hit = list(hits)
            if len(all_hit) > 0:
                for hit in all_hit:
                    # convert the protein family name (hmm id) to set of arabidopsis genes
                    arab_genes = hmm_to_arabidopsis_gene[hit.name]
    
                    # add the target gene to each of the arabidopsis genes
                    for arab_gene in arab_genes:
                        if arab_gene not in arabidopsis_gene_to_target_genes:
                            arabidopsis_gene_to_target_genes[arab_gene] = set()
                        arabidopsis_gene_to_target_genes[arab_gene].add(hits.query.name)

        # make a table of lengths of the sets to make sure they're all different
        print('number of target genes per arabidopsis gene in count table:\n', pd.Series([len(x) for x in arabidopsis_gene_to_target_genes.values()]).value_counts())

        # remove last 21 letters (_hits_by_sequence.pkl) to get genome name
        genome_name = genome_pkl[0:-21] 

        # write to file
        with open(f"intermediates/arabidopsis_gene_to_target_genes/{genome_name}_arabidopsis_gene_to_target_genes.pkl", "wb+") as f:
            pickle.dump(arabidopsis_gene_to_target_genes, f)
    
            

if __name__ == "__main__":
    main()