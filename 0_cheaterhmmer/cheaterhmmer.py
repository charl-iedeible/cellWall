"""
Written by Grady King w/ some ChatGPT assistance

This code takes in the six tree genomes in the /inputs/ folder, 
and using HMMER3 and a description of arabidopsis cell wall families,
finds which proteins in the tree genomes matches with arabidopsis cell wall proteins.

output is the six pickle files in 0_cheaterhmmer/intermediates/arabidopsis_gene_to_target_genes,
which is a dict str -> list of arabidopsis gene IDs to ensemble IDs of the proteins that match
to the same families that the arabidopsis genes match to

Code adapted from identifycellwallgenes.ipynb, very messy version of this final code
"""

import pyhmmer
import os
import pandas as pd
import numpy as np
import pickle
from pathlib import Path

import requests
import time
from tqdm import tqdm

def download_hmms():
    """
    Written by Grady King

    Download all of the .hmm files that the paper says each cell wall gene relates to
    """

    # The .xlsx file comes from a literature review in [this paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10762515/#kiad267-B46) that found all genes in Arabidopsis that relate to cell wall biosynthesis.

    # my goal is to build a model that takes these genes, builds a "profile" of how these proteins look, then I can use the model to predict which genes in a different genome fit with the profile, which are likely also related to cell walls. this file is the laziest possible way of doing that, using the off-the-shelf pyhmmer that calls HMMER3, then I can build from there.
    table_s8 = pd.read_excel("kiad267_supplementary_data.xlsx", sheet_name="Supplemental Table S8", header=1)

    # The Supplemental Table S8 contains each arabidopsis gene related to cell wall biosynthesis, along with basic information about it, which pfam protein families it belongs to, and its sequence. 
    # Let's take the pfam values at face value and download all of those profile HMMs. Then, we could say that if a given protein from a new genome matches one of the profiles from arabidopsis, then it must be a cell wall gene. Exactly where the cutoff will be can be decided later.

    # isolate pfam IDs so I can download them all
    split_pfam = set(table_s8["PFAM (Hmmsearch, E1)"].str.split(';').explode())
    split_pfam.remove('')
    split_pfam.remove(np.nan)

    # download all hmm files using a for loop, requesting from interpro (the database behind pfam)
    os.makedirs("hmms", exist_ok = True)

    for pfam_id in tqdm(list(split_pfam)):
        if not os.path.exists(f"hmms/{pfam_id}.hmm.gz"):
            with open(f"hmms/{pfam_id}.hmm.gz", "wb+") as f:
                with requests.get(f"https://www.ebi.ac.uk/interpro/api/entry/pfam/{pfam_id}?annotation=hmm") as r:
                    f.write(r.content)
            time.sleep(0.25)

    hmms = []
    valid_hmm_paths = []
    paths = [x for x in os.listdir('hmms') if x.endswith(".hmm.gz")]
    for path in paths:
        try:
            with pyhmmer.plan7.HMMFile(f"hmms/{path}", alphabet=pyhmmer.easel.Alphabet.amino()) as hmm:
                hmms.extend(hmm)
                valid_hmm_paths.append(path)
        except:
            continue

    print(len(hmms), "of", len(paths))
    print(hmms[0].name, hmms[0].alphabet)
    pyhmmer.hmmpress(hmms, 'hmms/pressed')

    create_hmm_to_arabidopsis_gene_pkl(hmms, valid_hmm_paths)

def create_hmm_to_arabidopsis_gene_pkl(hmms, valid_hmm_paths):
    '''
    Written by Grady King

    create a dictionary from the name of an hmm to the genes associated with it, 
    when a query protein matches to an hmm family, i can then add that match to
    every arabidopsis gene for that family with this dict
    '''

    # my goal is to build a model that takes these genes, builds a "profile" of how these proteins look, then I can use the model to predict which genes in a different genome fit with the profile, which are likely also related to cell walls. this file is the laziest possible way of doing that, using the off-the-shelf pyhmmer that calls HMMER3, then I can build from there.
    table_s8 = pd.read_excel("kiad267_supplementary_data.xlsx", sheet_name="Supplemental Table S8", header=1)

    # convert table_s8 to have each PFAM on its own row
    table_s8["PFAM (Hmmsearch, E1)"] = table_s8["PFAM (Hmmsearch, E1)"].str.split(';')
    table_s8 = table_s8.explode("PFAM (Hmmsearch, E1)")

    # remove .hmm.gz from valid paths, should be same length as hmm list and same order
    pfam_ids = [x[:-7] for x in valid_hmm_paths]

    pfam_id_to_hmm_id = {}
    for ID, hmm in zip(pfam_ids, hmms):
        pfam_id_to_hmm_id[ID] = hmm.name

    # display first three items to show what the dict is
    dict(list(pfam_id_to_hmm_id.items())[0:3])

    # remove empty rows or pfam ids that errored out or couldn't be downloaded
    table_s8 = table_s8.filter(cond=pd.col("PFAM (Hmmsearch, E1)") != "")
    table_s8 = table_s8.filter(cond=pd.col("PFAM (Hmmsearch, E1)").isin(pfam_id_to_hmm_id))

    table_s8['HMM_id'] = [pfam_id_to_hmm_id[x] for x in table_s8["PFAM (Hmmsearch, E1)"]]
    print(table_s8.head())

    # make dict for hmm_id -> arabidopsis gene
    hmm_to_arab_gene = {}
    for index, row in table_s8.iterrows():
        hmm_id = row['HMM_id']
        arab_id = row['Arabidopsis thaliana gene ID (TAIR assembly)']
        
        if hmm_id not in hmm_to_arab_gene:
            hmm_to_arab_gene[hmm_id] = [arab_id]
        else:
            if arab_id not in hmm_to_arab_gene[hmm_id]:
                hmm_to_arab_gene[hmm_id].append(arab_id)

    # save to file
    with open("hmm_to_arabidopsis_gene.pkl", "wb+") as f:
        pickle.dump(hmm_to_arab_gene, f)

def big_boy_hmmscan():
    """
    Written by Grady King with very minor syntax help with pyhmmer by ChatGPT

    Run hmmscan for every genome, which searches through all of the .hmm files (a flattened version for faster reading)
    and finds which proteins in this genome match to which HMM families
    """
    # make intermediates folder and hits_by_sequence
    Path("intermediates/hits_by_sequence").mkdir(parents=True, exist_ok=True)
    
    genome_folders = [x for x in os.listdir("../inputs/") if os.path.isdir("../inputs/"+x)]
    
    for genome in genome_folders:
        peptide_fasta = f"../inputs/{genome}/{genome}_pep.fa"
        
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
    # only need to run these big functions once, they write results to files

    # change working directory to 0_cheaterhmmer folder
    os.chdir("0_cheaterhmmer")

    # writes to hmms folder and hmm_to_arabidopsis_gene.pkl
    download_hmms()

    # writes to intermediates/hits_by_sequence/{genome}_hits_by_sequence.pkl files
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