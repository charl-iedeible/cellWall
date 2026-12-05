"""
Charlie Deible
This is the wrapper function that will be given to each worker to run-blast lite with different parameters. Used in the 'analyze_function-performance' notebook
"""

from getCandidates import is_interest
import time
from Bio import SeqIO
import pickle

with open('matches.pkl', 'rb') as file:
    blast_matches = pickle.load(file)

# define wrapper function for blast-lite that imap_unordered will call
def run_is_interest(param_tuple: tuple) -> dict:
    start_time = time.time()
    matchIDs = []
    
    for gene in SeqIO.parse(param_tuple[0], 'fasta'):
        if is_interest(gene.seq, param_tuple[1], param_tuple[2], param_tuple[3]):
            matchIDs.append(gene.id)

    run_time = time.time() - start_time

    match = 0
    not_match = 0
    
    for gene in matchIDs:
        if gene in blast_matches:
            match += 1
        else:
            not_match += 1
    
    return {'tmer bound':param_tuple[2], 'match bound':param_tuple[3],
            'run time':run_time,
            'total matches':len(matchIDs), 'num match overlap':match, 'percent match overlap':match/len(blast_matches), 
            'novel matches':not_match, 'percent novel matches':not_match/max(1, len(matchIDs))}