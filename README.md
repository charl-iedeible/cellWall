# Re-inventing the Wheel (and getting a square one)

This is our final project for CMU's 02-601 Programming for Scientists class, where inspired from [this paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10762515/#kiad267-s6), 
we sought to find the cell wall genes in six tree genomes (in `inputs`) by comparing it to labelled _Arabidopsis thaliana_ cell wall genes.

To do this, we tried to create approximations of BLAST and HMMER3, which help with the above task, 
and create a synteny analysis to show where these arabidopsis cell wall genes moved to in the target genomes.

Please check out our documentation PDF for more information!

## How to Run
This project is in Python, so you need to have Python downloaded.

Use `git clone https://github.com/charl-iedeible/cellWall.git` to clone the repo locally. Some files are really large, so it might take a few minutes.

Then to download the correct packages, you can either use `uv` or use Python's built in pip.
1) UV: With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, simply run `uv sync` in the directory to download all of the right packages (which is based on `uv.lock`). Then to activate the environment, run `source .venv/bin/activate`. 
2) With base python based on `pyproject.toml`:
```
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
```

Or on Windows in Powershell:
```
python -m venv .venv
./.venv/bin/activate.ps1
python -m pip install -e .
```

Then, from the main directory (using `python` instead of `python3` if on Windows:
- run the cheaterhmmer pipeline with `python3 0_cheaterhmmer/cheaterhmmer.py`
- run the normal HMM with `python3 1_hidden_markov_model/HMM.py`
- run the tests for HMM with `pytest`
- run HMMER-lite with `python3 2_profile_HMM/profileHMM.py`

## Data Sources
The six tree genomes in `/inputs/` were downloaded from [AEGIS](https://projects.ensembl.org/aegis/).

The .hmm files in `0_cheaterhmmer/hmms` were downloaded from the PFAM [InterPro](https://www.ebi.ac.uk/interpro/) API (in `download_hmms` in `cheaterhmmer.py`).

The _Arabidopsis thaliana_ cell wall gene list was downloaded from [Supplemental Table S8](https://pmc.ncbi.nlm.nih.gov/articles/PMC10762515/#sup1).

## Synteny Analysis
After using parsing.py and arth_matches.py to get the Arabidopsis gene matches for an input genome based on the structure of classes in datatypes.py, the code in synteny.py can be run on this data to get a list of synteny blocks, which show conserved regions of genes between Arabidposis and the input genome. These results can be compared between different input species to get an idea of evolutionary relationship in comparison to Arabidopsis in terms of cell wall genes. Additional input parameters are gap threshold (how many base pairs between genes in a synteny block) and minimum gene threshold (minimum genes to make up a block).

Running main.py parses an input genome and then finds synteny blocks between it and the Arabidopsis genome. Main.py uses parsing.py and arth_matches.py to match each gene in the genome to its closest Arabidopsis gene by 3-mer composition, stores the results using the classes in datatypes.py, and then runs synteny.py to find the blocks. A synteny block is a run of genes that stays close together on one Arabidopsis chromosome and one chromosome of the input genome. Blocks can be compared across input species to get an idea of how closely each is related to Arabidopsis in terms of cell wall genes. The program is run as python main.py gff3_path fasta_path ref_path, where the fasta file must come from the same species and release as the gff3 file. Additional inputs are tmer_bound and match_bound (control how loosely genes are matched), gap_threshold (the largest number of base pairs allowed between genes in a block), and min_gene_threshold (the minimum number of genes needed to make a block).

## Future Directions
analysis.py was meant to be the highest level implementation of running all of the methods in a factorial study design. This did not reach functionality with this current implementation, but serves as a skeleton of what comparing our methods to several others could look like.
