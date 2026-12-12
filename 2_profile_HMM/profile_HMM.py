import numpy as np
import os
import pickle
import gzip
import math
import functools
import tqdm
import random
from line_profiler import profile
import multiprocessing
import time

# for visualizing
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path


 # this is in log space so there aren't underflow issues
 # 100000 products on the order of 0.1 is (0.1)^100000 = 10^-100000 which isn't numerically stable
 # the product of numbers is the same of the sum of the log of numbers
 #     so then the sum of those products would be -100000 which is fine to represent
 # then the sum of numbers is the same as numpy.logaddexp of the numbers

# defines the tuple structure, like ('M', 13) or ('N', None) for states
State = tuple[str, int | None]

class protein_profile_HMM:
    """
    Written by Grady King
    only visualize_profile_hmm was written by ChatGPT GPT-6 Luna High (with manual iteration of the result)
    
    This class can read an .hmm HMMER3/f file from the Protein Data Atlas and
    perform a simplified version of the MSV and forward algorithms described 
    in the HMMER3 documentation, to be used to approximate the
    HMMER3 hmmscan output (for our purposes, finds which proteins in a given genome match with
    cell wall genes in arabidopsis)

    .hmm files describe a profile Hidden Markov Model, a statistical representation of 
    the amino acid sequence of a protein family (a group of almost identical proteins that serve the same function),
    
    this essentially takes a multiple sequence alignment of the sequences and converts it into
    a hidden markov model which is nice since you can, for example, generate a score of how similar a protein
    is to a multiple sequence alignment by scoring ALL possible alignments in quadratic time (forward algorithm),
    not just the highest scoring alignment (which is what BLASTp does)

    you can then use a profile HMM to ask a question like: 
        is this protein sequence related to this protein family, and how much?
        and others but not important for this project
    
    """

    # name of protein family, and the length of the amino acid sequence 
    name: str
    length: int

    # all probabilities are stored as x = - ln(probability) by convention of the .hmm file
    # so converting back to probability requires e^{-x}

    # the below data structures store states, the probabilities of transitioning between the states,
    # and the likelihood of seeing a particular amino acid given the current state
    
    # for profile hidden markov models, the states describe at a particular position in the
    # family sequence, what is the alignment of the query sequence to the family sequence?
    # so a match means the amino acids match at a particular place
    # an insertion (I) means the query sequence has more amino acids (one or more) than the family at that position
    # and a deletion (D) means the query sequence has one less amino acid than the family at that position

    # then the probability of matching, inserting, or deleting differs by position in the amino acid sequence, 
    # and by the Markov assumption, the probability of the current state only depends on the previous state
    # so i describe it as p(current state -> next state), the probability that the current state transitions to a given next state

    # i number the match (M), insertion (I), and deletion (D) states with numbers, and represent that as a tuple of a str and an int

    # transition probabilities a[(state, layer i), (state, layer j)] = p(state S_i -> state S_j)
    # so p(M_12 -> M_13) is a[(('M', 12), ('M', 13))]
    # p(M_5 -> E) is a[(('M',5), ('E', None))]
    a: dict[tuple[State, State], float]

    # observation likelihood b[((M, l), o)] = P(state M_l -> observation o) (also called emission probabilities)
    # probability of seeing a particular amino acid in the query sequence given a state
    # so p(M_1 -> A) = b[(('M', 1), 'A')]
    b: dict[tuple[State, str], float]

    # one of each of these will be made for the length of the query
    # M and I in active states, D in silent states
    layer_states = ['M', 'I', 'D'] 

    # must differentiate between "active" states that consume an observation (next state looks at the next amino acid in the query sequence) 
    # and "silent" states (pg 71 biological sequence analysis)
    # since calculating forward is different for the two
    active_states: list[State]
    silent_states: list[State]

    # MSV states are different, there are fewer and the transitions between them are different
    active_MSV_states: list[State]
    silent_MSV_states: list[State]

    # the 20 amino acids
    possible_observations = ['A', 'C', 'D', 'E', 'F', 'G', 
                             'H', 'I', 'K', 'L', 'M', 'N',
                             'P', 'Q', 'R', 'S', 'T', 'V',
                             'W', 'Y']

    # this is written into in the forward algorithm
    alpha: dict[tuple[State, int], float]

    # this is read from mean_residue_frequencies.pkl
    # i want this local to the object so it isn't just floating in free space
    freqs: dict

    def __init__(self, file_path: str):
        '''
        Written by Grady King

        Read a .hmm file in from file_path, initializing the states for the forward algorithm
        and the MSV algorithm simultaneously
        '''

        # add flanking states with None layer indicator
        # flanking states set up each alignment, with N and C consuming query states without alignment
        # J allows for one query to align to multiple places in a family (in case of repeats)
        # then S is the start, T is the end, and B at the beginning is just a target for N and J, 
        # and E allows for splitting at the end of an alignment either back to J or to end at C or T
        # see profileHMM-lite.png for a nice picture of this
        self.active_states = [('N', None), ('C',None), ('J', None)]
        self.silent_states = [('E', None), ('S', None), ('B', None), ('T', None)]

        self.active_MSV_states = [('N', None), ('C',None), ('J', None)]
        self.silent_MSV_states = [('E', None), ('S', None), ('B', None), ('T', None)]

        # read in all transition states
        self.read_hmm_file(file_path)

        # add in mean amino acid frequencies as defined by find_mean_residue_frequencies()
        # the I, N, J, and C states all just use background frequencies for their observation probabilities
        # so this just reads in those background frequencies calculated from the six genomes to serve as that background
        with open('mean_residue_frequencies.pkl', 'rb') as f:
            # all of these states have these frequencies -> I_n, N, J, and C
            self.freqs = pickle.load(f)

            for n in range(1, self.length+1):
                for amino_acid, freq in self.freqs.items():
                    self.b[('I', n), amino_acid] = - math.log(freq)

            for amino_acid, freq in self.freqs.items():
                self.b[('N', None), amino_acid] = - math.log(freq)
                self.b[('J', None), amino_acid] = - math.log(freq)
                self.b[('C', None), amino_acid] = - math.log(freq)

        # add in transitions in t, as described here https://pubmed.ncbi.nlm.nih.gov/22039361/
        # some are defined by the length of the query sequence L and the length of the model M
        # so they will change every query, defined in forward_algorithm() or MSV()
        # others are constant, defined below
        # also need to take the natural log to be consistent with the rest of the .hmm file

        # tB -> M_1 = 1.0
        self.a[(('B', None), ('M', 1))] = - math.log(1)
        # t M_k -> E = 1.0
        self.a[(('M', self.length), ('E', None))] = - math.log(1)

        # t D_k -> E = 1.0
        self.a[(('D', self.length), ('E', None))] = - math.log(1)

        # t EC = 0.5
        self.a[(('E', None), ('C', None))] = - math.log(0.5)
        # t EJ = 0.5
        self.a[(('E', None), ('J', None))] = - math.log(0.5)
        # t SN = 1.0
        self.a[(('S', None), ('N', None))] = -math.log(1.0)

        # precompute conversion tables, forward and MSV need to know which states point into a given state
        # to know which states to sum/max across. this makes it way faster than summing/chudmaxxing over every state
        # all the time
        self.incoming_active = {
            state: self.find_incoming_active(state)
            for state in self.active_states
        }

        self.incoming_silent = {
            state: self.find_incoming_silent(state)
            for state in self.silent_states
        }

        self.incoming_MSV_active = {
            state: self.find_incoming_MSV_active(state)
            for state in self.active_MSV_states
        }
        
        self.incoming_MSV_silent = {
            state: self.find_incoming_MSV_silent(state)
            for state in self.silent_MSV_states
        }

    def read_hmm_file(self, file_path:str):
        '''
        Written by Grady King
        Given a HMMER3/f .hmm file, reads probabilities into self.a and self.b dicts and self.name and self.length
        '''

        with gzip.open(file_path, 'rt') as f:
            content = f.read().split("\n")
            HMM_start = -1

            for i, line in enumerate(content):

                # read in protein family name and length
                if line.startswith("NAME"):
                    self.name = line.split()[-1]
                if line.startswith("LENG"):
                    self.length = int(line.split()[-1])

                # this is where the probabilities start
                if line.startswith("HMM "):
                    HMM_start = i
                    break

            # make a and b dicts, empty
            self.a = {}
            self.b = {}

            # start at layer 1, which is 5 lines after the HMM line, and skip by 3 until the end
            for l in range(HMM_start+5, len(content), 3):
                if content[l].startswith("//"): # file ends with //
                    break

                # split by spaces, remove empty strings, and remove the last 5 things that are just descriptors
                
                
                match_nums = content[l].split()[:-5] # remove weird numbers at the end, mostly descriptors of the probabilities
                layer = int(match_nums[0])

                # read in observation probabilities for matches in this layer
                for amino_acid, neg_log in zip(self.possible_observations, match_nums[1:]):
                    self.b[(('M', layer),amino_acid)] = float(neg_log)

                # ignore insertion data, since i'm using my own background from mean_residue_frequencies
                # insertion_nums = content[l+1].split()
                
                transition_nums = content[l+2].split()
                transition_nums = [math.inf if x == "*" else float(x) for x in transition_nums]

                # every row of probabilties has some between layer and layer + 1, or layer and layer depending on the diagram
                # did this based on output from https://github.com/lkuchenb/hmmer2pdf
                # m_l -> m_l+1
                self.a[(('M', layer), ('M', layer+1))] = transition_nums[0]

                # m_l -> I_l
                self.a[(('M', layer), ('I', layer))] = transition_nums[1]

                # m_l -> D_l+1
                self.a[(('M', layer), ('D', layer+1))] = transition_nums[2]

                # I_l -> M_l+1
                self.a[(('I', layer), ('M', layer+1))] = transition_nums[3]

                # I_l -> I_l (self-loop)
                self.a[(('I', layer), ('I', layer))] = transition_nums[4]

                # D_l -> M_l+1
                self.a[(('D', layer), ('M', layer+1))] = transition_nums[5]

                # D_l -> D_l+1
                self.a[(('D', layer), ('D', layer+1))] = transition_nums[6]

        # add M and I states to active_states
        self.active_states.extend([('M', i) for i in range(1, self.length + 1)])
        self.active_states.extend([('I', i) for i in range(1, self.length)])

        # MSV has no I or D states (making it faster), so only add M
        self.active_MSV_states.extend([('M', i) for i in range(1, self.length + 1)])

        # add D states to silent_states
        self.silent_states.extend([('D', i) for i in range(2, self.length + 1)])

        # move E state to after all D states, since E depends on the last D
        # states are updated in the order of this list, so E should be last since it depends on other silent states (like D)
        del self.silent_states[0]
        self.silent_states.append(('E', None))
        
        # remove inappropriate edges and states that aren't real and can't hurt you
        del self.a[(('D', 1), ('M', 2))]
        del self.a[(('D', 1), ('D', 2))]
        del self.a[(('D', self.length), ('M', self.length+1))]
        del self.a[(('I', self.length), ('M', self.length+1))]

    def visualize_profile_hmm(
        self,
        output="profile_hmm.png",
        show_emissions=True,
        emission_count=5,
    ):
        """Draw the profile HMM on a fixed grid and save it as a PNG.
        
        Unbelievably complicated matplotlib function written by ChatGPT GPT-6 Luna High
        """

        # Treat match-emission rows as the authoritative set of model layers.
        match_layers = {
            layer
            for (state, amino_acid) in self.b
            for name, layer in [state]
            if name == "M" and layer is not None
        }

        if not match_layers:
            match_layers = set(range(1, self.length + 1))

        max_layer = max(match_layers)

        # Insert states are present between match layers, but not after the last M.
        insert_layers = {
            layer
            for (state, amino_acid) in self.b
            for name, layer in [state]
            if name == "I"
            and layer is not None
            and 1 <= layer < max_layer
        }

        finite_transition_states = {
            state
            for (source, target), logp in self.a.items()
            if np.isfinite(logp)
            for state in (source, target)
        }

        delete_layers = {
            layer
            for name, layer in finite_transition_states
            if name == "D" and layer in match_layers
        }

        states = {
            ("M", layer) for layer in match_layers
        } | {
            ("D", layer) for layer in delete_layers
        } | {
            ("I", layer) for layer in insert_layers
        }

        # Retain flanking states, but don't re-add out-of-range model states
        # from active_states, silent_states, or a.
        states |= {
            state
            for state in (set(self.active_states) | set(self.silent_states))
            if state[1] is None
        }
        for source, target in self.a:
            if source[1] is None:
                states.add(source)
            if target[1] is None:
                states.add(target)

        x_left = {"S": -1.6, "N": -0.6, "B": 0.4}
        x_right = {
            "E": max_layer + 1.4,
            "C": max_layer + 2.4,
            "T": max_layer + 3.4,
        }

        def position(state):
            name, layer = state

            if layer is not None:
                # I_k is shifted right by half a model-column spacing.
                x = layer + (0.9 if name == "I" else 0.4)
                y = {"M": 1.0, "D": 0.0, "I": -1.0}[name]
                return x, y

            if name in x_left:
                return x_left[name], 1.0
            if name in x_right:
                return x_right[name], 1.0
            if name == "J":
                return (max_layer + 1) / 2 + 0.4, -3.1

            raise ValueError(f"Don't know where to place state {state!r}")

        def node_id(state):
            name, layer = state
            return name if layer is None else f"{name}{layer}"

        fig_width = max(10, 1.1 * max_layer + 5)
        fig, ax = plt.subplots(figsize=(fig_width, 7.2))
        ax.set_aspect("equal")
        ax.axis("off")

        def add_two_cubic_arrow(start, c1, c2, join, c3, c4, end):
            """Draw two joined cubic Bézier segments as one arrow."""
            path = Path(
                [start, c1, c2, join, c3, c4, end],
                [
                    Path.MOVETO,
                    Path.CURVE4, Path.CURVE4, Path.CURVE4,
                    Path.CURVE4, Path.CURVE4, Path.CURVE4,
                ],
            )
            return FancyArrowPatch(
                path=path,
                arrowstyle="-|>",
                mutation_scale=8,
                linewidth=0.9,
                color="#333333",
            )

        # Draw transitions behind the nodes. Skip any edge that touches a
        # filtered-out model state, such as M20 or D20.
        for (source, target), logp in self.a.items():
            if source not in states or target not in states:
                continue
            if not np.isfinite(logp):
                continue

            probability = np.exp(-logp)
            start = position(source)
            end = position(target)

            label_x = (start[0] + end[0]) / 2
            label_y = (start[1] + end[1]) / 2 + 0.10

            if source == target:
                x, y = start

                if source[0] == "I":
                    loop_path = Path(
                        [
                            (x - 0.12, y - 0.03),
                            (x - 0.36, y - 0.03),
                            (x - 0.40, y - 0.45),
                            (x,        y - 0.48),
                            (x + 0.40, y - 0.45),
                            (x + 0.36, y - 0.03),
                            (x + 0.12, y - 0.03),
                        ],
                        [
                            Path.MOVETO,
                            Path.CURVE4, Path.CURVE4, Path.CURVE4,
                            Path.CURVE4, Path.CURVE4, Path.CURVE4,
                        ],
                    )
                    patch = FancyArrowPatch(
                        path=loop_path,
                        arrowstyle="-|>",
                        mutation_scale=8,
                        linewidth=0.9,
                        color="#333333",
                    )
                    label_x, label_y = x + 0.35, y - 0.28
                else:
                    # Keep the other state loops above their nodes.
                    patch = FancyArrowPatch(
                        (x - 0.13, y + 0.08),
                        (x + 0.13, y + 0.08),
                        connectionstyle="arc3,rad=1.8",
                        arrowstyle="-|>",
                        mutation_scale=8,
                        linewidth=0.9,
                        color="#333333",
                    )
                    label_x, label_y = x, y + 0.40
                    
            elif source[0] == "M" and target[0] == "D":
                # Keep these labels above the crossing.
                patch = FancyArrowPatch(
                    start, end,
                    connectionstyle="arc3,rad=0.14",
                    arrowstyle="-|>",
                    mutation_scale=8,
                    linewidth=0.9,
                    color="#333333",
                    shrinkA=12,
                    shrinkB=12,
                )
                label_y = 0.72

            elif source[0] == "D" and target[0] == "M":
                # Keep these labels below the crossing.
                patch = FancyArrowPatch(
                    start, end,
                    connectionstyle="arc3,rad=-0.14",
                    arrowstyle="-|>",
                    mutation_scale=8,
                    linewidth=0.9,
                    color="#333333",
                    shrinkA=12,
                    shrinkB=12,
                )
                label_y = 0.28

            elif source[0] == "M" and target[0] == "I":
                # Place M -> I labels near the insert state, away from D -> D.
                patch = FancyArrowPatch(
                    start, end,
                    arrowstyle="-|>",
                    mutation_scale=8,
                    linewidth=0.9,
                    color="#333333",
                    shrinkA=12,
                    shrinkB=12,
                )
                label_x = end[0] - 0.22
                label_y = -0.43

            elif source[0] == "I" and target[0] == "M":
                # Place I -> M labels on the other side of the insert state.
                patch = FancyArrowPatch(
                    start, end,
                    arrowstyle="-|>",
                    mutation_scale=8,
                    linewidth=0.9,
                    color="#333333",
                    shrinkA=12,
                    shrinkB=12,
                )
                label_x = start[0] + 0.22
                label_y = -0.43

            elif source[0] == "E" and target[0] == "J":
                # Route below the model, then approach J's right diamond corner
                # horizontally.
                ex, ey = start
                jx, jy = position(("J", None))
                end = (jx + 0.16, jy)
                join = (jx + 1.0, -3.85)
                patch = add_two_cubic_arrow(
                    start,
                    (ex, -3.85),
                    (jx + 1.6, -3.85),
                    join,
                    (jx + 0.55, -3.85),
                    (jx + 0.55, jy),
                    end,
                )
                label_x = (ex + jx) / 2
                label_y = -3.85

            elif source[0] == "J" and target[0] == "B":
                # Leave J horizontally from its left diamond corner, follow a
                # lower lane, and then curve up into B.
                jx, jy = position(("J", None))
                bx, by = position(("B", None))
                start = (jx - 0.16, jy)
                join = (jx - 1.0, -4.55)
                patch = add_two_cubic_arrow(
                    start,
                    (jx - 0.55, jy),
                    (jx - 0.55, -4.55),
                    join,
                    (jx - 1.7, -4.55),
                    (bx - 0.7, -4.55),
                    (bx, by),
                )
                label_x = (jx + bx) / 2
                label_y = -4.55

            else:
                patch = FancyArrowPatch(
                    start, end,
                    arrowstyle="-|>",
                    mutation_scale=8,
                    linewidth=0.9,
                    color="#333333",
                    shrinkA=12,
                    shrinkB=12,
                )

            ax.add_patch(patch)
            ax.text(
                label_x,
                label_y,
                f"{probability:.3f}",
                fontsize=7,
                ha="center",
                va="center",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.85,
                    "pad": 1,
                },
                zorder=2,
            )

        # Draw visible states over the edges.
        for state in states:
            name, _ = state
            x, y = position(state)

            if name == "M":
                marker, color = "s", "#ff9d4d"
            elif name == "D":
                marker, color = "o", "#dddddd"
            elif name in {"I", "N", "C", "J"}:
                marker, color = "D", "#eeeeee"
            else:
                marker, color = "o", "#eeeeee"

            if name in {"S", "T"}:
                ax.scatter(
                    [x], [y], s=480, marker="o",
                    facecolors="none", edgecolors="#333333", linewidths=1,
                    zorder=3,
                )
                ax.scatter(
                    [x], [y], s=360, marker="o",
                    facecolors="white", edgecolors="#333333", linewidths=1,
                    zorder=3,
                )
            else:
                ax.scatter(
                    [x], [y], s=400, marker=marker,
                    c=color, edgecolors="#333333", linewidths=1,
                    zorder=3,
                )

            label = name if state[1] is None else f"{name}{state[1]}"
            ax.text(x, y, label, ha="center", va="center", fontsize=8, zorder=4)

        # Emissions for states that are actually shown.
        if show_emissions:
            emissions = {}

            for (state, amino_acid), logp in self.b.items():
                if state not in states or not np.isfinite(logp):
                    continue
                emissions.setdefault(state, []).append(
                    (amino_acid, np.exp(-logp))
                )

            for state, values in emissions.items():
                name, _ = state
                if name not in {"M", "I"}:
                    continue

                values.sort(key=lambda item: item[1], reverse=True)
                text = "\n".join(
                    f"{aa} {p:.3f}"
                    for aa, p in values[:emission_count]
                )
                x, y = position(state)

                if name == "M":
                    ax.text(x, y + 0.38, text, ha="center", va="bottom", fontsize=6)
                else:
                    # Leave room below the state for its self-loop.
                    ax.text(x, y - 0.85, text, ha="center", va="top", fontsize=6)

        ax.set_xlim(-2.2, max_layer + 4.0)
        ax.set_ylim(-5.0, 2.2)
        fig.savefig(output, dpi=200, bbox_inches="tight")
        plt.close(fig)

        return output

    @profile
    def forward_algorithm(self, observations: list[str]) -> float:
        '''
        Written by Grady King

        Calculate the full probability of the given observations (a query sequence)
        given the transition and observation probabilities defined in the class

        This is a dynamic programming algorithm better described in the 1_hidden_markov_model folder.
        
        This is modified though, since 
            1) all silent states need to be calculated after all active states, which is why its separated and
            2) we are in negative log probability space, meaning in this: $$\alpha_t(j) = \sum_{i=1}^n \alpha_{t-1}(i) a_{ij} b_j(o_t)$$,
            the sum becomes the np.logaddexp function, and the multiplications become a sum

        '''

        # update the transition probabilities that depend on the length of the observation
        obs_length = len(observations)
        # tNN = tCC = tJJ = L / (L+3)
        log_l_l3 = - math.log(obs_length / (obs_length + 3))
        self.a[(('N', None), ('N', None))] = log_l_l3
        self.a[(('C', None), ('C', None))] = log_l_l3
        self.a[(('J', None), ('J', None))] = log_l_l3
        # tNB = tCT = tJB = 3 / (L+3)
        log_3_l3 = - math.log(3 / (obs_length + 3))
        self.a[(('N', None), ('B', None))] = log_3_l3
        self.a[(('C', None), ('T', None))] = log_3_l3
        self.a[(('J', None), ('B', None))] = log_3_l3

        # all starting states are 0 (- math.log(0))
        self.alpha = {}
        for a_s in self.active_states:
            self.alpha[(a_s, 0)] = math.inf
        for s_s in self.silent_states:
            self.alpha[(s_s, 0)] = math.inf

        # except for S, the start state which has starting probability = 1
        self.alpha[(("S", None), 0)] = - math.log(1)

        for i, amino_acid in enumerate(observations, start = 1):
            
            # active states consume an observation
            for a_s in self.active_states:

                incoming_states: list[State] = self.incoming_active[a_s]

                # calculate $$\alpha_t(j) = \sum_{i=1}^n \alpha_{t-1}(i) a_{ij} b_j(o_t)$$,
                # except we are in negative log linear space, so b_j(o_t) can be brought out, and 
                # for all incoming states (not all states i=1 -> n, since most states have zero probability of transitinoing into any given state)
                # add the previous alpha and the a value together multiplied by negative 1, then subtracted, to end up adding the positive probability
                self.alpha[(a_s, i)] = self.b[(a_s, amino_acid)] \
                      - functools.reduce(np.logaddexp, \
                        [-1 * (self.alpha[(inc_state, i-1)] + self.a[(inc_state, a_s)]) for inc_state in incoming_states])

            # silent states do not consume an observation
            # also this leaves C to last based on the modification we made before
            for s_s in self.silent_states:
                if s_s[0] == "S": # the start state has zero incoming probability, so this makes sure there isn't a divide by zero issue
                    self.alpha[(s_s, i)] = math.inf
                    continue

                incoming_states: list[State] = self.incoming_silent[s_s]

                # silent states have no observation probability, so its removed
                self.alpha[(s_s, i)] = - functools.reduce(np.logaddexp, [-1 * (self.alpha[(inc_state, i)] + self.a[(inc_state, s_s)]) for inc_state in incoming_states])

        # return the negative log probability of T, the last state of the profile,
        # which is the overall probability of the observation sequence given ALL possible alignments together
        return self.alpha[(('T', None), obs_length)]

    @profile
    def find_incoming_active(self, active_state: State) -> list[State]:
        '''
        Written by Grady King
        Kinda clunky way to encode the structure of a profileHMM using a match case
        Given the active_state, which states point into it? (which are the states needed for the forward/MSV calculation)
        '''
        match active_state:
            case ('N', None):
                return [('S', None), ('N', None)]
            case ('C', None):
                return [('E', None), ('C', None)]
            case ('J', None):
                return [('E', None), ('J', None)]
            case ('M', i):
                if i == 1:
                    return [('B', None)]
                elif i == 2:
                    return [('M', 1), ('I', 1)]
                else:
                    return [('M', active_state[1] - 1), ('I', active_state[1] - 1), ('D', active_state[1] - 1)]
            case ('I', i):
                return [('M', i), ('I', i)]
            case _:
                raise ValueError("unsupported event:", active_state[0], active_state[1])
        

    def find_incoming_silent(self, silent_state: State) -> list[State]:
        '''
        Written by Grady King
        Kinda clunky way to encode the structure of a profileHMM using a match case
        Given the active_state, which states point into it? (which are the states needed for the forward/MSV calculation)
        '''
        match silent_state:
            case ('S', None):
                return []
            case ('B', None):
                return [('N', None), ('J', None)]
            case ('E', None):
                return [('M', self.length), ('D', self.length)]
            case ('T', None):
                return [('C', None)]
            case _:
                pass
        if silent_state[0] == "D":
            if silent_state[1] == 2:
                return [('M', 1)]
            elif silent_state[1] is not None:
                return [('M', silent_state[1] - 1), ('D', silent_state[1] - 1)]
        raise ValueError("unsupported event:", silent_state[0], silent_state[1])

    def MSV(self, observations: list[str]) -> float:
        """
        This is a very similar algorithm as the forward algorithm, except
        it has:
        1) a vastly simplified state structure using only match states, no insertion or deletion states
        2) it only scores the best scoring alignment (by using max) instead of all possible alignments (called Vertibi algorithm)

        This is a necessary heuristic since computing the forward score for all genes for all protein families would take ~23 hours.
        Need a way to quickly throw away really bad matches, which MSV does. roughly 38x faster
        """
        # update the transition probabilities that depend on the length of the observation
        obs_length = len(observations)
        # tNN = tCC = tJJ = L / (L+3)
        log_l_l3 = - math.log(obs_length / (obs_length + 3))
        self.a[(('N', None), ('N', None))] = log_l_l3
        self.a[(('C', None), ('C', None))] = log_l_l3
        self.a[(('J', None), ('J', None))] = log_l_l3
        # tNB = tCT = tJB = 3 / (L+3)
        log_3_l3 = - math.log(3 / (obs_length + 3))
        self.a[(('N', None), ('B', None))] = log_3_l3
        self.a[(('C', None), ('T', None))] = log_3_l3
        self.a[(('J', None), ('B', None))] = log_3_l3

        # all starting states are 0
        self.viterbi = {}
        for a_s in self.active_MSV_states:
            self.viterbi[(a_s, 0)] = math.inf
        for s_s in self.silent_MSV_states:
            self.viterbi[(s_s, 0)] = math.inf

        # except for S, the start state which has starting probability = 1
        self.viterbi[(("S", None), 0)] = - math.log(1)

        for i, amino_acid in enumerate(observations, start = 1):
            
            # active states consume an observation
            for a_s in self.active_MSV_states:

                incoming_states: list[State] = self.incoming_MSV_active[a_s]

                # M states only have one incoming state, so no need to compute a minimum
                if a_s[0] == 'M':
                    self.viterbi[(a_s, i)] = self.b[(a_s, amino_acid)] + self.viterbi[(incoming_states[0], i-1)]
                else:
                    # use minimum since we're looking for the highest probability, which in negative log space, is the smallest number
                    self.viterbi[(a_s, i)] = self.b[(a_s, amino_acid)] + min([(self.viterbi[(inc_state, i-1)] + self.a[(inc_state, a_s)]) for inc_state in incoming_states])

            # silent states do not consume an observation
            for s_s in self.silent_MSV_states:
                if s_s[0] == "S":
                    self.viterbi[(s_s, i)] = math.inf
                    continue

                incoming_states: list[State] = self.incoming_MSV_silent[s_s]
                
                self.viterbi[(s_s, i)] = min([(self.viterbi[(inc_state, i)] + self.a[(inc_state, s_s)]) for inc_state in incoming_states])

        # return the negative log probability of T, the last state of the profile
        return self.viterbi[(('T', None), obs_length)]

    def find_incoming_MSV_active(self, active_state: State) -> list[State]:
        '''
        Written by Grady King
        Kinda clunky way to encode the structure of a profileHMM using a match case
        Given the active_state, which states point into it? (which are the states needed for the forward/MSV calculation)
        modified for MSV's simplified architecture
        '''
        match active_state:
            case ('N', None):
                return [('S', None), ('N', None)]
            case ('C', None):
                return [('E', None), ('C', None)]
            case ('J', None):
                return [('E', None), ('J', None)]
            case ('M', i):
                if i == 1:
                    return [('B', None)]
                else:
                    return [('M', i - 1)]
            case _:
                raise ValueError("unsupported MSV event:", active_state[0], active_state[1])
            
    
    def find_incoming_MSV_silent(self, silent_state: State) -> list[State]:
        '''
        Written by Grady King
        Kinda clunky way to encode the structure of a profileHMM using a match case
        Given the active_state, which states point into it? (which are the states needed for the forward/MSV calculation)
        modified for MSV's simplified architecture
        '''
        match silent_state:
            case ('S', None):
                return []
            case ('B', None):
                return [('N', None), ('J', None)]
            case ('E', None):
                return [('M', self.length)]
            case ('T', None):
                return [('C', None)]
            case _:
                pass
        raise ValueError("unsupported MSV event:", silent_state[0], silent_state[1])

# next is to find some sort of significance threshold, so i can declare that a given protein
# would match much better than a random sequence would -> evidence that the protein is actually related to the family
# the paper uses some weird statistical distribution (Gumbel, related to the generalized extreme value distribution)
# but i'm dumb so my idea was to use monte carlo, pass in random sequences, and find a threshold using that
# since i'm doing MSV first as a heuristic filter, then forward second,
# i need to have quite a few runs on MSV to get a very low threshold to combat multiple testing

# another thing mentioned in the paper is that the thresholds vary wildly by length of the query sequence,
# so i need to run this for varying lengths, then probably interpolate between the thresholds i found for the lengths in between
# might take a while to compute...

def monte_carlo_tau_serial(hmm:protein_profile_HMM, n: int=1000000, l: int=50) -> list[float]:
    """
    Wrote by Grady King
    
    Run forward n times with random sequences of length l, to be interpolated or something
    """
    with open('mean_residue_frequencies.pkl', 'rb') as f:
        probs = pickle.load(f)

    population = list(probs.keys())
    vals = list(probs.values())
    rtn = []
    
    for _ in tqdm.trange(n):
        seq = random.choices(population, vals, k = l)
        rtn.append(hmm.forward_algorithm(seq))
    return rtn

def monte_carlo_tau_parallel(hmm:protein_profile_HMM, n: int=1000000, l: int=50) -> list[float]:
    """
    Wrote by Grady King, some parallelization written by ChatGPT
    
    Run forward n times with random sequences of length l, to be interpolated or something

    Re-wrote with 16 parallel processes
    """
    with open('mean_residue_frequencies.pkl', 'rb') as f:
        probs = pickle.load(f)

    population = list(probs.keys())
    vals = list(probs.values())
    with multiprocessing.Pool(16, initializer=_init_worker, initargs=(hmm, population, vals, l)) as pool:
        return pool.map(run_random_forward_algo, range(n), chunksize=max(1, n // (16 * 4)))

# the below two functions were written by ChatGPT as helper functions for the pool
# this makes it so that it can share some characteristics that would otherwise significantly slow the workers
def _init_worker(hmm, population, weights, length):
    global _worker_hmm, _worker_population, _worker_weights
    global _worker_length, _worker_rng

    _worker_hmm = hmm
    _worker_population = population
    _worker_weights = weights
    _worker_length = length
    _worker_rng = random.Random()  # independently seeded in each process

def run_random_forward_algo(_):
    sequence = _worker_rng.choices(
        _worker_population,
        weights=_worker_weights,
        k=_worker_length,
    )
    return _worker_hmm.forward_algorithm(sequence)

def monte_carlo_MSV_serial(hmm:protein_profile_HMM, n: int=1000000, l: int=50) -> list[float]:
    """
    Wrote by Grady King

    Run MSV n times with random sequences of length l, to be interpolated or something
    """
    with open('mean_residue_frequencies.pkl', 'rb') as f:
        probs = pickle.load(f)

    population = list(probs.keys())
    vals = list(probs.values())
    rtn = []
    
    for _ in tqdm.trange(n):
        seq = random.choices(population, vals, k = l)
        rtn.append(hmm.MSV(seq))
    return rtn

def monte_carlo_MSV_parallel(hmm:protein_profile_HMM, n: int=1000000, l: int=50) -> list[float]:
    """
    Wrote by Grady King, , some parallelization written by ChatGPT

    Run MSV n times with random sequences of length l, to be interpolated or something

    Re-wrote with 16 parallel processes
    """
    with open('mean_residue_frequencies.pkl', 'rb') as f:
        probs = pickle.load(f)

    population = list(probs.keys())
    vals = list(probs.values())
    with multiprocessing.Pool(16, initializer=_init_worker, initargs=(hmm, population, vals, l)) as pool:
        return pool.map(run_random_MSV_algo, range(n), chunksize=max(1, n // (16 * 4)))

# written by ChatGPT as helper functions for the pool
# this makes it so that it can share some characteristics that would otherwise significantly slow the workers
def run_random_MSV_algo(_):
    sequence = _worker_rng.choices(
        _worker_population,
        weights=_worker_weights,
        k=_worker_length,
    )
    return _worker_hmm.MSV(sequence)

def monte_carlo_both(hmm:protein_profile_HMM, n: int=1000000, l: int=50) -> list[float]:
    """
    Written by Grady King
    
    Run both MSV and Forward with same random sequences to see how scores compare.

    This gives easy evidence that a low MSV value likely makes a low forward value, so 
    you can filter potential targets by running it through MSV first and removing the low-scoring
    ones
    """
    with open('mean_residue_frequencies.pkl', 'rb') as f:
        probs = pickle.load(f)
    
    population = list(probs.keys())
    vals = list(probs.values())

    vals_x = []
    vals_y = []
    for _ in tqdm.trange(n):
        seq = random.choices(population, vals, k = l)
        vals_x.append(hmm.forward_algorithm(seq))
        vals_y.append(hmm.MSV(seq))

    plt.plot(vals_x, vals_y, '.')
    plt.xlabel("forward score (e^{-x} = p(sequence))")
    plt.ylabel("MSV score (e^{-x} = p(sequence))")
    plt.title("MSV score is decent approximation of forward score")
    plt.savefig("forward_score_vs_MSV.png", bbox_inches='tight')

def find_mean_residue_frequencies():
    """
    Written by Grady King

    I need to know the base frequencies of amino acids in plants to define background probabilities.

    This takes all the genomes in /inputs/ and counts their frequency, then saves it into mean_residue_frequencies.pkl
    """

    # only get the folders in inputs, which are the six genomes
    genome_folders = [x for x in os.listdir("../inputs/") if os.path.isdir("../inputs/"+x)]

    # read the peptide strings into the peptides list
    peptides: str = ""
    for genome in genome_folders:
        print('counting', genome)
        peptide_fasta = f"../inputs/{genome}/{genome}_pep.fa"
        with open(peptide_fasta, 'r') as f:
            for line in f:
                if line.startswith(">") or line.startswith("transcript"):
                    continue
                peptides += line

    amino_acids = ['A', 'C', 'D', 'E', 'F', 'G', 
                             'H', 'I', 'K', 'L', 'M', 'N',
                             'P', 'Q', 'R', 'S', 'T', 'V',
                             'W', 'Y']

    # count each letter and add to dictionary
    aa_count: dict[str, int] = {}
    for letter in amino_acids:
        aa_count[letter] = peptides.count(letter)


    # to calculate a frequency that adds to one, divide them all by the total count
    sum_count = sum(aa_count.values())

    aa_freq: dict[str,float] = {}
    for letter, s in aa_count.items():
        aa_freq[letter] = s / sum_count

    # write to a pkl
    with open("mean_residue_frequencies.pkl", 'wb+') as f:
        pickle.dump(aa_freq, f)

    print(aa_freq)

    print('sums to:', sum(aa_freq.values()))

def main():
    # makes it so you can run in main directory
    os.chdir("2_profile_HMM")

    # only read to run once
    # find_mean_residue_frequencies()

    # check a specific .hmm file for testing
    profile_HMM = protein_profile_HMM("../0_cheaterhmmer/hmms/PF18345.hmm.gz")
    profile_HMM.forward_algorithm(list("YCRYCKFWLRNGCKYGDKCRFAHYCRY")) # run forward algo to define all arrows (since some only have values after a query)
    profile_HMM.visualize_profile_hmm()

    print(profile_HMM.forward_algorithm(list("YCRYCKFWLRNGCKYGDKCRFAHYCRY")))

    # the random protein sequence has a lower probability (higher negative log probability) than the specially chosen protein sequence above, nice!
    print(profile_HMM.forward_algorithm(list("SVGFKAGVKEYKLTYYTPEYETKDTDI")))

    # multihit versus one hit plus random
    print(profile_HMM.forward_algorithm(list("YCRYCKFWLRNGCKYGDKCRFAHYCRYYCRYCKFWLRNGCKYGDKCRFAHYCRY")))
    print(profile_HMM.forward_algorithm(list("YCRYCKFWLRNGCKYGDKCRFAHYCRYSVGFKAGVKEYKLTYYTPEYETKDTDI")))

    # print(profile_HMM.a)
    # print(profile_HMM.b)

    # same but for MSV
    print(profile_HMM.MSV(list("YCRYCKFWLRNGCKYGDKCRFAHYCRY")))
    print(profile_HMM.MSV(list("SVGFKAGVKEYKLTYYTPEYETKDTDI")))

    # multihit versus one hit plus random
    print(profile_HMM.MSV(list("YCRYCKFWLRNGCKYGDKCRFAHYCRYYCRYCKFWLRNGCKYGDKCRFAHYCRY")))
    print(profile_HMM.MSV(list("YCRYCKFWLRNGCKYGDKCRFAHYCRYSVGFKAGVKEYKLTYYTPEYETKDTDI")))
#####################################################
    # time the monte_carlo function calls to compare how fast the algorithms and serial vs parallel is
    # start = time.monotonic()
    # monte_carlo_tau_serial(profile_HMM, n = 10000)
    # print("monte carlo serial:", time.monotonic() - start)

    start = time.monotonic()
    monte_carlo_tau_parallel(profile_HMM, n = 10000)
    print("monte carlo parallel:", time.monotonic() - start)
    # 8.6x faster with 16 processes on my machine

    start = time.monotonic()
    monte_carlo_MSV_serial(profile_HMM, n = 10000)
    print("MSV serial:", time.monotonic() - start)
    # 33x faster than full forward algorithm

    start = time.monotonic()
    monte_carlo_MSV_parallel(profile_HMM, n = 10000)
    print("MSV parallel:", time.monotonic() - start)
    # 9.6x faster than serial -> 320x faster than forward serial with 16 processes on my machine

    monte_carlo_both(profile_HMM, n = 10000)
    # values seem correlated in forward_score_vs_MSV.png

if __name__ == "__main__":
    main()
