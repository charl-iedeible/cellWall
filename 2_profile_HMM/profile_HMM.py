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


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path


 # this is in log space so there aren't underflow issues
 # 100000 products on the order of 0.1 is (0.1)^100000 = 10^-100000 which isn't numerically stable
 # the product of numbers is the same of the sum of the log of numbers
 #     so then the sum of those products would be -100000 which is fine to represent
 # then the sum of numbers is the same as numpy.logaddexp of the numbers

def find_mean_residue_frequencies():
    """
    Written by Grady King

    I need to know the base frequencies of amino acids in plants to define background probabilities.

    This takes all the genomes and counts their frequency, then saves it into mean_residue_frequencies.pkl
    """
    genome_folders = [x for x in os.listdir("../inputs/") if os.path.isdir("../inputs/"+x)]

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

    aa_count: dict[str, int] = {}
    for letter in amino_acids:
        aa_count[letter] = peptides.count(letter)

    sum_count = sum(aa_count.values())

    aa_freq: dict[str,float] = {}
    for letter, s in aa_count.items():
        aa_freq[letter] = s / sum_count

    with open("mean_residue_frequencies.pkl", 'wb+') as f:
        pickle.dump(aa_freq, f)

    print(aa_freq)

    print('sums to:', sum(aa_freq.values()))

class protein_profile_HMM:
    name: str
    length: int

    # all probabilities are stored as x = - ln(probability) by convention of the .hmm file
    # so converting back to probability requires e^{-x}

    # transition probabilities a[(state, layer i), (state, layer j)] = p(state S_i -> state S_j)
    # so p(M_12 -> M_13) = a[(('M', 12), ('M', 13))]
    # p(M_5 -> E) = a[(('M',5), ('E', None))]
    a: dict[tuple[tuple[str, int | None], tuple[str, int | None]], float]

    # observation likelihood b[((M, l), o)] = P(state M_l -> observation o) (also called emission probabilities)
    # so p(M_1 -> A) = b[(('M', 1), 'A')]
    b: dict[tuple[tuple[str, int | None], str], float]

    # one of each of these will be made for the length of the query
    # M and I in active states, D in silent states
    layer_states = ['M', 'I', 'D'] 

    # must differentiate between "active" states that consume an observation and "silent" states (pg 71 biological sequence analysis)
    # since calculating forward is different for the two
    active_states: list[tuple[str, int|None]]
    silent_states: list[tuple[str, int|None]]

    active_MSV_states: list[tuple[str, int|None]]
    silent_MSV_states: list[tuple[str, int|None]]

    # the 20 amino acids
    possible_observations = ['A', 'C', 'D', 'E', 'F', 'G', 
                             'H', 'I', 'K', 'L', 'M', 'N',
                             'P', 'Q', 'R', 'S', 'T', 'V',
                             'W', 'Y']

    alpha: dict[tuple[tuple[str, int|None], int], float]

    # i want this local to the object so it isn't just floating in free space
    freqs: dict

    def __init__(self, file_path: str):
        '''
        Read a .hmm file in from file_path
        '''

        # add flanking states with None layer indicator
        self.active_states = [('N', None), ('C',None), ('J', None)]
        self.silent_states = [('E', None), ('S', None), ('B', None), ('T', None)]

        self.active_MSV_states = [('N', None), ('C',None), ('J', None)]
        self.silent_MSV_states = [('E', None), ('S', None), ('B', None), ('T', None)]

        self.read_hmm_file(file_path)

        # add in mean amino acid frequencies as defined by find_mean_residue_frequencies()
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
        # are defined by the length of the query sequence L and the length of the model M
        # so they will change every query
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

        # precompute conversion tables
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
        with gzip.open(file_path, 'rt') as f:
            content = f.read().split("\n")
            HMM_start = -1

            for i, line in enumerate(content):
                # print(line)
                if line.startswith("NAME"):
                    self.name = line.split()[-1]
                if line.startswith("LENG"):
                    self.length = int(line.split()[-1])
                if line.startswith("HMM "):
                    HMM_start = i
                    break

            # make a and b dicts, empty
            self.a = {}
            self.b = {}

            # start at layer 1, which is 5 lines after the HMM line, and skip by 3 until the end
            for l in range(HMM_start+5, len(content), 3):
                if content[l].startswith("//"):
                    break

                # split by spaces, remove empty strings, and remove the last 5 things that are just descriptors
                match_nums = content[l].split()[:-5]
                layer = int(match_nums[0])
                for amino_acid, neg_log in zip(self.possible_observations, match_nums[1:]):
                    self.b[(('M', layer),amino_acid)] = float(neg_log)

                # ignore insertion data, since i'm using my own background from mean_residue_frequencies
                # insertion_nums = content[l+1].split()
                
                transition_nums = content[l+2].split()
                transition_nums = [math.inf if x == "*" else float(x) for x in transition_nums]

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

        self.active_MSV_states.extend([('M', i) for i in range(1, self.length + 1)])

        # add D states to silent_states
        self.silent_states.extend([('D', i) for i in range(2, self.length + 1)])

        # move E state to after all D states, since E depends on the last D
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
        
        Unbelievably complicated function written by ChatGPT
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

                incoming_states: list[tuple[str, int|None]] = self.incoming_active[a_s]

                self.alpha[(a_s, i)] = self.b[(a_s, amino_acid)] \
                      - functools.reduce(np.logaddexp, \
                        [-1 * (self.alpha[(inc_state, i-1)] + self.a[(inc_state, a_s)]) for inc_state in incoming_states])

            # silent states do not consume an observation
            for s_s in self.silent_states:
                if s_s[0] == "S":
                    self.alpha[(s_s, i)] = math.inf
                    continue

                incoming_states: list[tuple[str, int|None]] = self.incoming_silent[s_s]
                # insert code to define which states come into this silent state (on same i)
                
                self.alpha[(s_s, i)] = - functools.reduce(np.logaddexp, [-1 * (self.alpha[(inc_state, i)] + self.a[(inc_state, s_s)]) for inc_state in incoming_states])

        # return the negative log probability of T, the last state of the profile
        return self.alpha[(('T', None), obs_length)]

    @profile
    def find_incoming_active(self, active_state: tuple[str, int | None]) -> list[tuple[str, int | None]]:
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
        

    def find_incoming_silent(self, silent_state: tuple[str, int | None]) -> list[tuple[str, int | None]]:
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
        Compute only vertibi of only matches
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

                incoming_states: list[tuple[str, int|None]] = self.incoming_MSV_active[a_s]

                if a_s[0] == 'M':
                    self.viterbi[(a_s, i)] = self.b[(a_s, amino_acid)] + self.viterbi[(incoming_states[0], i-1)]
                else:
                    self.viterbi[(a_s, i)] = self.b[(a_s, amino_acid)] + min([(self.viterbi[(inc_state, i-1)] + self.a[(inc_state, a_s)]) for inc_state in incoming_states])

            # silent states do not consume an observation
            for s_s in self.silent_MSV_states:
                if s_s[0] == "S":
                    self.viterbi[(s_s, i)] = math.inf
                    continue

                incoming_states: list[tuple[str, int|None]] = self.incoming_MSV_silent[s_s]
                # insert code to define which states come into this silent state (on same i)
                
                self.viterbi[(s_s, i)] = min([(self.viterbi[(inc_state, i)] + self.a[(inc_state, s_s)]) for inc_state in incoming_states])

        # return the negative log probability of T, the last state of the profile
        return self.viterbi[(('T', None), obs_length)]

    def find_incoming_MSV_active(self, active_state: tuple[str, int | None]) -> list[tuple[str, int | None]]:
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
            
    
    def find_incoming_MSV_silent(self, silent_state: tuple[str, int | None]) -> list[tuple[str, int | None]]:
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

def monte_carlo_tau_serial(hmm:protein_profile_HMM, n: int=1000000, l: int=50) -> list[float]:
    """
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
    Run forward n times with random sequences of length l, to be interpolated or something
    """
    with open('mean_residue_frequencies.pkl', 'rb') as f:
        probs = pickle.load(f)

    population = list(probs.keys())
    vals = list(probs.values())
    with multiprocessing.Pool(16, initializer=_init_worker, initargs=(hmm, population, vals, l)) as pool:
        return pool.map(run_random_forward_algo, range(n), chunksize=max(1, n // (16 * 4)))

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
    Run forward n times with random sequences of length l, to be interpolated or something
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
    Run forward n times with random sequences of length l, to be interpolated or something
    """
    with open('mean_residue_frequencies.pkl', 'rb') as f:
        probs = pickle.load(f)

    population = list(probs.keys())
    vals = list(probs.values())
    with multiprocessing.Pool(16, initializer=_init_worker, initargs=(hmm, population, vals, l)) as pool:
        return pool.map(run_random_MSV_algo, range(n), chunksize=max(1, n // (16 * 4)))

def run_random_MSV_algo(_):
    sequence = _worker_rng.choices(
        _worker_population,
        weights=_worker_weights,
        k=_worker_length,
    )
    return _worker_hmm.MSV(sequence)

def monte_carlo_both(hmm:protein_profile_HMM, n: int=1000000, l: int=50) -> list[float]:
    """
    Do both with same sequences to see how scores compare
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

def main():
    os.chdir("2_profile_HMM")

    # only read to run once
    # find_mean_residue_frequencies()

    profile_HMM = protein_profile_HMM("../0_cheaterhmmer/hmms/PF18345.hmm.gz")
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

if __name__ == "__main__":
    main()
