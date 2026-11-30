import numpy as np
from itertools import product
import graphviz
import os
import pickle
import gzip
import math


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path


 # TODO: convert this into log space so there aren't underflow issues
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

    # the 20 amino acids
    possible_observations = ['A', 'C', 'D', 'E', 'F', 'G', 
                             'H', 'I', 'K', 'L', 'M', 'N',
                             'P', 'Q', 'R', 'S', 'T', 'V',
                             'W', 'Y']

    alpha: np.ndarray
    beta: np.ndarray

    # i want this local to the object so it isn't just floating in free space
    freqs: dict

    def __init__(self, file_path: str):
        '''
        Read a .hmm file in from file_path
        '''

        # add flanking states with None layer indicator
        self.active_states = [('N', None), ('C',None), ('J', None)]
        self.silent_states = [('S', None), ('B', None), ('E', None), ('T', None)]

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

        # tNN = tCC = tJJ = L / (L+3)
        log_l_l3 = - math.log(self.length / (self.length + 3))
        self.a[(('N', None), ('N', None))] = log_l_l3
        self.a[(('C', None), ('C', None))] = log_l_l3
        self.a[(('J', None), ('J', None))] = log_l_l3
        # tNB = tCT = tJB = 3 / (L+3)
        log_3_l3 = - math.log(3 / (self.length + 3))
        self.a[(('N', None), ('B', None))] = log_3_l3
        self.a[(('C', None), ('T', None))] = log_3_l3
        self.a[(('J', None), ('B', None))] = log_3_l3
        # tB -> M_1 = 1.0
        self.a[(('B', None), ('M', 1))] = - math.log(1)
        # t M_k -> E = 1.0
        self.a[(('M', self.length), ('E', None))] = - math.log(1)
        # t EC = 0.5
        self.a[(('E', None), ('C', None))] = - math.log(0.5)
        # t EJ = 0.5
        self.a[(('E', None), ('J', None))] = - math.log(0.5)
        # t SN = 1.0
        self.a[(('S', None), ('N', None))] = -math.log(1.0)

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

    # def forward_algorithm(self, observations: list[any]) -> float:
    #     # $\alpha_t(j) = p(o_1, o_2, ..., o_t, q_t = j | \lambda)$
    #     # build P(O) iteratively using the forward algorithm $$O(N^2 T)$$

    #     # alpha is indexed as t, state, so # observations x # states
    #     alpha = np.zeros((len(observations), len(self.states))) # 
    #     # print(alpha)

    #     # find indices of the observations in the possible_observations table
    #     observation_indices = [self.possible_observations.index(o) for o in observations]
    #     # print(observations, observation_indices)

    #     # for each state, compute initial alphas for first step
    #     for j in range(len(self.states)):
    #         # get P(state | start) * P(first observation | state)
    #         alpha[0, j] = self.pi[j] * self.b[j, observation_indices[0]]

    #     # print(alpha[0, :])

    #     # then, for each step, add a new observation to each path

    #     # $$\alpha_t(j) = \sum_{i=1}^n \alpha_{t-1}(i) a_{ij} b_j(o_t)$$

    #     # $$\alpha_{t-1} (i)$$ is stored in alpha[t-1,i]

    #     # bad non-numpy method, but it works
    #     # TODO: modify using numpy.linalg.multi_dot
    #     for t in range(1, len(observations)):
    #         for j in range(len(self.states)):
    #             # print(t, j, [np.round((alpha[t-1, i], self.a_ij[j, i], self.b[j, observation_indices[t]]), 5) for i in range(len(self.states))])
    #             alpha[t, j] = sum([(alpha[t-1, i] * self.a_ij[j, i] * self.b[j, observation_indices[t]]) for i in range(len(self.states))])

    #     # print(alpha)

    #     # store in alpha for later use
    #     self.alpha = alpha

    #     # use np.prod and np.sum across axes
    #     return np.sum(alpha[-1, :])



    #     # TODO: add size checks, dimensions match, etc.

    # def compute_likelihood_given_state_sequence(self, observations, state_sequence):
            
    #         # compute $$P(O,Q) = P(O|Q) * P(Q) = \prod_i P(o_i | q_i) * \prod_i P(q_i | q_{i-1})$$
    
    #         # for example, P(313, hot hot cold) = P(hot|start) * P(hot|hot) * P(cold|hot)
    #         #                                   * P(3|hot) * P(1|hot) * P(3|cold)
    #         # which respectfully come from      = pi[1]        * a[1,1]    * a[0,1]
    #         #                                   * b[1]["3"]* b[1]["1"]* b[0]["3"]
    #         #                                   = .8           * .6         * .4
    #         #                                   * .4       * .2             * .1
    #         #                                   = 0.001536
    #         state_indices = [self.states.index(state) for state in state_sequence]
    
    #         # access pi[first_index]
    #         start = self.pi[state_indices[0]]
    #         prod = start
    #         # find $$P(o_i|q_i)$$ for each pair
    #         for i in range(len(state_sequence) - 1):
    #             # the pair is i and i + 1
    #             # probability of getting state i + 1 given state i
    #             prod *= self.a_ij[state_indices[i+1], state_indices[i]]
    
    #         # now get the b
    #         observation_indices = [self.possible_observations.index(o) for o in observations]
    #         for i in range(len(state_sequence)):
    #             prod *= self.b[state_indices[i], observation_indices[i]]
    
    #         # print(state_sequence, prod)
    #         return prod

    # def naive_likelihood(self, observations: list[any]):
    #     # for a given list of observations O,

    #     # $$P(O) = \sum_Q P(O,Q)$$ where Q are all of the possible hidden state sequences
    #     # this is $$O(N^T)$$

    #     p_o = 0

    #     # create every possible observations-long hidden state sequence
    #     Q = product(self.states, repeat=len(observations))
        
    #     # old version for just three-long observation
    #     # Q = [(i, j, k) for i in self.states for j in self.states for k in self.states]
    #     print(Q)

    #     for q in Q:
    #         # compute the likelihood for each state sequence, $$P(O,Q)$$
    #         p_o += self.compute_likelihood_given_state_sequence(observations, q)
    #     return p_o

    # def forward_algorithm(self, observations: list[any]) -> float:
    #     # $\alpha_t(j) = p(o_1, o_2, ..., o_t, q_t = j | \lambda)$
    #     # build P(O) iteratively using the forward algorithm $$O(N^2 T)$$

    #     # alpha is indexed as t, state, so # observations x # states
    #     alpha = np.zeros((len(observations), len(self.states))) # 
    #     # print(alpha)

    #     # find indices of the observations in the possible_observations table
    #     observation_indices = [self.possible_observations.index(o) for o in observations]
    #     # print(observations, observation_indices)

    #     # for each state, compute initial alphas for first step
    #     for j in range(len(self.states)):
    #         # get P(state | start) * P(first observation | state)
    #         alpha[0, j] = self.pi[j] * self.b[j, observation_indices[0]]

    #     # print(alpha[0, :])

    #     # then, for each step, add a new observation to each path

    #     # $$\alpha_t(j) = \sum_{i=1}^n \alpha_{t-1}(i) a_{ij} b_j(o_t)$$

    #     # $$\alpha_{t-1} (i)$$ is stored in alpha[t-1,i]

    #     # bad non-numpy method, but it works
    #     # TODO: modify using numpy.linalg.multi_dot
    #     for t in range(1, len(observations)):
    #         for j in range(len(self.states)):
    #             # print(t, j, [np.round((alpha[t-1, i], self.a_ij[j, i], self.b[j, observation_indices[t]]), 5) for i in range(len(self.states))])
    #             alpha[t, j] = sum([(alpha[t-1, i] * self.a_ij[j, i] * self.b[j, observation_indices[t]]) for i in range(len(self.states))])

    #     # print(alpha)

    #     # store in alpha for later use
    #     self.alpha = alpha

    #     # use np.prod and np.sum across axes
    #     return np.sum(alpha[-1, :])

    # def backward_algorithm(self, observations: list[any]) -> float:
    #     """
    #     compute $\beta_t (i) = p(o_{t+1}, o_{t+2}, ..., o_T | q_t = i)$ using reverse of the forward method
    #     """

    #     # beta is indexed as t, state, so # observations x # states
    #     # proabilities start as 1 for state T, so just initializing that here
    #     beta = np.ones((len(observations), len(self.states)))

    #     # find indices of the observations in the possible_observations table
    #     observation_indices = [self.possible_observations.index(o) for o in observations]

    #     # then, for each step, add a new observation to each path
        
    #     # $$\beta_t(i) = \sum_{j=1}^n a_{ij} b_j(o_{t+1})\beta_{t+1}(j)$$

    #     # $$\beta_{t+1} (i)$$ is stored in beta[t+1,i]

    #     # bad non-numpy method, but it works
    #     # TODO: modify using numpy.linalg.multi_dot
    #     for t in range(len(observations)-2, -1, -1): # go through t backwards since b_t depends on b_{t+1}, i.e. T-1, T-2, ..., 0
    #         for i in range(len(self.states)):
    #             beta[t, i] = sum([(self.a_ij[j, i] * self.b[j, observation_indices[t+1]] * beta[t+1,j]) for j in range(len(self.states))])

    #     # store in beta for later use
    #     self.beta = beta

    #     # return $$p(O | \lambda) = \sum_{j=1}^n \pi_j b_j(o_1)\beta_1(j)$$ but this is 1-indexed and python is 0-indexed

    #     return sum([(self.pi[j] * self.b[j, observation_indices[0]] * beta[0,j]) for j in range(len(self.states))])

    # def likelihood(self, observations: list[any]) -> float:
    #     """
    #     Compute the likelihood of a particular sequence of observations O:  $$\alpha_t(j) = p(o_1, o_2, ..., o_t, q_t = j | \lambda)$$

    #     There are two ways with N states and a sequence of length T: 
    #     - the naive method which is $$O(N^T)$$ in naive_likelihood
    #     - the forward algorithm which is $$O(N^2 T)$$ in forward_algorithm

    #     This calls the fast forward algorithm.

    #     Parameters:
    #     observations: a list of observations, likely strings, numbers, etc. converted to list of indices by the self.possible_observations object

    #     Returns:
    #     float of the likelihood, must be between 0 and 1. if you call the method for all possible observation sequences, the probability should sum to 1 (or near it cuz of rounding issues)
    #     """
    #     return self.forward_algorithm(observations)

    # def decode(self, observations: list[any]) -> tuple[list[int], list[any]]:
    #         """
    #         Compute the most probable sequence of states $q_1, ..., q_T$ given series of observations $o_1, ..., o_T$
    
    #         Uses Viterbi algorithm
    
    #         This is a similar algorithm to likelihood, except you take the max probability at each step, and track the backsteps
    #         """
           

    
    #         # alpha is indexed as t, state, so # observations x # states
    #         v_t = np.zeros((len(observations), len(self.states))) # 
    #         backprop = [0] * len(observations)
    #         # print(alpha)
    
    #         # find indices of the observations in the possible_observations table
    #         observation_indices = [self.possible_observations.index(o) for o in observations]
    #         # print(observations, observation_indices)
    
    #         # for each state, compute initial v_t for first step
    #         initial_v_t = [0.0] * len(self.states)
    #         for j in range(len(self.states)):
    #             # get P(state | start) * P(first observation | state)
    #             v_t[0, j] = self.pi[j] * self.b[j, observation_indices[0]]
    #             initial_v_t[j] = v_t[0,j]
    
    #         print(initial_v_t)
    #         backprop[0] = initial_v_t.index(max(initial_v_t))
    
    #         # then, for each step, add a new observation to each path
    
    #         # $$v_t(j) = \max_{i=1}^n v_{t-1}(i) a_{ij} b_j(o_t)$$
    
    #         # $$v_{t-1} (i)$$ is stored in v_t[t-1,i]
    
    #         # bad non-numpy method, but it works
    #         # TODO: modify using numpy.linalg.multi_dot
    #         for t in range(1, len(observations)):
    #             max_v_t = 0.0
    #             max_v_index = -1
    #             for j in range(len(self.states)):
    #                 v_t[t, j] = max([(v_t[t-1, i] * self.a_ij[j, i] * self.b[j, observation_indices[t]]) for i in range(len(self.states))])
    #                 if v_t[t,j] > max_v_t:
    #                     max_v_t = v_t[t,j]
    #                     max_v_index = j
    #             backprop[t] = max_v_index
    
    #         return backprop, [self.states[state] for state in backprop]

    # def visualize_graph(self):
    #     graph = graphviz.Digraph('hmm', comment='A hidden Markov model')
    #     graph.attr(rankdir="LR")
        
    #     # add the state nodes and transition probabilities
    #     for i, state in enumerate(self.states):
    #         graph.node(state, f'<{state}<sub>{i}</sub>>')

    #     # add the edges
    #     for i, row in enumerate(self.a_ij):
    #         for j, value in enumerate(row):
    #             print(self.states[i], self.states[j], value)
    #             graph.edge(self.states[i], self.states[j], label = str(value))

    #     # create pi subgraph using HTML table (ChatGPT assistance for this one)
    #     pi = graphviz.Digraph('hmm', comment='pi probabilities')

    #     # creates port for edges to be able to be established
    #     # can access particular cell using "pi:p0:n" for north side, "pi:p0:s" for south side, etc.
    #     cells = "".join(
    #         f'<TD PORT="p{i}" CELLPADDING="2">{round(p, 2)}</TD>'
    #         for i, p in enumerate(self.pi)
    #     )

    #     pi.node(
    #         "pi",
    #         f'''<
    #         <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="1">
    #             <TR>
    #                 <TD COLSPAN="{len(self.pi)}"><B>&pi;</B></TD>
    #             </TR>
    #             <TR>
    #                 {cells}
    #             </TR>
    #         </TABLE>
    #         >''',
    #         shape="plain"
    #     )

    #     # create the b matrix, also written by ChatGPT
    #     b = graphviz.Digraph('B', comment='pi probabilities')
    #     rows = []

    #     # ports are B:b_0_0 or graph.edge('B', node, tailport="b_0_0:s")
    #     for i, row in enumerate(self.b):
    #         cells = "".join(
    #             f'<TD PORT="b_{i}_{j}" CELLPADDING="4">{value:.2f}</TD>'
    #             for j, value in enumerate(row)
    #         )

    #         rows.append(f"""
    #             <TR>
    #                 <TD><B>{self.states[i]}</B></TD>
    #                 {cells}
    #             </TR>
    #         """)

    #     b.node(
    #         "B",
    #         f'''<
    #         <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0">
    #             <TR>
    #                 <TD COLSPAN="{self.b.shape[1] + 1}">
    #                     <B>B</B>
    #                 </TD>
    #             </TR>
    #             <TR>
    #                 <TD></TD>
    #                 {"".join(
    #                     f"<TD><B>{ob}</B></TD>"
    #                     for ob in self.possible_observations
    #                 )}
    #             </TR>
    #             {"".join(rows)}
    #         </TABLE>
    #         >''',
    #         shape="plain"
    #     )

    #     graph.subgraph(pi)
    #     graph.subgraph(b)
    #     graph.render(directory='figure')

def main():
    os.chdir("2_profile_HMM")

    # only read to run once
    # find_mean_residue_frequencies()

    profile_HMM = protein_profile_HMM("../0_cheaterhmmer/hmms/PF18345.hmm.gz")
    profile_HMM.visualize_profile_hmm()

    print(profile_HMM.a)
    print(profile_HMM.b)
    
    # hmm = HMM(  
    #     pi = [.2, .8],
    #     a_ij=np.array([ [.5, .4],
    #                     [.5, .6],
    #                     ]),
    #     b = np.array([[.5, .4, .1],
    #                     [.2, .4, .4]]),
    #     states = ["Cold", "Hot"],
    #     possible_observations=[1,2,3]
    # )

    # hmm.visualize_graph()

    # p_o = hmm.naive_likelihood(observations = [3, 1, 3])
    # print('naive likelihood', round(p_o, 5))

    # # # testing that all possible observations add to 1
    # # pos_obs = [(i, j, k) for i in hmm.possible_observations for j in hmm.possible_observations for k in hmm.possible_observations]
    # # print("Should sum to 1:", sum([hmm.naive_likelihood(o) for o in pos_obs]))

    # # agrees with naive method, nice!
    # fast_likelihood = hmm.likelihood([3, 1, 3])
    # print('forwards', round(fast_likelihood, 5), 'should be same as backwards', round(hmm.backward_algorithm(observations = [3, 1, 3]), 5))

    # dec = hmm.decode(observations = [1,1,3])
    # print(dec)

if __name__ == "__main__":
    main()
