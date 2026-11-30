import numpy as np
from itertools import product
import graphviz
import os
import pickle
import gzip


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

    # transition probability within layers, a[n,i,j] = P(state j_n | state i_{n-1}) = p(i_{n-1} -> j_n)
    # except for i -> i which is p(I_n -> I_n) and m -> i which is p(M_n -> I_n)
    # so i or j would be the M, D, or I state
    a: np.ndarray

    # transition probability in flanking states (S,N,B,E,J,C,T) and B -> M_1, M_k -> E, D_k -> E 
    # where t[i,j] = P(state j | state i) or p(i -> j)
    # stored separately since t doesn't depend on the layer
    t: np.ndarray

    # observation likelihoods within layers, b[n,o] = P(observation o | state M_n) (also called emission probabilities)
    # only need to store the likelihoods for M, since the likelihoods for I are in self.n, and deletion doesn't use an obsevation
    # where o is the index of the observation in possible_observations
    b: np.ndarray

    # null model observation likelihoods, n[o] = P(observation o) within the null model
    # page 39 of HMMER3 user guide says it uses mean residue frequencies in Swiss-Prot 50.8 (October 2006)
    # instead I just calculated it using the .fa files in find_mean_residue_frequencies() see above 
    n: np.ndarray

    layer_states = ['M', 'I', 'D']
    find_ls = {n: ['M', 'I', 'D'].index(n) for n in ['M', 'I', 'D']}
    transition_states = ['S', 'N', 'B', 'E', 'J', 'C', 'T']

    # the 20 amino acids
    possible_observations = ['A', 'C', 'D', 'E', 'F', 'G', 
                             'H', 'I', 'K', 'L', 'M', 'N',
                             'P', 'Q', 'R', 'S', 'T', 'V',
                             'W', 'Y']

    alpha: np.ndarray
    beta: np.ndarray

    def __init__(self, file_path: str):
        '''
        Read a .hmm file in from file_path
        '''

        # n is defined as described above
        with open('mean_residue_frequencies.pkl', 'rb') as f:
            self.n = pickle.load(f).values()

        self.read_hmm_file(file_path)

        # the transitions in t, as described here https://pubmed.ncbi.nlm.nih.gov/22039361/
        # are defined by the length of the query sequence L and the length of the model M
        # so they will change every query
        # tNN = tCC = tJJ = L / (L+3)
        # tNB = tCT = tJB = 3 / (L+3)
        # tB -> M_1 = 1.0
        # t M_k -> E = 1.0
        # t EC = 0.5
        # t EJ = 0.5
    #     self.pi = pi
    #     self.a_ij = a_ij
    #     self.b = b
    #     self.states = states
    #     self.possible_observations = possible_observations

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

            # make a[n, i, j] array full of infinities, since that equals zero probability
            num_layer_states = len(self.layer_states)
            self.a = np.full((self.length, num_layer_states, num_layer_states), np.inf)

            # make b[n,o] array full of infinities
            num_obs = len(self.possible_observations)
            self.b = np.full((self.length, num_obs), np.inf)

            # start at layer 1, which is 5 lines after the HMM line, and skip by 3 until the end
            for l in range(HMM_start+5, len(content), 3):
                # print(content[l])
                if content[l].startswith("//"):
                    break

                # split by spaces, remove empty strings, and remove the last 5 things that are just descriptors
                match_nums = content[l].split()[:-5]
                # print(match_nums)
                layer = int(match_nums[0])
                self.b[layer - 1] = np.asarray(match_nums[1:], dtype=float)

                # ignore insertion data, since i'm using my own background from mean_residue_frequencies
                # insertion_nums = content[l+1].split()
                # self.n = np.asarray(insertion_nums, dtype=float)

                # print(content[l+2])
                transition_nums = content[l+2].split()
                transition_nums = [np.inf if x == "*" else x for x in transition_nums]
                transition_nums = np.asarray(transition_nums, dtype=float)
                # print(transition_nums)
                
                # a[n,i,j] = P(state j_n | state i_{n-1})
                # so a[layer - 1] is a 2d matrix 
                # the file is in order m -> m, m -> i, m -> d, i -> m, i -> i, d -> m, d -> d
                # so then for example the second would go into a[layer - 1, index(i), index(m)]
                
                self.a[layer - 1, self.find_ls['M'], self.find_ls['M']] = transition_nums[0]
                self.a[layer - 1, self.find_ls['I'], self.find_ls['M']] = transition_nums[1]
                self.a[layer - 1, self.find_ls['D'], self.find_ls['M']] = transition_nums[2]
                self.a[layer - 1, self.find_ls['M'], self.find_ls['I']] = transition_nums[3]
                self.a[layer - 1, self.find_ls['I'], self.find_ls['I']] = transition_nums[4]
                self.a[layer - 1, self.find_ls['M'], self.find_ls['D']] = transition_nums[5]
                self.a[layer - 1, self.find_ls['D'], self.find_ls['D']] = transition_nums[6]


    def visualize_profile_hmm(self, output="profile_hmm"):
        """
        Assumes hmm.transitions[k] stores HMMER's seven transition values
        in order: MM, MI, MD, IM, II, DM, DD.
        Values are -ln(probability); np.inf means no transition.

        Mostly written by ChatGPT with multiple manual fixes by Grady King
        """
        g = graphviz.Digraph("profile_hmm")
        g.attr(rankdir="LR", splines="true", nodesep="0.25", ranksep="0.45")
        g.attr("edge", fontsize="8", arrowsize="0.65")
        g.attr("node", fontsize="9")

        def add_state(name, label, shape, color):
            g.node(name, label, shape=shape, style="filled",
                fillcolor=color, margin="0.06")

        def add_edge(source, target, logp):
            if np.isfinite(logp):
                p = np.exp(-logp)
                g.edge(source, target, label=f"{p:.3f}")

        # Boundary states and model states
        g.node("B", "B", shape="circle")
        g.node("E", "E", shape="circle")

        add_edge("B", "M1", 0)
        add_edge(f"M{self.length}", "E", 0)

        for k in range(1, self.length + 1):
            add_state(f"M{k}", f"M{k}", "circle", "#ff9d4d")
            add_state(f"I{k}", f"I{k}", "circle", "#ffffff")
            add_state(f"D{k}", f"D{k}", "diamond", "#ff4d4d")

            # Keep each position's three states in one vertical rank.
            with g.subgraph() as rank:
                rank.attr(rank="same")
                rank.node(f"M{k}")
                if k < self.length:
                    rank.node(f"D{k}")

        #     # Emission table for M_k. This shows the highest-probability
        #     # amino acids to keep a large graph readable; use all 20 if desired.
        #     probs = np.exp(-hmm.b[k - 1])
        #     top = np.argsort(probs)[::-1][:5]
        #     emission_text = "\\n".join(
        #         f"{hmm.possible_observations[j]} {probs[j]:.3f}" for j in top
        #     )
        #     g.node(f"emit{k}", emission_text, shape="box",
        #         fontsize="7", color="#b7d7b0")

        #     # Invisible edge encourages the emission table to sit above M_k.
        #     g.edge(f"emit{k}", f"M{k}", style="invis", weight="10")

        # # Internal transitions from model position k to k+1.
        # # HMMER's seven values describe:
        # # MM: M_k -> M_(k+1), MI: M_k -> I_k, MD: M_k -> D_(k+1)
        # # IM: I_k -> M_(k+1), II: I_k -> I_k
        # # DM: D_k -> M_(k+1), DD: D_k -> D_(k+1)
        for k in range(1, self.length):
            for i, row in enumerate(self.a[k]):
                for j, val in enumerate(row):
                    if i == self.layer_states.index('I') and (j == self.layer_states.index('I') or j == self.layer_states.index('M')):
                        add_edge(f"{self.layer_states[j]}{k}", 
                                                     f"{self.layer_states[i]}{k}", 
                                                     val)
                    else:
                        add_edge(f"{self.layer_states[j]}{k}", 
                             f"{self.layer_states[i]}{k+1}", 
                             val)
            # mm, mi, md, im, ii, dm, dd = (1,1,1,1,1,1,1)

            # add_edge(f"M{k}", f"M{k+1}", mm)
            # add_edge(f"M{k}", f"I{k}",   mi)
            # add_edge(f"M{k}", f"D{k+1}", md)
            # add_edge(f"I{k}", f"M{k+1}", im)
            # add_edge(f"I{k}", f"I{k}",   ii)
            # add_edge(f"D{k}", f"M{k+1}", dm)
            # add_edge(f"D{k}", f"D{k+1}", dd)

        return g.render(output, format="png", cleanup=True)

    def forward_algorithm(self, observations: list[any]) -> float:
        # $\alpha_t(j) = p(o_1, o_2, ..., o_t, q_t = j | \lambda)$
        # build P(O) iteratively using the forward algorithm $$O(N^2 T)$$

        # alpha is indexed as t, state, so # observations x # states
        alpha = np.zeros((len(observations), len(self.states))) # 
        # print(alpha)

        # find indices of the observations in the possible_observations table
        observation_indices = [self.possible_observations.index(o) for o in observations]
        # print(observations, observation_indices)

        # for each state, compute initial alphas for first step
        for j in range(len(self.states)):
            # get P(state | start) * P(first observation | state)
            alpha[0, j] = self.pi[j] * self.b[j, observation_indices[0]]

        # print(alpha[0, :])

        # then, for each step, add a new observation to each path

        # $$\alpha_t(j) = \sum_{i=1}^n \alpha_{t-1}(i) a_{ij} b_j(o_t)$$

        # $$\alpha_{t-1} (i)$$ is stored in alpha[t-1,i]

        # bad non-numpy method, but it works
        # TODO: modify using numpy.linalg.multi_dot
        for t in range(1, len(observations)):
            for j in range(len(self.states)):
                # print(t, j, [np.round((alpha[t-1, i], self.a_ij[j, i], self.b[j, observation_indices[t]]), 5) for i in range(len(self.states))])
                alpha[t, j] = sum([(alpha[t-1, i] * self.a_ij[j, i] * self.b[j, observation_indices[t]]) for i in range(len(self.states))])

        # print(alpha)

        # store in alpha for later use
        self.alpha = alpha

        # use np.prod and np.sum across axes
        return np.sum(alpha[-1, :])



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
