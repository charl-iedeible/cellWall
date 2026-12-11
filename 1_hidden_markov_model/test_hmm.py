"""
This is testing code for the HMM class, mostly testing that both versions of the forward algorithm work

Almost entirely written by Grady King with help in get_test_cases and the parametrizing from ChatGPT
"""

import pytest
from pathlib import Path
import math
import numpy as np

from HMM import HMM

TESTS_BASE_PATH = Path("1_hidden_markov_model/tests")

def read_file(file_path:Path) -> list:
    """
    Written by Grady King

    Read in a file, where each line is a space seperated list of floating point numbers

    All lines are combined together into one list
    """
    l = list()
    with open(file_path, 'r') as file:
        for line in file:
            if line.startswith("#"):
                continue
            l.extend(line.rstrip("\n").split(" "))
    return [float(x) for x in l if x != ''] # convert everything to a float

def read_file_separated(file_path:Path) -> list[list[float]]:
    """
    Written by Grady King

    Read in a file, where each line is read in as space-separated floating point numbers

    Lines are in their own list, and a list of these lists are returned

    Empty lines are not added to the list of lists
    """
    l = list()
    with open(file_path, 'r') as file:
        for line in file:
            if line.startswith("#") or line == '':
                continue
            listified = [float(x) for x in line.rstrip("\n").split(" ") if x != '']
            if len(listified) > 0:
                l.append(listified) 
    return l # list of lists where each list is a line in the output file

def read_hmm_test(file_path:Path) -> tuple[HMM, list[list]]:
    """
    Reads in an HMM test

    Returns:
    - HMM object to perform a test on 
    - list of lists of parameters to input into a function
    """
    l: list[list] = []
    with open(file_path, 'r') as file:
        for line in file:
            if line.startswith("#") or line == '':
                continue
            listified = [str(x) for x in line.rstrip("\n").split(" ") if x != '']
            if len(listified) > 0:
                l.append(listified) 
    # first after comments are states, then possible_observations, 
    # then a_ij (whose size depends on the length of states),
    # then b (whose size depends on lenght of states AND possible_observations)
    # then pi
    states = l[0]
    possible_observations = l[1]

    # a are all lists from 2 to 2 + the number of states + 1
    a_ij = np.array(l[2:2+len(states)], dtype=np.float32)

    # b are all lists starting from th end of a + the number of states + 1
    b = np.array(l[2+len(states): 2+len(states) + len(states)], dtype=np.float32)

    # pi is the next list
    pi = [float(x) for x in l[2+len(states) + len(states)]]

    hmm = HMM(pi, a_ij, b, states, possible_observations)

    # the test parameters are all the lists after that
    test_parameters = l[2+len(states) + len(states) + 1:]

    return (hmm, test_parameters)

def get_test_cases(test_name):
    '''
    function written by ChatGPT

    Takes in a test name (a function to be tested) and 
    finds all of the files in the input folder
    '''
    input_path = TESTS_BASE_PATH / test_name / "input"
    return range(len(list(input_path.glob("input_*.txt"))))

# parametrization written by ChatGPT (nothing else though)
@pytest.mark.parametrize("i", get_test_cases("compute_likelihood_given_state_sequence"))
def test_compute_likelihood_given_state_sequence(i):
    # written by Grady King (apart from parametrize)

    # read in the inputs and the truth value
    test_path = TESTS_BASE_PATH / "compute_likelihood_given_state_sequence"
    hmm, params = read_hmm_test(test_path / "input" / f"input_{i}.txt")
    truth = read_file(test_path / "output" / f"output_{i}.txt")

    # compute our output
    observations, state_sequences = params
    output = [hmm.compute_likelihood_given_state_sequence(observations, state_sequences)]

    # check the computed values and actual values are close to equal
    assert output == pytest.approx(truth, rel=1e-6)

@pytest.mark.parametrize("i", get_test_cases("likelihood"))
def test_likelihood(i):
    # written by Grady King (apart from parametrize)
    
    # read in the inputs and the truth value
    test_path = TESTS_BASE_PATH / "likelihood"
    hmm, params = read_hmm_test(test_path / "input" / f"input_{i}.txt")
    truth = read_file(test_path / "output" / f"output_{i}.txt")

    # we are checking both the naive and the forward method, should both give the same answer
    # make 2x1 array with the same truth to compare to later
    truth = np.full(2, truth)

    # compute our output
    observations = params[0]
    output = [hmm.likelihood(observations), hmm.naive_likelihood(observations)]

    # check the computed values and actual values are close to equal
    assert output == pytest.approx(truth, rel=1e-6)