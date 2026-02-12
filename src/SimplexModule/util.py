import numpy as np
from itertools import product
from scipy.special import factorial

def generate_multi_indices(n_vertices_simplex: int, polynomial_degree:int):

    # get all valid multi indices
    multi_indices = [p for p in product(range(polynomial_degree + 1), repeat=n_vertices_simplex) if sum(p) == polynomial_degree]
    
    # Sort them in lexicographic order (reversed order)
    sorted_tuples = sorted(multi_indices, reverse=True)
    return np.array(sorted_tuples)
    
def multinomial_coefficients(multi_indices:np.ndarray, polynomial_degree = None):
    if polynomial_degree:
        d = polynomial_degree
    else:
        d = np.sum(multi_indices,1)[0]
    return factorial(d) /np.prod(factorial(multi_indices),axis = 1)