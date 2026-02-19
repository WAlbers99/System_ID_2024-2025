import numpy as np
from numpy.typing import NDArray
from itertools import product
from scipy.special import factorial

def generate_multi_indices(n_vertices_simplex: int, polynomial_degree: int):
    """
    Generates the set of multi-indices kappa used to define the spatial 
    distribution of B-coefficients within a simplex.

    Args:
        n_vertices_simplex (int): Number of vertices defining the simplex 
            (equal to spatial dimension n + 1).
        polynomial_degree (int): The total degree 'd' of the polynomial.

    Returns:
        NDArray: A 2D array of valid multi-indices sorted in **reverse 
            lexicographic order** to ensure a consistent mapping to the 
            global B-coefficient vector .
    """
    # get all valid multi indices
    multi_indices = [p for p in product(range(polynomial_degree + 1), repeat=n_vertices_simplex) if sum(p) == polynomial_degree]
    
    # Sort them in lexicographic order (reversed order)
    sorted_tuples = sorted(multi_indices, reverse=True)
    return np.array(sorted_tuples)
    
def multinomial_coefficients(multi_indices: NDArray, polynomial_degree=None):
    """
    Calculates the multinomial coefficients 

    Args:
        multi_indices (NDArray): An array of multi-indices where each row 
            is a vector kappa.
        polynomial_degree (int, optional): The total degree 'd'. If not 
            provided, it is inferred as the sum of the components of the 
            first multi-index.

    Returns:
        NDArray: A 1D array of multinomial coefficients corresponding to 
            each multi-index in the input array.
    """
    if polynomial_degree:
        d = polynomial_degree
    else:
        d = np.sum(multi_indices, 1)
    return factorial(d) / np.prod(factorial(multi_indices), axis=1)