import numpy as np
from numpy.typing import NDArray
from scipy.linalg import null_space
import warnings

def nullspace_solver(B: NDArray, H:NDArray, Y:NDArray):
    
    Gamma = null_space(H) #expensive computation
    B_free = B @ Gamma
    C_free = np.linalg.solve(B_free.T @ B_free, B_free.T @ Y)
    C = Gamma @ C_free
    
    not_continous = (np.abs(H @ C) < 1e-6).all()
    if not not_continous:
        raise ValueError(f"Solution is not contious: -> ")
    
    # LSE problem in free space. However we projected these coefficient
    # Based on stochastics y = Ax -> cov(y) = A cov(x) A^T
    covariance = Gamma @ np.linalg.inv(B_free.T @ B_free) @ Gamma.T
    return C, covariance

def langrangian_multiplier_method(B:NDArray,H:NDArray,Y:NDArray,*, epsilon:float = 1e-8,N_iterations = 5):
                
        #pre multiply already matrices
        multipliers = np.ones(H.shape[0])
        LHS_inv =2 * B.T @ B + 1/epsilon * H.T @ H #also covariance matrix 
        RHS = 2 * B.T @ B
        
        #first iteration
        c_k = np.linalg.solve(LHS_inv, 2 * B.T @ Y - H.T @ multipliers)
        
        #further iterations
        for i in range(N_iterations):
            c_k1 = np.linalg.solve(LHS_inv,RHS @ c_k )
        
            #stop when error is sufficiently small
            error = np.linalg.norm(c_k1-c_k)/np.linalg.norm(c_k)
            if error < 1e-5:
                return c_k1, LHS_inv
            
            #update previous value
            c_k = c_k1
            
        #raise warming if solution has not converged
        
        #raise Warning(f"Langrangian multiplier method has not converged. Error is {error}")
        warnings.warn(f"Langrangian multiplier method has not converged. Error is {error}")

        
        return c_k1, LHS_inv
    
def make_KKT_matrices(B: NDArray,H: NDArray):
    """
    Construct the KKT (Karush-Kuhn-Tucker) system matrix for constrained least squares.
    This function forms the augmented system matrix M that enforces equality constraints
    of the form H @ c = 0 while minimizing the squared error ||B @ c - y||².
    Parameters
    ----------
    B : NDArray
        The design matrix (N x P), where each row contains basis function evaluations at a data point.
    H : NDArray
        The constraint matrix (C x P), enforcing continuity or other linear constraints on coefficients.
    Returns
    -------
    M : NDArray
        The augmented KKT matrix of shape (P + C) x (P + C), used in constrained optimization:
            M = [[BᵀB, Hᵀ],
                 [ H ,  0 ]]
    """
    BTB = B.T @ B       
    HT = H.T          
    zero_block = np.zeros((H.shape[0], H.shape[0]))
    # Stack the blocks to form M
    top = np.hstack((BTB, HT))
    bottom = np.hstack((H, zero_block))
    M = np.vstack((top, bottom))
    return M

def pseudo_inverse_KKT(B:NDArray,H:NDArray,Y:NDArray):
    M = make_KKT_matrices(B,H)
    B_y = B.T @ Y
    pinv = np.linalg.pinv(M)
    N_coefficients = len(B_y)
    covariance = pinv[:N_coefficients,:N_coefficients]
    coefficients = covariance @ B_y
    return coefficients , covariance
    