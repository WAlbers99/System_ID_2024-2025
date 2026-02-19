import numpy as np
from numpy.typing import NDArray
from scipy.linalg import null_space
import warnings

def nullspace_solver(B: NDArray, H: NDArray, Y: NDArray):
    """
    Solve constrained least squares problem using nullspace method.
    
    Solves min ||B @ c - Y||² subject to H @ c = 0 by projecting into the nullspace of H.
    
    Parameters
    ----------
    B : NDArray
        Global regression matrix of shape (N, P) where N is number of samples
        and P is number of basis functions.
    H : NDArray
        Smoothness/constraint matrix of shape (C, P) where C is number of constraints.
    Y : NDArray
        Measurement data of shape (N,) or (N, 1).
    
    Returns
    -------
    C : NDArray
        Coefficient vector satisfying constraints (shape (P,)).
    covariance : NDArray
        Covariance matrix of the estimated coefficients.
    
    Raises
    ------
    ValueError
        If the solution does not satisfy the continuity constraints H @ C = 0.
    """
    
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

def langrangian_multiplier_method(B: NDArray, H: NDArray, Y: NDArray, *, epsilon: float = 1e-6, N_iterations=20, tol=1e-5):
    """
    Solve constrained least squares problem using Lagrangian multiplier method.
    
    Iteratively solves min ||B @ c - Y||² subject to H @ c = 0 using augmented Lagrangian approach.
    
    Parameters
    ----------
    B : NDArray
        Global regression matrix of shape (N, P).
    H : NDArray
        Smoothness/constraint matrix of shape (C, P).
    Y : NDArray
        Measurement data of shape (N,) or (N, 1).
    epsilon : float, optional
        Penalty parameter controlling constraint enforcement. Smaller values enforce constraints more strictly.
        Default is 1e-6.
    N_iterations : int, optional
        Maximum number of iterations. Default is 20.
    tol : float, optional
        Convergence tolerance for iteration error. Default is 1e-5.
    
    Returns
    -------
    c : NDArray
        Coefficient vector satisfying constraints (shape (P,)).
    LHS_inv : NDArray
        Inverse of the left-hand side matrix (used as covariance estimate).
    
    Warns
    -----
    UserWarning
        If method does not converge within N_iterations.
    """
                
    #pre multiply already matrices
    multipliers = np.ones(H.shape[0])
    LHS_inv =np.linalg.inv(2 * B.T @ B + 1/epsilon * H.T @ H) #also covariance matrix 
    RHS = 2 * B.T @ B
    
    #first iteration
    c_k = LHS_inv @ (2 * B.T @ Y - H.T @ multipliers)
    
    #further iterations
    for i in range(N_iterations):
        c_k1 = LHS_inv @(RHS @ c_k )
    
        #stop when error is sufficiently small
        error = np.linalg.norm(c_k1-c_k)/np.linalg.norm(c_k)
        if error < tol:
            return c_k1, LHS_inv
        
        #update previous value
        c_k = c_k1
        
    #raise warming if solution has not converged
    
    #raise Warning(f"Langrangian multiplier method has not converged. Error is {error}")
    warnings.warn(f"Langrangian multiplier method has not converged. Error is {error}")

    
    return c_k1, LHS_inv
    
def make_KKT_matrices(B: NDArray, H: NDArray):
    """
    Construct the KKT (Karush-Kuhn-Tucker) system matrix for constrained least squares.
    ----------
    B : NDArray
        Global regression matrix of shape (N, P) where N is number of samples
        and P is number of basis functions.
    H : NDArray
        Smoothness/constraint matrix of shape (C, P) where C is number of constraints.
    
    Returns
    -------
    M : NDArray
        The augmented KKT matrix of shape (P + C, P + C):
            M = [[B^T @ B, H^T],
                 [  H,      0  ]]
        This matrix is used to solve the system [M] * [c; λ] = [B^T @ Y; 0],
        where c are coefficients and λ are Lagrange multipliers.
    """
         
    zero_block = np.zeros((H.shape[0], H.shape[0]))
    # Stack the blocks to form M
    top = np.hstack((B.T @ B, H.T))
    bottom = np.hstack((H, zero_block))
    M = np.vstack((top, bottom))
    return M

def pseudo_inverse_KKT(B: NDArray, H: NDArray, Y: NDArray):
    """
    Solve constrained least squares problem using pseudo-inverse of KKT matrix.
    
    Constructs and inverts the KKT system matrix to solve:
    min ||B @ c - Y||² subject to H @ c = 0.
    
    Parameters
    ----------
    B : NDArray
        Global regression matrix of shape (N, P).
    H : NDArray
        Smoothness/constraint matrix of shape (C, P).
    Y : NDArray
        Measurement data of shape (N,) or (N, 1).
    
    Returns
    -------
    coefficients : NDArray
        Coefficient vector satisfying constraints (shape (P,)).
    covariance : NDArray
        Upper-left (P, P) block of the KKT matrix inverse, representing
        the covariance of the estimated coefficients.
    """
    M = make_KKT_matrices(B,H)
    B_y = B.T @ Y
    pinv = np.linalg.pinv(M)
    N_coefficients = len(B_y)
    covariance = pinv[:N_coefficients,:N_coefficients]
    coefficients = covariance @ B_y
    return coefficients , covariance
    