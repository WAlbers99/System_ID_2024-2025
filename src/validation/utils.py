import numpy as np
from numpy.typing import NDArray
from typing import Tuple

def rmse(x: NDArray, y: NDArray) -> float:
    """Calculate the Root Mean Square Error (RMSE) between two arrays.
    
    Args:
        x: First array of values.
        y: Second array of values.
    
    Returns:
        float: The RMSE between x and y.
    
    Raises:
        AssertionError: If x and y have different shapes.
    """
    assert x.shape == y.shape
    return np.sqrt(np.mean((x - y) * (x - y)))

def relative_rmse(x: NDArray, y: NDArray) -> float:
    """Calculate the relative Root Mean Square Error between two arrays.
    
    Args:
        x: First array of values.
        y: Second array of values (used as reference for normalization).
    
    Returns:
        float: The relative RMSE between x and y.
    
    Raises:
        AssertionError: If x and y have different shapes.
    """
    assert x.shape == y.shape
    return np.sqrt(np.mean(((x - y) / y) ** 2))


def evaluate_residual_error(estimation: NDArray, true: NDArray) -> Tuple[float, float, float]:
    """Evaluate residual error metrics between estimated and true values.
    
    Args:
        estimation: Array of estimated values.
        true: Array of true values.
    
    Returns:
        Tuple[float, float, float]: A tuple containing:
            - eval_rmse: Absolute RMSE value.
            - eval_relative_rmse: Relative RMSE.
            - np.mean(residual): Mean residual
    """
    eval_rmse = rmse(estimation, true)
    eval_relative_rmse = relative_rmse(estimation, true)
    return eval_rmse, eval_relative_rmse, np.mean(estimation - true)
