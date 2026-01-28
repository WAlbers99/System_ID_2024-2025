import numpy as np
from typing import Tuple

def rmse(x:np.ndarray,y:np.ndarray):
        assert x.shape == y.shape
        return np.sqrt(np.mean( (x-y)* (x-y)))

def relative_rmse(x:np.ndarray, y:np.ndarray):
     assert x.shape == y.shape
     return np.sqrt(np.mean( ((x- y)/ y)**2 ))


def evaluate_residual_error(estimation:np.array, true:np.array) -> Tuple[float,float,float]:
        eval_rmse = rmse(estimation,true)
        eval_relative_rmse = relative_rmse(estimation,true)
        training_rmse_percentage = 100 * eval_relative_rmse
        return eval_rmse, training_rmse_percentage, np.mean(true)
