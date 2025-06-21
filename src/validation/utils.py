import numpy as np
from typing import Tuple

def rmse(x:np.ndarray,y:np.ndarray):
        return np.sqrt(np.mean( (x-y)* (x-y)))

def evaluate_residual_error(estimation:np.array, true:np.array) -> Tuple[float,float,float]:
        eval_rmse = rmse(estimation,true)
        training_rmse_percentage = eval_rmse / np.abs(np.mean(true))*100
        return eval_rmse, training_rmse_percentage, np.mean(true)
