import numpy as np

class Estimator:
    
    def __init__(self, A):
        self.A = A
    
    
    def __call__(self, x):
        
        return self.A @ x


estimator = Estimator(np.array([[1,1],[0,1]]))

print(estimator(np.array([2,2])))