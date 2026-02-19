import numpy as np
class NLSystem:
    
    def __init__(self, f: callable,
                 h: callable, 
                 G: callable = np.zeros(3), 
                 Q: np.ndarray = None, 
                 R: np.ndarray = None):
        
        #system dynamics
        self.f = f 
        self.h = h 
        self.G = G 
        
        #noise statistics
        self.Q = Q
        self.R = R        
        