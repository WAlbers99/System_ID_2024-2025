import numpy as np

class NL_kalman_filter():
    
    def __init__(self, dt):
        self.dt = dt
        
        self.phi = np.diag(1, 1 , 1, 1)
        self.psi = np.array([1,1,1,0])* self.dt    
    
    def one_step_prediction(self,xk,uk):
        
        return self.phi @ xk + self.psi @ uk
    
    def calc_jacobian(xk):
        
        (u,v,w,ca_up) = xk
        
        V_inverse = 1/ (u**2 + v**2 +w**2)
        
        alpha = [-w/(u*u + w*w) * (1+ca_up), 0, u /(u*u + w*w)* (1+ca_up), np.arctan2(w,u)]
        beta = V_inverse* V_inverse * [2*u*v/ np.sqrt(v*v+w*w) , np.sqrt(v*v+w*w) , 2*u*w/ np.sqrt(v*v+w*w) ,0]
        velocity = 2* np.sqrt(V_inverse) * [u,v,w,0] 
        
        
        return np.vstack(alpha,beta,velocity)
    
    