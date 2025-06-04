import numpy as np
import sympy as sp
import math
import control.matlab
from ..NLSystem import NLSystem



class IEKF:
    
    def __init__(self, x0: np.ndarray,  dt: float , system: NLSystem, cov_estimation_error: np.ndarray, max_iter:int = 200, epsilon: float = 1e-3):

        #initial parameters
        self.dt = dt
        self.x= x0
        self.k = 0
        self.epsilon = epsilon
        self.max_iter = max_iter #max iterations
        
        #get dynamic functions
        # x_dot = f(t,x,u) + G(t,x) * w(t)
        # y = h(x)
        self.system = system
        
        #constant state prediction matrices
        #x_k+1 = phi @ x_k + psi @ u_k
        self.Fx = np.zeros((4,4))
        self.Fu = np.array([  [1,0,0],
                              [0,1,0],
                              [0,0,1],
                              [0,0,0]])  #slide 109
       
        #Covariance matrices 
        self.P_estimation = cov_estimation_error #P_k_k / P_k+1_k+1
        
    def step_IEKF(self,z, uk):
        
        #step 1 prediction
        x_k1_k = self.one_step_prediction(uk)

        #step 2 calculation jacobians
        # Fx and Fu are trivial so don't need recalculation
        Hx = self.calculate_Hx(x_k1_k)
        
        #step 3: Done out of loop cuz constant
        #self.discretize_system() 
        #step 4: 
        P_k1_k = self.calculate_prediction_error_covariance()
        
        #iterative part
        
        for iterations in range(self.max_iter):
            
            if iterations == 0: eta = x_k1_k
            
            #step 5     
            Hx = self.calculate_Hx(eta)
            
            #step 6
            K_k1 = self.calculate_kalman_gain(P_k1_k,Hx)

            #step 7
            eta2 = self.measurement_update(K_k1,z,eta)
            #error = np.linalg.norm(eta-eta2, ord = np.inf) / np.linalg.norm(eta,ord = np.inf) #TODO: Add the infinity norm 
            error = np.linalg.norm(eta2-eta)/np.linalg.norm(eta)  #np.linalg.norm((eta -eta2) / eta, ord = np.inf)
            
            #finished
            if error <= self.epsilon:
                
                #Update starting state and covariance matrix
                self.x = eta2
                self.P_estimation = self.calculate_estimation_error_covariance(eta2, Hx, P_k1_k, K_k1)
                return eta2 , self.calculate_h(eta2)
            
            eta = eta2
            
            if iterations == self.max_iter -1 : 
                raise ValueError(f'Iterative Extended Kalman filter not converged within {self.max_iter} steps')
          
    def one_step_prediction(self,uk):
        
        #return self.x + self.system.f(self.k*self.dt , self.x,uk)
        _ , y = self.rk4(fn=self.system.f, 
                        xin=self.x, 
                        uin=uk, 
                        t=np.array([self.k , self.k+1]) * self.dt)
        return y

    def rk4(self,fn, xin, uin, t):
    
        a   = t[0]
        b   = t[1]
        w   = xin
        N   = 2
        h   = (b - a)/N
        t   = a

        for j in range(1, N+1):
            K1  = h*fn(t, w, uin)
            K2  = h*fn(t+h/2, w+K1/2, uin)
            K3  = h*fn(t+h/2, w+K2/2, uin)
            K4  = h*fn(t+h, w+K3, uin)

            w   = w + (K1 + 2*K2 + 2*K3 +K4)/6
            t   = a+j*h

        return t, w
    
    def calculate_h(self, x: np.ndarray):
        return self.system.h(x)
    
    def get_algebraic_Hx(self):
        """Generate the jacobian matrix of Hx
        
        - Custom function for each function h(t,x,u)
        """
        # Define symbols
        u, v, w, c_a_up = sp.symbols('u v w c_a_up')
        x = sp.Matrix([u, v, w, c_a_up])

        # Define expressions
        alpha = sp.atan2(w, u) * (1 + c_a_up)
        beta = sp.atan2(v, sp.sqrt(u**2 + w**2))
        velocity = sp.sqrt(u**2 + v**2 + w**2)

        # Combine into a symbolic output vector
        h = sp.Matrix([alpha, beta, velocity])
        
        #make callable function and store that
        self.Hx = sp.lambdify(x,h.jacobian(x), modules = "numpy")
        
        assert(np.shape(self.Hx(1,1,1,1)) == (3,4))
    
    def discretize_system(self):
        ss_B = control.matlab.ss(self.Fx, self.Fu, np.zeros((1, self.Fx.shape[0])), np.zeros((1, self.Fu.shape[1])))
        ss_G = control.matlab.ss(self.Fx, self.system.G, np.zeros((1, self.Fx.shape[0])), np.zeros((1, self.system.G.shape[1])))

        
        self.Psi         = np.asarray(control.matlab.c2d(ss_B, self.dt).B)
        self.Phi         = np.asarray(control.matlab.c2d(ss_G, self.dt).A)
        self.Gamma       = np.asarray(control.matlab.c2d(ss_G, self.dt).B)
        
    def calculate_Hx(self, x:np.ndarray):
        
        return self.Hx(*x)
    
    def calculate_prediction_error_covariance(self):
        #step 4
        temp1 = self.Phi @ self.P_estimation @ self.Phi.T 
        temp2 = self.Gamma @ self.system.Q @ self.Gamma.T
        
        
        return temp1 + temp2
    
    def calculate_estimation_error_covariance(self, eta, Hx, P_k1_k, K_k1):
        #step 8 in the IEKF 
        LeftMultipy = np.eye(len(self.x)) - K_k1 @ Hx
        addition = K_k1 @ self.system.R @ K_k1.T
        return LeftMultipy @ P_k1_k @ LeftMultipy.T + addition
    
    def calculate_kalman_gain(self,Pk_one, Hx):
        inverse = Hx @ Pk_one @ Hx.T + self.system.R
        temp1 = Pk_one @ Hx.T 
        
        return temp1 @ np.linalg.inv(inverse)
        
    def measurement_update(self,K,z,x_estimated):
        estimated_measurement = self.calculate_h(x_estimated)
        kalman_term = z - estimated_measurement
        
        x_update = x_estimated + K @ kalman_term
        
        return x_update.flatten() 
    
    def get_estimated_variances(self):
        return np.diag(self.P_estimation)    

    def get_cov_alpha_c_alpha(self):
        return self.P_estimation[0,3]

if __name__ == "__main__":

    from ..NLSystem import NLSystem

    def f_NL_func(t,x,u_dot:np.ndarray):
        return np.array([[1,0,0],[0,1,0],[0,0,1],[0,0,0]]) @ u_dot
    
    def output_equation(x):
        u,v,w,c_a_up = x
        
        alpha = math.atan2(w,u) * (1 + c_a_up)
        beta = math.atan2(v, math.sqrt(u*u + w* w))
        velocity = math.sqrt(u*u + v*v + w*w)
        
        return np.array([alpha, beta, velocity])
    
    #Simulation parameters
    Nx = 4
    
    
    #Noise matrices
    Q  = np.diag([1e-3, 1e-3, 1e-3, 0])
    R = np.diag([1.5e-3, 1.5e-3, 1])
    
    
    
    system = NLSystem(f = f_NL_func, 
                      h = output_equation, 
                      G =np.eye(4),
                      Q = Q,
                      R = R)
        
    Kfilter = IEKF(x0 = np.zeros(Nx),
                   dt = 0.01,
                   system=system,
                   cov_estimation_error=  np.diag([20,20,20,1]))
    
    Kfilter.discretize_system()
   
   
   #generate test case
   
    


        
        
          