import numpy as np

class LSE:
    
    def __init__(self,state_data:np.ndarray, measurement_data: np.ndarray,model_order, A_matrix = None):
        """ Initialize LSE 
        
        N is the number of datapoint
        p is number of states on which the LSE depends
        q is the number of measurement states
        
        Args:
            measurement (np.ndarray): The measurement data (y), must be of  (N x q)
            datapoints (np.ndarray): Input data points (x), must be of form (N x p)
            A_matrix (_type_, optional): Regression matrix. Defaults to None.
        """

        #initialize datapoints 
        self.X = state_data
        self.Y = measurement_data
        self.A = A_matrix
        self.N = np.shape(self.X)[0]
        self.order = model_order
           
        #Check data matrices are in compatible format
        assert(np.shape(self.X)[0] == np.shape(self.Y)[0])
               
        #results section
        self.finished = False
        self.P = None #parameter covariance matrix
        self.k = None #number of regressor terms
        self.theta = None #parameter coefficient
        self.parameter_names = None 
        self.predict_func = None #make function that predicts cm based on data

    def train(self, P: callable):
        """ Train an Ordinary Least square estimator

        Args:
            P (callable): Function with input x which returns the basis functions in a tuple
            i.e 1,x1,x2, x1^2 

        Returns:
            self.theta: the parameters of the Least square estimator
            self.P: Parameter Covariance matrix
        """
        self.predict_func = P
        self.generate_regression_matrix(X = self.X,f = P)
        self.estimate_parameters()
        self.calculate_parameter_covariance_matrix()
        
        return self.theta , self.P
        
    def estimate_parameters(self):
       #Confirm everyting is implemeted before estimating parametes
       if self.A is None: 
           raise NotImplementedError(f"Regression matrix is not implemeted, Initialize it or use the generate_regression_matrix method")
       assert(np.shape(self.A)[0] == np.shape(self.Y)[0]) 
       
       
       self.theta = np.linalg.inv(self.A.T @ self.A) @ self.A.T @ self.Y
       self.finished = True 
       
         
    def get_parameter_covariance_matrix(self):
        assert(self.finished == True) #Parameters are not yet estimated
        assert(self.P is not None) #covariance matrix not yet estimated

        return self.P
    
    def get_parameters(self):
        assert(self.finished == True) #Parameters are not yet estimated
        return self.theta
            
    def generate_regression_matrix(self,X:np.ndarray, f:callable, parameter_names: list[str] = None):
        """_summary_

        Args:
            X (np.ndarray): State data matrix
            f (callable): Function that generates basisfunction for regression
            parameter_names (list[str], optional): _description_. Defaults to None.
        """
        
        #Set names for parameters for easier debugging 
        self.parameter_names = parameter_names
        
        #Initialize regression matrix
        dim_M_regression = len(f(X[0,:], self.order))
        self.A = np.zeros((self.N, dim_M_regression))
        self.k = dim_M_regression
        
    
        #fill regression matrix
        for i in range(self.N):
            self.A[i,:] = f(X[i,:], self.order) 
        
    
    def calculate_training_error(self):
        assert(self.finished == True) #Parameters are not yet estimated
        return self.Y - self.A @ self.theta
            
    def calculate_parameter_covariance_matrix(self):
        assert(self.finished == True) #Parameters are not yet estimated
        error = self.calculate_training_error()
        
        residual_variance = (error.T @ error )/ (self.N - self.k)
        
        self.P = np.linalg.inv(self.A.T @ self.A) * residual_variance
        
        # the diagonal terms must be positive 
        assert(np.all(np.diag(self.P) > 0))
    
    def predict(self,x: np.ndarray) -> np.ndarray:
        """Predict 

        Args:
            x (np.ndarray): Array with input of the model. 
                Dimension are (N_predict, p) where p is the number of states for LSE

        Returns:
            y_predict (np.ndarray): returns predicted value based on input _
        """
        assert(self.finished == True) #Parameters are not yet estimated
        self.N = np.shape(x)[0]
        self.generate_regression_matrix(X= x, f = self.predict_func)
        return self.A @ self.theta
    
    
        
        
if __name__ == "__main__":
    
    def f(x):
        x1, x2 = x[0],  x[1]
    
        return 1,x1,x2#, x1*x2
    
    
    dN = 5
    
    x = np.zeros((25,2))
    y = np.zeros((25,1))
    for i in range(25):
        x1 = i % dN 
        x2 = np.floor(i *5 /25 )
        x[i,:] = [x1,x2]
        y[i] = 4+3.2*x1   - 1.1 * x2 + 0.1*np.random.randn()
        
    #x = np.array([[2,1,2,3,4,5,6,4],
    #              [2,3,4,5,6,7,8,9]]).T
    #y = np.array( [5,5,4,6,7,8,9,1]).T
    
    estimator = LSE(x,y)
    print(estimator.train(f))
    #estimator.generate_regression_matrix(f)
    #estimator.estimate_parameters()
    #estimator.calculate_parameter_covariance_matrix()
    #print(estimator.get_parameters())
    #print(estimator.get_parameter_covariance_matrix())
    