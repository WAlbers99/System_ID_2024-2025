import numpy as np
from numpy.typing import NDArray
class LSE:
    
    def __init__(self,state_data:NDArray, measurement_data: NDArray,model_order: int, A_matrix = None):
        """
        Initialize the Least Squares Estimator.
        
        Parameters
        ----------
        state_data : np.ndarray
            Input state data matrix of shape (N, p) where N is the number of datapoints
            and p is the number of input states.
        measurement_data : np.ndarray
            Measurement output data of shape (N, q) where N is the number of datapoints
            and q is the number of measurement outputs.
        model_order : int
            Order of the model for basis function generation.
        A_matrix : np.ndarray, optional
            Pre-computed regression matrix. If None, it must be generated using
            generate_regression_matrix(). Defaults to None.
        
        Raises
        ------
        AssertionError
            If state_data and measurement_data have different numbers of datapoints.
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
        self.generate_basis_func = None # function that generates the basis functions for the LSE

    def train(self, P: callable):
        """
        Train the Ordinary Least Squares estimator.
        
        Parameters
        ----------
        P : callable
            Basis function generator that takes (state_vector, model_order) and returns
            a tuple of basis functions (e.g., 1, x1, x2, x1^2).
        
        Returns
        -------
        tuple
            (self.theta, self.P) - coefficients and parameter covariance matrix.
        """
        self.generate_basis_func = P
        self.generate_regression_matrix(X = self.X,f = P)
        self.estimate_parameters()
        self.calculate_parameter_covariance_matrix()
        
        return self.theta , self.P
        
    def estimate_parameters(self):
        """
        Estimate the parameters using the least squares method.
        
        Calculates theta = (A^T A)^-1 A^T y where A is the regression matrix
        and y is the measurement data.
        
        Raises
        ------
        NotImplementedError
            If the regression matrix has not been initialized.
        AssertionError
            If the regression matrix dimensions do not match the measurement data.
        """
        #Confirm everyting is implemeted before estimating parametes
        if self.A is None: 
            raise NotImplementedError(f"Regression matrix is not implemeted, Initialize it or use the generate_regression_matrix method")
        assert(np.shape(self.A)[0] == np.shape(self.Y)[0]) 


        self.theta = np.linalg.inv(self.A.T @ self.A) @ self.A.T @ self.Y
        self.finished = True 
       
         
    def get_parameter_covariance_matrix(self):
        """
        Retrieve the parameter covariance matrix.
        
        Returns
        -------
        np.ndarray
            Covariance matrix of the estimated parameters.
        
        Raises
        ------
        AssertionError
            If parameters have not been estimated or covariance matrix not computed.
        """
        assert(self.finished == True) #Parameters are not yet estimated
        assert(self.P is not None) #covariance matrix not yet estimated

        return self.P
    
    def get_parameters(self):
        """
        Retrieve the estimated parameters.
        
        Returns
        -------
        np.ndarray
            Parameter coefficient vector theta.
        
        Raises
        ------
        AssertionError
            If parameters have not been estimated yet.
        """
        assert(self.finished == True) #Parameters are not yet estimated
        return self.theta
            
    def generate_regression_matrix(self,X:NDArray, f:callable, parameter_names: list[str] = None):
        """
        Generate the regression matrix from state data and basis functions.
        
        Parameters
        ----------
        X : np.ndarray
            State data matrix of shape (N, p).
        f : callable
            Basis function that takes (state_vector, model_order) and returns basis functions.
        parameter_names : list[str], optional
            Names of the parameters for debugging purposes. Defaults to None.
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
        """
        Calculate the training error residuals.
        
        Returns
        -------
        np.ndarray
            Residual errors (y - y_predicted).
        
        Raises
        ------
        AssertionError
            If parameters have not been estimated yet.
        """
        assert(self.finished == True) #Parameters are not yet estimated
        return self.Y - self.A @ self.theta
            
    def calculate_parameter_covariance_matrix(self):
        """
        Calculate the covariance matrix of the parameter estimates.
        
        Uses the residual variance and the regression matrix to compute
        P = (A^T A)^-1 * residual_variance.
        
        Raises
        ------
        AssertionError
            If parameters have not been estimated or if diagonal terms are not positive.
        """
        assert(self.finished == True) #Parameters are not yet estimated
        error = self.calculate_training_error()
        
        residual_variance = (error.T @ error )/ (self.N - self.k)
        
        self.P = np.linalg.inv(self.A.T @ self.A) * residual_variance
        
        # the diagonal terms must be positive 
        assert(np.all(np.diag(self.P) > 0))
    
    def predict(self,x: NDArray) -> NDArray:
        """
        Predict output values for new input data.
        
        Parameters
        ----------
        x : np.ndarray
            Input state data of shape (N_predict, p) where p is the number of input states.
        
        Returns
        -------
        np.ndarray
            Predicted output values of shape (N_predict, q).
        
        Raises
        ------
        AssertionError
            If parameters have not been estimated yet.
        """
        assert(self.finished == True) #Parameters are not yet estimated
        self.N = np.shape(x)[0]
        self.generate_regression_matrix(X= x, f = self.generate_basis_func)
        return self.A @ self.theta
    
    
        