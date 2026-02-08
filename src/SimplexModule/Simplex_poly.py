import numpy as np
from scipy.spatial import tsearch, Delaunay
from scipy.special import factorial, comb
from itertools import product
from typing import Tuple

class SimplexPolyEstimator:
    """This is a fancy way of making a function in python
        The init makes sure that all the meta data is stored correctly
        __call__ makes it behave like a function
    """
    def __init__(self, x:np.ndarray,y: np.ndarray,vertices: np.ndarray,
                      polynomial_degree:int):
        """Make an estimator function for an simplex polynomial

        Args:
            x (np.ndarray): Input data of dim: (N_datapoints,N_variable)
            y (np.ndarray): Test data matched with input data of dim: (N_datapoints,1)
            vertices (np.ndarray): lists of cartesian coordinates of the vertices. Dim ()
            polynomial_degree (int): 
        """
        
        _, n_dim_simplex = vertices.shape
        
        # Perform OLS estimation and store the parameters  
        self.B_coefficients: np.ndarray= SimplexPoly.OLS_estimation(cartesian_input = x,
                                                             y = y,
                                                             vertices = vertices,
                                                             degree = polynomial_degree)
        
        # already store the multi_indices and multi_nomial_coefficients since they remain constant for all datapoints evaluation
        self.multi_indices: np.ndarray = SimplexPoly.generate_multi_indices(n_dim_simplex+1, polynomial_degree)
        self.multinomial_coefficients: np.ndarray  = SimplexPoly.multinomial_coefficients( self.multi_indices)
        
        # Store transformation matrix
        self.At: np.ndarray = SimplexPoly.make_transformation_matrix(vertices)
        self.vertices: np.ndarray = vertices
        
        # estimator B_coefficiednts covariance. Must be done after setting the multi index and multinomial coefficients as it uses __call__ through the estimator argument. 
        self.B_coefficients_cov: np.ndarray = SimplexPoly.calculate_covariance(estimator= self, x = x, y = y,vertices =  vertices, degree=  polynomial_degree)
        
    def __call__(self,datapoint: np.ndarray)-> np.ndarray:
        """Function that returns the prediction based on the "trained simplex model" 
        Args:
            datapoint (np.ndarray): Shape N_points, n_dim_data
        Returns:
            result: (np.ndarray) results in array of length N_points
        """
        
        # seperate function for the case that only one datatpoint is passed or that
        if len(datapoint.shape) == 1:
            return self._single_point_estimator(datapoint)
        
        return self._multiple_datapoint_estimator(datapoints= datapoint)
            

    def _single_point_estimator(self,datapoint) -> np.ndarray:
        augmented_points = np.ones(len(datapoint) + 1)
        augmented_points[1:] = datapoint
        B_m = self.At @ augmented_points
        
        if np.any(B_m < -1e-12): return np.NaN
        return self.B_coefficients @ (self.multinomial_coefficients * SimplexPoly.get_basis_function(B_m,self.multi_indices) )
    
    def _multiple_datapoint_estimator(self,datapoints)-> np.ndarray:
        #get indixes with simplex and run over each one
        N_points, _ =datapoints.shape 
        result = np.full(N_points, np.nan)
        
        # Get the datapoints that are in the simplex and the barycentric coordinates
        good_indices_lists = SimplexPoly.get_datapoints_index_in_simplex(datapoints,self.vertices)
        B_m = SimplexPoly.barycentric_coordinates(datapoints,self.vertices)
    
        # Loop over all datapoints within simplex
        for idx in good_indices_lists:
            result[idx] = self.B_coefficients @ (self.multinomial_coefficients * SimplexPoly.get_basis_function(B_m[:,idx],self.multi_indices))
            
        return result
        

class SimplexPoly:
    """This class is wrapper class with utility function for the simplex polynomial"""
    def bary_to_cartesian(bary_data:np.ndarray,vertices:np.ndarray):
        """
        get cartesian coordinates wrt to the simplex specified by vertices for the data

        Args:
            data (np.ndarray): data in cartesian coordinates
            vertices (np.ndarray): vertices in cartestian coordinates
        
        Returns:
            np.ndarray: _description_
        """
        #checking that dimensions are correct 
        
        if len(bary_data.shape) == 1:
            n_dim = len(bary_data)
            n_datapoints = 1
        else:
            n_datapoints , n_dim_bary = np.shape(bary_data)
            
        n_vertices, ndim = np.shape(vertices)
        
        #if n_dim !=ndim: raise ValueError(f"dimensions of data and the vertices are not compatible {n_dim, ndim}")
        if n_vertices != n_dim_bary : raise ValueError(f'number of vertices does not match the degree of the data')

        #fill At matrix using slide 39 
        At_inv = np.ones((n_vertices,n_vertices))
        At_inv[1:,:] = vertices.T
        
        return (At_inv @ bary_data.T).T[:,1:]
    
    def barycentric_coordinates(data:np.ndarray,vertices:np.ndarray)-> np.ndarray:
        """_summary_
        get barycentric coordinates wrt to the simplex specified by vertices for the data

        Args:
            data (np.ndarray): data in cartesian coordinates
            vertices (np.ndarray): vertices in cartestian coordinates
        
        Returns:
            np.ndarray: _description_
        """
        #checking that dimensions are correct 
        
        if len(data.shape) == 2:
            n_datapoints , n_dim = np.shape(data)
        else:
            n_dim = len(data)
            n_datapoints = 1
        
        n_vertices, ndim = np.shape(vertices)
        
        if n_dim !=ndim: raise ValueError(f"dimensions of data and the vertices are not compatible {n_dim, ndim}")
        if n_vertices != ndim +1: raise ValueError(f'number of vertices does not match the degree of the data')

        #fill At matrix using slide 39 
        At_inv = np.ones((n_vertices,n_vertices))
        At_inv[1:,:] = vertices.T
        
        #make the datamatrix
        data_m = np.ones((n_vertices,n_datapoints))
        
        if n_datapoints ==1:
            data_m[1:] = data.reshape(-1,1)
        else:
            data_m[1:,:] = data.T
        
        return np.linalg.inv(At_inv) @ data_m
    
    def generate_multi_indices(n_vertices_simplex: int, polynomial_degree:int):
     """
     
     Generate all non-negative integer tuples of length 
     whose elements sum to `degree`, sorted in descending lexicographic order.
     """
     # All combinations in [0, degree]^dim
     candidates = [p for p in product(range(polynomial_degree + 1), repeat=n_vertices_simplex) if sum(p) == polynomial_degree]

     # Sort them in descending lexicographic order
     sorted_tuples = sorted(candidates, reverse=True)

     return np.array(sorted_tuples)
    
    def multinomial_coefficients(multi_indices:np.ndarray, polynomial_degree = None):
        if polynomial_degree:
            d = polynomial_degree
        else:
            d = np.sum(multi_indices,1)[0]
        return factorial(d) /np.prod(factorial(multi_indices),axis = 1)
    
    
    def get_basis_function(B_m_single, multi_indices):
        
        return np.prod(B_m_single ** multi_indices,1)
    
    
    
    def get_datapoints_index_in_simplex(data:np.ndarray,vertices:np.ndarray)-> np.ndarray:
        """ Function that checks whether the points in a cartesian coordinates system are within the simplex vertices

        Args:
            data (np.ndarray): data in cartesian coordinates
            vertices (np.ndarray): vertices in cartestian coordinates


        Returns:
            _type_: list of indices based on (data) which are within the simplex 
        """
        
        #checking that dimensions are correct 
        
        if len(data.shape) == 1:
            n_datapoints = 1
            n_dim = len(data)
        else:
            n_datapoints , n_dim = np.shape(data)
            
        n_vertices, ndim = np.shape(vertices)
        
        if n_dim !=ndim: raise ValueError(f"dimensions of data and the vertices are not compatible {n_dim, ndim}")
        if n_vertices != ndim +1: raise ValueError(f'number of vertices does not match the dimension of the vertics')
        
        # this is an delaunay triangulation of a single simplex so this is a valid 
        # method to do
        tri = Delaunay(vertices)
        s = tsearch(tri,data)
        
        return np.argwhere([s ==0])[:,1]

        
            
        
    
    def get_N_B_coefficients(polynomial_degree:int, dim_data:int) -> int:
        return int(comb(polynomial_degree+dim_data,dim_data))
    
    def get_barycentric_within_simplex(data:np.ndarray,vertices:np.ndarray)-> np.ndarray:
        #get datapoints within the simplex
        filtered_datapoints = data[SimplexPoly.get_datapoints_index_in_simplex(data,vertices)]
        return SimplexPoly.barycentric_coordinates(filtered_datapoints,vertices)
        
    def make_transformation_matrix(vertices: np.ndarray) -> np.ndarray:
        
        n_vertices, _ = vertices.shape
        
        #fill At matrix using slide 39 
        At_inv = np.ones((n_vertices,n_vertices))
        At_inv[1:,:] = vertices.T
        
        return np.linalg.inv(At_inv)
    
    def make_B_matrix(data: np.ndarray, vertices: np.ndarray , degree:int) -> np.ndarray:
        
        #get multi indices        
        n_vertices, n_dim_simplex = vertices.shape
        multi_indices = SimplexPoly.generate_multi_indices(n_vertices, degree) #multi_indices in descending order by magnitude [(2,0,0), (1,1,0), (1,0,1), (0,2,0), (0,1,1), (0,0,2) ] etc
        
        #Make B_matrix
        B_m = SimplexPoly.get_barycentric_within_simplex(data,vertices)
        _ ,n_data = B_m.shape
        width_matrix, _  = multi_indices.shape
        B_matrix = np.zeros((n_data,width_matrix))
        
        #get coefficient for each multi index in a list in descending order
        coeffs = SimplexPoly.multinomial_coefficients(multi_indices)
        
        #fill the B_matrix with the coefficients
        for i in range(n_data):
            b_i = SimplexPoly.get_basis_function(B_m[:,i],multi_indices)
            B_matrix[i,:] = coeffs * b_i
        
        return B_matrix
    
    def calculate_covariance(estimator,x,y,vertices,degree):
        
        # initialisation
        B = SimplexPoly.make_B_matrix(data = x, vertices =vertices, degree = degree)
        n_datapoints,k_regressors = B.shape
        
        # calculate error
        y_prediction = estimator(x)
        error = y_prediction - y
        
        # build covariance matrix
        variance = (error.T @ error) / (n_datapoints-k_regressors)
        cov_matrix = variance * np.linalg.inv(B.T @ B)
        
        assert(np.all(np.diag(cov_matrix)) > 0)
        
        return cov_matrix
        
    def OLS_estimation(cartesian_input:np.ndarray,y: np.ndarray,vertices: np.ndarray ,degree: int) -> np.ndarray:
       
        # make B-matrix -> In this matrix, everything that is not within the simplex is omitted 
        B = SimplexPoly.make_B_matrix(data = cartesian_input, vertices =vertices, degree = degree)
        y_cleaned = y[SimplexPoly.get_datapoints_index_in_simplex(data = cartesian_input, vertices = vertices)] #Remove points out of the simplex
        
        # Estimate the B-coefficients exp
        return np.linalg.solve(B.T @ B, B.T @ y_cleaned) 
            
    def make_estimation_func(x: np.ndarray, y: np.ndarray, vertices: np.ndarray, order: int) -> SimplexPolyEstimator:
        return SimplexPolyEstimator(x,y,vertices,order)
       
    
    def location_B_coefficients(vertices: np.ndarray,simplices: np.ndarray,polynomial_degree:int) -> np.ndarray:
        """get the cartesian coordinates of the B_coefficients for visualisation

        Args:
            vertices (np.ndarray): The cartesian location of the vertices. Dim (N_vertices, dim_data)
            simplices (np.ndarray): List of the vertices that form a simplex. dim (N_simplex, dim_data +1)
            polynomial_degree (int): degree of the simplex polynomial

        Returns:
            np.ndarray: B_coefficient_locations cartestian coordinates of dim (N_simplices,N_multi_indices,data_dim)
            list[str]: names of multi_indices
        """
        
        if len(simplices.shape) ==1:
            N_simplices =1
            N_vertex_per_simplex = len(simplices)
           
        else:
            N_simplices, N_vertex_per_simplex =  simplices.shape
        N_data, data_dim = vertices.shape
        
        multi_indices = SimplexPoly.generate_multi_indices(N_vertex_per_simplex, polynomial_degree) 
        bary_coordinates_indices = multi_indices/ polynomial_degree
        N_coefficients = len(bary_coordinates_indices)
        B_coefficient_locations = np.zeros((N_simplices * N_coefficients, data_dim))
        
        coefficient_name = [
            f"$c^{{{i}}}_{{{','.join(str(j) for j in multi_index)}}}$"
            for i in range(N_simplices)
            for multi_index in multi_indices]

        
        if N_simplices ==1:
            B_coefficient_locations =  SimplexPoly.bary_to_cartesian(bary_coordinates_indices,vertices)
            return B_coefficient_locations, coefficient_name
        
        for i,simplex in enumerate(simplices):
        
            B_coefficient_locations[i*N_coefficients:(i+1)*N_coefficients,:] = SimplexPoly.bary_to_cartesian(bary_coordinates_indices,vertices[simplex])
            
        
        if B_coefficient_locations.shape[0]  != len(coefficient_name): raise ValueError(f'coefficient location list length {B_coefficient_locations.shape[0]} != {len(coefficient_name)}length name coeficient list ')
               
        return B_coefficient_locations, coefficient_name
        
if __name__ == "__main__":
    
    def test(x):
        return 4 * x[0] + 5 * x[1]
    
    
    vertices = np.array([[1,2],[0,0],[2,0]])
    x = np.array([[0,0],[1.5,0.1],[0,2],[1,0.6],[0.2,0.4]])
    y = test(x.T)
    #y = 4 * np.ones(x.shape[0])
    
    
    vert = np.array([[1,1],[1,0],[0,0]])
    X = np.array([
                  [0.4,0.2],
                  [0.8,0.2],
                  [0.8,0.6]])
    B = SimplexPoly.make_B_matrix(X,vert,1)
  
   
