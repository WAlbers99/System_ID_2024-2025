



from src.SimplexModule.Vertex import Vertex
from src.SimplexModule import generate_multi_indices, multinomial_coefficients
from typing import List
import numpy as np
from numpy.typing import NDArray

# from math import factorial, prod


class Simplex:
    
    def __init__(self, vertices:List[Vertex], simplex_index: int, polynomial_degree: int):
        self.vertices = self._sort_vertices(vertices)
        self.id = simplex_index
        self.dim_simplex = self.n_vertices -1
        self.polynomial_degree = polynomial_degree

        # make transformation matrix and multi indices/ multi nomial coefficients
        self._A = self._make_transformation_matrix_A()
        self.multi_indices = generate_multi_indices(self.n_vertices, self.polynomial_degree)
        self._multinomial_coefficents  = multinomial_coefficients(self.multi_indices,self.polynomial_degree)
        
        
        
        # initialize b_coefficients vector 
        self._ESTIMATOR = False
        self.B_coefficients = np.full(len(self.multi_indices), np.nan)
        self.cov_B_coefficients = np.full((len(self.multi_indices),len(self.multi_indices)), np.nan)
    
    
    def eval(self, datapoints_c: NDArray)->NDArray:
        
        if not self._ESTIMATOR:
            raise RuntimeError(f"Simplex Polynomial is not ready for evaluation,"
                               f"First call set B-coeffficients() ")
        
        # transform to bary and check if point is in the simplex
        I_map = self.point_is_in(datapoints_c)
        datapoints_b = self._to_barry(datapoints_c)
        
        # calculate the estimated result and set to zero if the value is not in the simplex
        basis_funcs = self._multinomial_coefficents * self.get_basis_function(datapoints_b, self.multi_indices)
        results = basis_funcs @ self.B_coefficients
        results[~I_map] = 0
        
        return results
    
    def directional_derivative(self, datapoint_c: NDArray, direction: NDArray, derivative_order = int) -> NDArray:
        
        if not self._ESTIMATOR:
            raise RuntimeError(f"Simplex Polynomial is not ready for evaluation,"
                               f"First call set B-coeffficients() ")
        
        
        point_two_deriv = datapoint_c +  direction
        
        # transform to bary and check if point is in the simplex
        I_map = self.point_is_in(datapoint_c)
        datapoints_b = self._to_barry(datapoint_c)
        datapoint_two_b = self._to_barry(point_two_deriv)
        
        a = datapoint_two_b - datapoints_b 
        assert(np.sum(a, axis = 1) < 1e-6)
        
        # calculate the estimated result and set to zero if the value is not in the simplex
        reduced_multi_indices = generate_multi_indices(self.n_vertices, self.polynomial_degree - derivative_order)
        multinomial_reduced = multinomial_coefficients(reduced_multi_indices)
        casteljau = self._casteljau(a, derivative_order)
        
        basis_funcs = multinomial_reduced * self.get_basis_function(datapoints_b, reduced_multi_indices)
        results = basis_funcs @ casteljau @ self.B_coefficients
        results[~I_map] = 0
        
        return results
    
    
    
    
    
    
        
    # public API
    def make_estimator(self, datapoints_c: NDArray, Y: NDArray) -> None:
        
        # generate regression matrices
        B, valid_points = self.make_regression_matrix(datapoints_c)
        B= B[valid_points]
        Y_est = Y[valid_points]
        
        # estimate parameters and set the coefficients
        cov_matrix = np.linalg.inv(B.T @ B)
        b_coefficients = cov_matrix @ (B.T @ Y_est)
        self.set_B_coefficients(b_coefficients)
        
        #calculate errors
        estimation = self.eval(datapoints_c)
        epsilons = estimation - Y
        
        # calculate parameter covariance matrix
        n_training_datapoints = valid_points.sum() #this returns the total of true booleans
    
        training_rmse = (epsilons.T @ epsilons) / (n_training_datapoints - len(self.B_coefficients))
        cov_matrix = training_rmse * cov_matrix
        
        self.set_covariance(cov_matrix)
        
               
    def make_regression_matrix(self, datapoints_c: NDArray):
        
        self._check_dimension_c(datapoints_c)
        
        # remove points that are out of the matrix
        I_map = self.point_is_in(datapoints_c)
        bary_coordinates = self._to_barry(datapoints_c)
        
        bary_coordinates[~I_map] = np.nan

        basis_func =  self.get_basis_function(bary_coordinates,self.multi_indices)

        B = self._multinomial_coefficents * basis_func
        
        return B, I_map
    
    
    def set_B_coefficients(self, B_coefficients: NDArray) -> None:
        
        if len(B_coefficients) != len(self.B_coefficients):
            raise IndexError(f'Length vector to set B_coefficients ({len(B_coefficients)}) does not match the expected length {len(self.B_coefficients)}')

        self.B_coefficients = B_coefficients
        self._ESTIMATOR = True
        
    def set_covariance(self, cov_B_coefficients: NDArray):
        
        if cov_B_coefficients.shape != self.cov_B_coefficients.shape:
            raise IndexError(f"Setting covariance matrix with incorrect dimensions")
        
        self.cov_B_coefficients = cov_B_coefficients
        
    def find_index_multi_index(self, search_multi_index: NDArray) -> NDArray[np.int64]:
        """Find indices of one or more multi-indices in self.multi_indices.

        Example:
            self.multi_indices = [[1,0,0],
                                [0,1,0],
                                [0,0,1]]
            search_multi_index = [0,1,0] -> returns array([1])

            search_multi_index = [[0,1,0],
                                [0,0,1]] -> returns array([1,2])

        Args:
            search_multi_index: 1D (d,) or 2D (m,d) array of multi-indices to find.

        Returns:
            1D array of indices in self.multi_indices that match any searched row.
        """
        # Ensure int arrays
        multi = np.asarray(self.multi_indices, dtype=np.int64)
        search = np.asarray(search_multi_index, dtype=np.int64)

        # Ensure 2D (n_rows, n_cols)
        if multi.ndim == 1:
            multi = multi.reshape(1, -1)
        if search.ndim == 1:
            search = search.reshape(1, -1)

        # Validate dimension
        if multi.shape[1] != search.shape[1]:
            raise ValueError(
                f"multi-index dimension mismatch: self.multi_indices has {multi.shape[1]} cols, "
                f"search_multi_index has {search.shape[1]} cols."
            )

        # Row-wise structured views so np.isin compares whole rows
        multi_row = multi.view([('', np.int64)] * multi.shape[1]).ravel()
        search_row = search.view([('', np.int64)] * search.shape[1]).ravel()

        mask = np.isin(multi_row, search_row)
        return np.nonzero(mask)[0].astype(np.int64)
      
    def get_vertices(self, vertex_ids: List[int]) -> List[Vertex]:
        
        return [self.get_vertex(idx) for idx in vertex_ids]
    
    def get_vertex(self, vertex_idx: int) -> Vertex:
        
        correct_vertex_index = [i for i,vertex in enumerate(self.vertices) if vertex.id == vertex_idx]
        
        if len(correct_vertex_index) == 0:
            raise LookupError(f"Vertex with index {vertex_idx} is not in this simplex")
        if len(correct_vertex_index) >1:
            raise LookupError(f"{len(correct_vertex_index)} Vertices with index {vertex_idx} in this simplex")
        
        return self.vertices[correct_vertex_index[0]]
        
        
    def point_is_in(self, datapoints: NDArray) -> NDArray[np.bool]:
        
        self._check_dimension_c(datapoints)
        bary_coordinates = self._to_barry(datapoints)
        
        # return false if datapoint is not in simplex which means a negative component in 
        return np.all(bary_coordinates > -1e-8, axis= 1) 
        
    def vertex_is_in(self, vertex_ids: NDArray[np.int64]) -> NDArray[np.bool]:
        
        if type(vertex_ids) != NDArray:
            vertex_ids = np.array(vertex_ids, np.int_)
        
        return np.isin(vertex_ids, np.array(self.vertex_ids))
        
    def position_vertex(self, vertex_ids: NDArray) -> int:
        if type(vertex_ids) != NDArray:
            vertex_ids = np.array(vertex_ids, np.int_)
        if not self.vertex_is_in(vertex_ids).all():
            raise IndexError(f'At least one vertex with ids {vertex_ids} is not in {self}')
        
        return np.argwhere(np.isin(self.vertex_ids, vertex_ids)).flatten() 
        
        
    def get_basis_function(self, points_b, multi_indices):
        kernel = points_b[:, np.newaxis, :]  ** multi_indices[np.newaxis,:,:]
        
        return np.prod(kernel, axis = 2)        
    
    def __repr__(self):
        return f"Simplex {self.id}"
       
      # retrieve properties of simpex 
    
    @property
    def B_coefficients_names(self) -> List[str]:
        return[
                 f"c^{{{self.id}}}_{{{','.join(map(str, multi_index))}}}"
                 for multi_index in self.multi_indices
                ]
    
    @property
    def n_vertices(self) -> int:
        return len(self.vertices)
    
    @property
    def n_b_coefficients(self) -> int:
        return len(self.multi_indices)
    
    @property
    def vertex_ids(self):
        return np.array([vertex.id for vertex in self.vertices])
    
    @property
    def location_b_coefficients_cartesian(self): 
        # slide 57
        location_b = self.multi_indices / self.polynomial_degree
        return self._to_cartesian(location_b)
    
    # internal class functions
    def _make_transformation_matrix_A(self) -> NDArray:
        n_vertices =  self.n_vertices
        At_inv = np.ones((n_vertices,n_vertices))
        
        for ivertex, vertex in enumerate(self.vertices):
        
            At_inv[1:,ivertex] = vertex.coordinates
        
        return np.linalg.inv(At_inv)
    
         
    def _to_barry(self, points_c: NDArray) -> NDArray:
        """
        Transforms a point in Cartesian coordinates to barycentric coordinates
        within this simplex. Also be outside this simplex so negative bary coordinate
        
        Args:
            point (NDArray): The Cartesian coordinates of the point. dim (n_datapoints, dim_data)
        
        Returns:
            NDArray: The barycentric coordinates of the point of said simplex.
        """
        # Ensure point is a column vector
        self._check_dimension_c(points_c)
        
        n_datapoints = self._n_datapoints(points_c)
        
        # Create augmented point vector
        augmented_point = np.ones((self.n_vertices,n_datapoints) )
        augmented_point[1:,:] = points_c.T
        
        # Calculate barycentric coordinates
        data_b = self._A @ augmented_point
        
        # axis= 0 means to sum a row which is a single data point
        assert (np.all(np.abs(data_b.sum(axis = 0) - 1)  < 1e-8))
        
        # return that data_b[0] such that shape is (N_datapoint,n_vertices)
        return data_b.T
    
    def _to_cartesian(self, points_b:NDArray) -> NDArray:
        
        self._check_dimension_b(points_b)
        
        #  [1,x] = At^{-1} b
        # first row is ones by construction and transpose back such that points_c[0] -> points_b[0]
        return np.linalg.solve(self._A, points_b.T)[1:].T
    
   
    def _sort_vertices(self, vertices:List[Vertex]):
        sorted_vertices = sorted(vertices, key = lambda vertex: vertex.id) 
        vertices_ids = set([simplex.id for simplex in sorted_vertices])

        if len(sorted_vertices) != len(vertices_ids):
            raise ValueError(f"Multiple vertices with same ids")

        return sorted_vertices
    
    def _check_dimension_c(self, data_c: NDArray) -> None:
        
        if len(data_c.shape) ==1:
            dim_data = len(data_c)
        
        else:
            dim_data = data_c.shape[1]
            
        assert (dim_data == self.dim_simplex)
    
    def _check_dimension_b(self, data_c: NDArray) -> None:
        
        if len(data_c.shape) ==1:
            dim_bary = len(data_c)
        
        else:
            dim_bary = data_c.shape[1]
            
        assert (dim_bary == self.dim_simplex +1)
        
    def _n_datapoints(self, data: NDArray) -> int:
        """No input validation is done, first run the _check_dimension func to validate the data

        Args:
            data (NDArray): cartesian datapoints

        Returns:
            n_datapoints(int):
        """
        if len(data.shape) ==1:
            return 1
        return data.shape[0]
    
    def _casteljau(self, directional_coordinate: NDArray, order: int) -> NDArray:
        thetas = generate_multi_indices(self.n_vertices, self.polynomial_degree)
        kappas = generate_multi_indices(self.n_vertices, self.polynomial_degree - order)
        
        P = np.zeros((len(kappas), len(thetas)))
  
        for i, kappa in enumerate(kappas):
                    for j, theta in enumerate(thetas):
                        gamma = theta - kappa

                        if np.all(gamma >= 0) and int(np.sum(gamma)) == int(order):

                            multinomial_coefficient = multinomial_coefficients( np.array([gamma]))
                            basis_terms = self.get_basis_function(directional_coordinate,  np.array([gamma]))
                            
                            P[i, j] = multinomial_coefficient * basis_terms
                            
        return P
                
        
        
    
        
        
