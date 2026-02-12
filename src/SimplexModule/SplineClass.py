from src.SimplexModule import Triangulation, generate_multi_indices, multinomial_coefficients
import scipy.linalg as spla
import numpy as np
from numpy.typing import NDArray
from typing import List, Callable

class Spline():
    
    def __init__(self, tri: Triangulation,
                 polynomial_degree: int, continuity_order: int):
        self.tri = tri
        self.polynomial_degree = polynomial_degree
        self.continuity_order = continuity_order
        
        # input validations
        self._validate_correct_order_simplices()
        self._validate_polynomial_degree_vs_continuity_order()
        
        # generate mapping between simplex id's and the global b_coefficients vector
        self.map_to_global_b_coefficients = self._build_simplex_to_global_mapping()
        self.n_b_coefficients = sum([len(self.map_to_global_b_coefficients[res]) for res in self.map_to_global_b_coefficients])
        
        # covariance matrix
        self.cov = np.full((self.n_b_coefficients, self.n_b_coefficients), np.nan)
        
        
        
     # build matrix functions
    
    
    # public API
    def make_estimator(self, datapoints_c: NDArray, Y: NDArray, solver: Callable) -> None:
        
        # estimate B-coefficients
        B_global, Y_global, I_map = self._build_regression_matrices( datapoints_c, Y)
        H_global = self._build_smoothness_matrix()
        b_coefficients, covariance = solver(B = B_global,Y =  Y_global,H = H_global)
        self._set_B_coefficients(b_coefficients)
        
        
        # estimate covariance matrix
        estimation = self.eval(datapoints_c)
        error = estimation - Y
        training_var = (error.T @ error) / (len(Y) - self.n_b_coefficients)
        self.cov = training_var * covariance
        
        # store matrices for visualisation
        self.H = H_global
        self.B = B_global
        
    def is_in(self, datapoints_c: NDArray) -> NDArray[np.bool]:
        
        result = np.full(datapoints_c.shape[0], np.False_)
        for simplex in self.tri.simplices:
            
            mask = simplex.point_is_in(datapoints_c)
            result[mask] = np.True_
        
        return result
    
    def find_simplex(self, datapoints_c: NDArray) -> NDArray[np.int_]:
        
        result = np.full(datapoints_c.shape[0], np.nan)
        for simplex in self.tri.simplices:
            
            mask = simplex.point_is_in(datapoints_c)
            result[mask] = simplex.id
        
        return result
    
    def eval(self, datapoints_c: NDArray) -> NDArray:
        
        # make sure that the correct shape is there for generating the results vector
        if datapoints_c.ndim ==1:
           datapoints_c.reshape(1,-1)
        results = np.full(datapoints_c.shape[0], np.nan)
        
        # looping all the simplices to evaluate the correct simplex
        # evaluate the simplex polynomials at the simplex class level.
        for simplex in self.tri.simplices:
            
            is_in_simplex = simplex.point_is_in(datapoints_c)
            results[is_in_simplex] = simplex.eval(datapoints_c[is_in_simplex])
        
        return results
            
    def directional_derivative(self, datapoints_c: NDArray, direction: NDArray, order ) -> NDArray:
           
        # make sure that the correct shape is there for generating the results vector
        if datapoints_c.ndim ==1:
           datapoints_c = datapoints_c.reshape(1,-1)
        if direction.ndim ==1:
            direction = direction.reshape(1,-1)
           
           
        assert (datapoints_c.shape == direction.shape)
        
        n_datapoints = datapoints_c.shape[0]
        results = np.full(n_datapoints, np.nan)
        
        
        
        # looping all the simplices to evaluate the correct simplex
        # evaluate the simplex polynomials at the simplex class level.
        for simplex in self.tri.simplices:
            
            is_in_simplex = simplex.point_is_in(datapoints_c)
            
            if (n_datapoints ==1 and not is_in_simplex) or not is_in_simplex.all():
                continue
                        
            results[is_in_simplex] = simplex.directional_derivative(datapoints_c[is_in_simplex], direction[is_in_simplex], order)
        
        return results
    # spline properties
    @property
    def B_coefficient_names(self)-> NDArray[np.str_]:
        names = []
        
        for simplex in self.tri.simplices:
            names.extend(simplex.B_coefficients_names)
        return names
    
    @property
    def location_b_coefficients_cartesian(self) -> NDArray:
        locations = []
        
        for simplex in self.tri.simplices:
            locations.append(simplex.location_b_coefficients_cartesian)
        return np.vstack(locations)
    
    @property
    def B_coefficients(self) -> NDArray[np.float64]:
        coefficients = []
        
        for simplex in self.tri.simplices:
            coefficients.append(simplex.B_coefficients)
        
        return np.concatenate(coefficients)
       
    
    
    # internal building functions
    def _build_regression_matrices(self, datapoints_c: NDArray, Y: NDArray) -> NDArray:
        
        # make lists to store the results which are later used to make the (block) matrices/vectors
        blocks = []
        y_stacking = []
        Imap = []
    
        for simplex in self.tri.simplices:
            B_local, valid_row_in_B = simplex.make_regression_matrix(datapoints_c)
            
            # append to the lists
            blocks.append(B_local[valid_row_in_B])
            y_stacking.append(Y[valid_row_in_B])
            Imap.append(simplex.id * np.ones(len(Y[valid_row_in_B])))

        # Assemble the global matrices
        B_global = spla.block_diag(*blocks)
        Y_global = np.concatenate(y_stacking)
        Imap = np.concatenate(Imap)
            
        
        return B_global, Y_global, Imap
        
    def _build_smoothness_matrix(self):
        
        connected_simplices = self.tri.find_connected_simplices()
        
        H = []
        
        if self.continuity_order == -1:
            return np.zeros((2,self.n_b_coefficients))
        
        for order in range(self.continuity_order+1):
            for id1, id2 in connected_simplices:
                
                H.append(self._local_smoothness_matrix(id1,id2,order))
            
            
        
        return np.vstack(H)  
    
    def _set_B_coefficients(self, B_coefficients: NDArray) -> None:
        
        # go over all simplices in the triangulation
        for simplex in self.tri.simplices:            
            simplex.set_B_coefficients(B_coefficients[self.map_to_global_b_coefficients[simplex.id]])
        
     
    def _build_simplex_to_global_mapping(self) -> dict[int, List[int]]:
        
        start_pointer = 0
        mapping = {}
        for simplex in self.tri.simplices:
            end_point = start_pointer + simplex.n_b_coefficients
            mapping[simplex.id] = np.array(list(range(start_pointer, end_point)))
            
            start_pointer = end_point
        return mapping
            
            
    def _local_smoothness_matrix(self, simplex_id1: int, simplex_id2: int, desired_order: int) -> NDArray:
        
        simplex1 = self.tri.get_simplex(simplex_id1)
        simplex2 = self.tri.get_simplex(simplex_id2)
        
        # find the edge and the out of edge vertex
        edge_vertices = self.tri.find_shared_vertices(simplex_id1, simplex_id2)
        out_vertex_1, out_vertex_2 = self.tri.find_out_of_edge_vertices(simplex_id1, simplex_id2)
        
        # check that we get a feasible input, 
        # dont have to check the vertices as that is done in the retrieval itself
        if len(edge_vertices) != simplex1.n_vertices - 1:
            raise ValueError(f'{simplex1} and {simplex2} do not share an edge')

        
        index_out_vertex_1 = simplex1.position_vertex(out_vertex_1.id)

       # The edge consists of n-1 vertices, where n is total amount of indices
        left_multi_indices = generate_multi_indices(simplex1.n_vertices,self.polynomial_degree)
        mask = left_multi_indices[:,index_out_vertex_1] == desired_order
        left_multi_indices = left_multi_indices[mask.ravel()]
        expension_terms =  generate_multi_indices(simplex1.n_vertices,desired_order)
        
        
        # map k0, k1 from LH to k0,k1 on RH
        right_multi_indicies = np.zeros(left_multi_indices.shape)
        edge_vertices_idx_1 = simplex1.position_vertex([vertex.id for vertex in edge_vertices])
        edge_vertices_idx_2 = simplex2.position_vertex([vertex.id for vertex in edge_vertices])
        right_multi_indicies[:,edge_vertices_idx_2] = left_multi_indices[:,edge_vertices_idx_1]

        
        # calculate the coordinates of the continuity point with respect to the continuity plane
        bary_out_vertex_1 = simplex2._to_barry(out_vertex_1.coordinates.reshape(1,-1))
        H_two_simplices = []
        
        for left_multi_index, right_multi_index in zip(left_multi_indices,right_multi_indicies):
            # get a clean row to 
            H_row = np.zeros(self.n_b_coefficients)
            final_multi_indics_RH = []
            
            
            # get all the correct multi indices for the rh side
            for term in expension_terms:
                final_multi_indics_RH.append(right_multi_index + term)
            
            
            # calculate the terms for the RH side of the equal sign at 73
            RH_entries = multinomial_coefficients(expension_terms)* simplex2.get_basis_function(bary_out_vertex_1, expension_terms)
            
        
            # first find the index in the b-coefficient vector for the multi indices and map that to the global vector
            LH_index_local = simplex1.find_index_multi_index(left_multi_index)
            H_row[self.map_to_global_b_coefficients[simplex1.id][LH_index_local]] = -1.0
                
            RH_index_local = simplex2.find_index_multi_index(final_multi_indics_RH)
            H_row[self.map_to_global_b_coefficients[simplex2.id][RH_index_local]] = RH_entries

            H_two_simplices.append(H_row)
 
        
        return np.vstack(H_two_simplices)
        
        
   
    #    validation functions
    def _validate_correct_order_simplices(self) -> None:
        
        for simplex in self.tri.simplices:
            
            if  simplex.polynomial_degree != self.polynomial_degree:
                raise ValueError(f"inconsistent polynomial degree ({simplex.polynomial_degree}) for simplex {simplex.id}  and B-spline ({self.polynomial_degree})")
    
    def _validate_polynomial_degree_vs_continuity_order(self) -> None:
        
        if self.polynomial_degree > self.continuity_order:
            return
        
        raise ValueError(f"Spline degree ({self.polynomial_degree}) must be larger than continuity order {self.continuity_order} ")
           
       
        
       