
from src.SimplexModule.Simplex_poly import SimplexPoly
from src.SimplexModule import SimplexGrid
import numpy as np
from scipy.linalg import null_space
from matplotlib import pyplot as plt
import warnings
from typing import Tuple
from scipy.special import comb
from math import factorial


class SimplexSplineEstimator:
    """This is a fancy way of making a function in python
        The init makes sure that all the meta data is stored correctly
        __call__ makes it behave like a function
    """
    def __init__(self, coefficients:np.ndarray,
                      vertices:np.ndarray,
                      simplices: np.ndarray,
                      polynomial_degree:int,
                      B: np.ndarray,
                      H: np.ndarray,
                      M)-> None:
        
        #generate multi_indices directly
        N_simplices, N_dim_simplex = simplices.shape #for 2d datapoints -> N_dim_simplex = 3
        self.multi_indices = SimplexPoly.generate_multi_indices(N_dim_simplex, polynomial_degree)
        self.N_coefficients_per_simplex = len(self.multi_indices)
        
        self.polynomial_degree = polynomial_degree
        self.dim_data = N_dim_simplex -1
        
        #get coefficient vector and the multi_index coefficiets
        self.B_coefficients = coefficients
        self.multinomial_coefficients = SimplexPoly.multinomial_coefficients(self.multi_indices)
        
        #vertices and simplices
        self.vertices = vertices
        self.simplices = simplices
        
        #meta data for trouble shooting
        self.B = B
        self.H = H
        self.M = M #KKT
        
    def store_covariance(self,covariance: np.ndarray) -> None:
        """Function to store the covariance of the estimator

        Args:
            covariance (_type_): _description_
        """
        self.variance = np.diag(covariance)
        self.covariance = covariance

    
    def __call__(self,datapoints:np.ndarray) -> np.ndarray:
        
        if len(datapoints.shape) ==1:
               N_datapoints = 1
        else:
           N_datapoints = datapoints.shape[0]
           results = np.full(N_datapoints, np.nan)
           
        #find the correct simplices
        I_map, bary_coordinates = SimplexSpline.tsearchn(datapoints,self.vertices,self.simplices)
        #loop over all the datapoints and store them in the results index
        for location in range(N_datapoints):
             
            #grab bary coordinates and simplex number
            bary_coord = bary_coordinates[location]
            simplex_index = I_map[location]
            
            if simplex_index == -1:
                raise ValueError(f"Datapoint {datapoints[location]} is not in any simplex")
            
            #Evaluate the basis functions and store it in a row
            basis_func = self.multinomial_coefficients * SimplexPoly.get_basis_function(bary_coord,self.multi_indices)
            
            #Multiply basis functions with the coefficients -> result
            start_index = int(simplex_index) * self.N_coefficients_per_simplex
            end_index = start_index  + self.N_coefficients_per_simplex
            results[location] = self.B_coefficients[start_index:end_index] @  basis_func
        
        return results
    
    def calculate_directional_derivative(self, datapoint:np.ndarray, direction:np.ndarray, order:int) -> float:
        """Calculate the directional derivative of the B-spline at a given datapoint in a specified direction.

        Args:
            datapoint (np.ndarray): The point at which to evaluate the derivative.
            direction (np.ndarray): The direction vector for the derivative.
            order (int): The order of the derivative."""

        assert(len(datapoint.flatten()) == self.dim_data) #Datapoint and direction must have the same dimension
        
        # need to add a second point to use custom tsearchn, remove after the search
        datapoints = np.ones((2,self.dim_data)) * datapoint.flatten()
        datapoints[0] = datapoint
        I_map, bary_coordinate_point = SimplexSpline.tsearchn(datapoints,self.vertices,self.simplices)
        I_map = I_map[0]
        bary_coordinate_point = bary_coordinate_point[0]
        assert I_map != -1, f"Datapoint {datapoint} is not in any simplex"
        
        # Get the directional coordinate with respect the simplex and check that it is valid 
        point_two_deriv = datapoint +  direction
        bary_coordinate_two = SimplexPoly.barycentric_coordinates(point_two_deriv.flatten(),self.vertices[self.simplices[I_map]])
        a = bary_coordinate_two.flatten() - bary_coordinate_point.flatten()
        assert (sum(a) < 1e-6), "Directional coordinate must be zero in barycentric coordinates"
        
        # calculate the directional derivative
        P = SimplexSpline.make_casteljau_matrix(directional_coordinate = a, 
                                                continuity_order = order, 
                                                poly_degree = self.polynomial_degree, 
                                                n_vertices = len(bary_coordinate_point))
        multi_indices_reduced = SimplexPoly.generate_multi_indices(len(bary_coordinate_point), self.polynomial_degree - order)
        multinomial_coeffs = SimplexPoly.multinomial_coefficients(multi_indices_reduced)
        basis_funcs_reduced = SimplexPoly.get_basis_function(bary_coordinate_point, multi_indices_reduced)
        
        return multinomial_coeffs * basis_funcs_reduced @ P @ self._B_coefficient_simplex(I_map)
    
    
    def _B_coefficient_simplex(self, simplex_index:int) -> np.ndarray:
        """Get the B-coefficients for a given simplex index.

        Args:
            simplex_index (int): The index of the simplex.

        Returns:
            np.ndarray: The indices of the B-coefficients for the given simplex index."""
        start_index = int(simplex_index) * self.N_coefficients_per_simplex
        end_index = start_index  + self.N_coefficients_per_simplex
        return self.B_coefficients[start_index:end_index]
    
    def get_grid_multiple_indices(self):
        
        B_coefficient_location, B_coefficient_names = SimplexPoly.location_B_coefficients(vertices=self.vertices,
                                            simplices=self.simplices,
                                            polynomial_degree=self.polynomial_degree)
        
        
        return B_coefficient_location, B_coefficient_names
        

class SimplexSpline:
        
    def n_continuity_equations(n_edges: int, polynomial_degree: int, continuity_order: int, dim_data: int = 2) -> int:
        """Calculate the total number of rows in the global Smoothness Matrix (H) for an n-variate spline.
            
            This function implements Theorem 5 (phd cc. de visser) to determine the total number of continuity 
            conditions required for r-th order continuity (C^r) across all shared edge facets 
            in a triangulation. Each row represents a single de Boor continuity equation 
            relating B-coefficients between adjacent simplices.

            Args:
                n_edges (int): The total number of shared edge facets (boundaries) between 
                    adjacent simplices in the triangulation (E).
                polynomial_degree (int): The total degree (d) of the B-form polynomials.
                continuity_order (int): The desired order of smoothness (r). Must be less 
                    than the polynomial degree (r < d).
                dim_data (int, optional): The dimensionality (n) of the data domain. 
                    Defaults to 2. (bi-variate splits)

            Returns:
                int: The total number of continuity equations (rows in H). Calculated as 
                    the number of conditions per edge (Rr) multiplied by the total 
                    number of edges (E).
        """
        Rm = lambda m: factorial(polynomial_degree - m + dim_data -1 ) / (factorial(dim_data - 1 ) * factorial(polynomial_degree - m))

        Rr  = sum([Rm(r) for r in range(continuity_order + 1)]) 
    
        return int(Rr * n_edges)

    def langrangian_multiplier_method(B:np.ndarray,H:np.ndarray,Y:np.ndarray,*, epsilon:float = 1e-8,N_iterations = 5):
                
        #pre multiply already matrices
        multipliers = np.ones(H.shape[0])
        LHS_inv =2 * B.T @ B + 1/epsilon * H.T @ H #also covariance matrix 
        RHS = 2 * B.T @ B
        
        #first iteration
        c_k = np.linalg.solve(LHS_inv, 2 * B.T @ Y - H.T @ multipliers)
        
        #further iterations
        for i in range(N_iterations):
            c_k1 = np.linalg.solve(LHS_inv,RHS @ c_k )
        
            #stop when error is sufficiently small
            error = np.linalg.norm(c_k1-c_k)/np.linalg.norm(c_k)
            if error < 1e-5:
                return c_k1, LHS_inv
            
            #update previous value
            c_k = c_k1
            
        #raise warming if solution has not converged
        
        #raise Warning(f"Langrangian multiplier method has not converged. Error is {error}")
        warnings.warn(f"Langrangian multiplier method has not converged. Error is {error}")

        
        return c_k1, LHS_inv
    
    
    def null_space_method(B:np.ndarray,H:np.ndarray,Y:np.ndarray):
        
        #slides 124 and check that H @ C = 0 in the original space
        Gamma = null_space(H) #expensive computation
        B_free = B @ Gamma
        C_free = np.linalg.solve(B_free.T @ B_free, B_free.T @ Y)
        C = Gamma @ C_free
        
        
        not_continous = (np.abs(H @ C) < 1e-6).all()
        if not not_continous:
            raise ValueError(f"Solution is not contious: -> ")
        
        # LSE problem in free space. However we projected these coefficient
        # Based on stochastics y = Ax -> cov(y) = A cov(x) A^T
        covariance = Gamma @ np.linalg.inv(B_free.T @ B_free) @ Gamma.T
        return C, covariance
    
    def tsearchn(data:np.ndarray,vertices:np.ndarray,simplices:np.ndarray) -> Tuple[np.ndarray,np.ndarray]:

        #Implementation of Imap from tsearchn in matlab
        
        #special handling if only 1 datapoints is entered
        if len(data.shape) == 1:
            N_datapoints = 1
            n_dim = len(data)
        else:
            N_datapoints, n_dim = data.shape
        
        #setup initial arrays for the result
        Imap = -1*np.ones(N_datapoints, dtype= np.int64)
        bary_coordinates = 100*np.ones((N_datapoints,n_dim+1)) #high value immediately is immediately noted if it remains 
        
        
        for simplex_number,simplex in enumerate(simplices): 
            
            #find the indices which are in the current simplex
            idx_in_simplex = SimplexPoly.get_datapoints_index_in_simplex(data,vertices[simplex])
            Imap[idx_in_simplex]= int(simplex_number)
            
            #get the bary_coordinates for the certain indices
            bary_coordinates[idx_in_simplex,:] = SimplexPoly.barycentric_coordinates(data[idx_in_simplex,:],vertices[simplex]).T
        
        return Imap, bary_coordinates
   
            
    def make_global_B_matrix(data:np.ndarray,Y: np.ndarray,vertices:np.ndarray,simplices:np.ndarray, degree:int):
        
        #input cleaning and defining
        N_simplices, dim_barycoords = simplices.shape
        N_datapoints, dim_data = data.shape
        
        if len(Y) != N_datapoints: raise ValueError(f'Dimensions of the input data and output data do not match: {N_datapoints}, {len(Y)}' )
        assert (dim_barycoords -1) == dim_data, f'Data dimension ({dim_data}) and simplex dimension ({dim_barycoords -1}) do not match'
        
        N_B_coeficients_per_simplex = SimplexPoly.get_N_B_coefficients(degree, dim_data) # get number of B-coefficients
        Imap,_ = SimplexSpline.tsearchn(data, vertices, simplices) # bary coordinates are solved for in local B-matrix building
        
        assert np.all(Imap >=0), "Some datapoints are not in any simplex"
        
        #make diagonal block matrix by stepping through each simplex
        B = np.zeros((N_datapoints,N_simplices *N_B_coeficients_per_simplex ))
        Y_reordered = np.zeros(N_datapoints)
        start_row_index = 0
        
        
        # loop over all simplices to first local B-matrice and use them to assemble the global matrix
        for simplex_number,simplex in enumerate(simplices):
           
            #make local b matrix 
            indices = np.argwhere(Imap == simplex_number).flatten() 
            cartesian_coord_vertices_simplex = np.reshape(vertices[simplex],(dim_data+1,dim_data)) #get vertices in formate [[vertex_0], [vertex_1 ], etc.. ]
            local_B = SimplexPoly.make_B_matrix(data[indices], cartesian_coord_vertices_simplex, degree)
            
            
            #update global Bmatrix
            
            # determine location local Bmatrix in global Bmatrix
            N_local_datapoints = len(indices) # number of datapoints in the simplex
            end_row_index = start_row_index+N_local_datapoints
            start_column = simplex_number*N_B_coeficients_per_simplex
            end_column = start_column + N_B_coeficients_per_simplex
            
            # update matrix
            B[start_row_index:end_row_index ,start_column : end_column] = local_B
            
            #update reordered Y matrix
            Y_reordered[start_row_index: end_row_index] = Y[indices]

            #update row index
            start_row_index =  end_row_index
            
        return B, Y_reordered
    
    def find_location_specific_multi_index(A,B):
        # TODO: check whether this implementation is correct
        #finds the row indices of A which are also a row in B
        # Convert rows to structured type so we can compare entire rows
        A_view = A.view([('', A.dtype)] * A.shape[1])
        B_view = B.view([('', B.dtype)] * B.shape[1])

        # Find which rows in A are also in B
        mask = np.isin(A_view, B_view)

        # Get the indices
        return  np.where(mask)[0]
        
    def make_global_H_matrix(vertices: np.ndarray, Simplices:np.ndarray, simplices_connected:np.ndarray, continuity_order: int, degree_polynomial: int):
        
        """
        Construct the global continuity constraint matrix H for a B-spline defined over a simplicial complex.

        This matrix enforces continuity conditions (up to a specified order) between B-spline basis functions
        defined on adjacent simplices in the mesh. Each pair of connected simplices contributes a set of linear
        constraints corresponding to shared boundary conditions.

        Parameters
        ----------
        vertices : np.ndarray
            Array of shape (V, d) representing the coordinates of the vertices.
        Simplices : np.ndarray
            Array of shape (S, d+1) where each row contains indices into `vertices` that define a simplex.
        simplices_connected : np.ndarray
            Array of shape (B, 2), where each row contains the indices of two connected simplices sharing a common face.
        continuity_order : int
            The order of continuity to enforce across simplex boundaries (e.g., 0 = C⁰, 1 = C¹).
        degree_polynomial : int
            Degree of the local polynomial basis functions.

        Returns
        -------
        H : np.ndarray
            The global constraint matrix of shape (N_constraints, N_total_coefficients), where each row represents
            a continuity constraint across a shared simplex boundary.

        Raises
        ------
        ValueError
            If `continuity_order` is greater than the polynomial degree + 1, or if input dimensions are inconsistent.

        Notes
        -----
        - The resulting matrix H can be combined with the design matrix B to form a KKT system or null-space
          formulation for constrained least-squares fitting.
        - Internally uses local continuity constraints between each simplex pair via `continuity_two_simplices`.
        - If `continuity_order == -1`, a dummy (2-row) zero matrix is returned.
        """

        #get dimension data from the simplices
        N_simplices, N_order_simplex = Simplices.shape
        if len(simplices_connected.shape) ==1:
            N_boundary_simplices = 1
        else:
            N_boundary_simplices, data_dim = simplices_connected.shape
        
        #input cleaning
        if degree_polynomial+1 < continuity_order  : raise ValueError(f'Continuity ({continuity_order}) is too high for degree of simplex polynomial ({degree_polynomial})')
        
        # get dimension for global H matrix
        N_coefficients_per_simplex = SimplexPoly.get_N_B_coefficients(degree_polynomial,data_dim)
        
        #get dimensions of the H matrix
        N_B_coefficients_global = N_simplices * N_coefficients_per_simplex # this is the length of the coefficient vector
        N_rows = SimplexSpline.n_continuity_equations(n_edges = N_boundary_simplices,
                                                        polynomial_degree = degree_polynomial,
                                                        continuity_order = continuity_order,
                                                        dim_data = data_dim)
        
        # ca
        N_rows_per_connection = SimplexSpline.n_continuity_equations(n_edges = 1,
                                                        polynomial_degree = degree_polynomial,
                                                        continuity_order = continuity_order,
                                                        dim_data = data_dim)
        
        # If there doesnt need to be continuity return a zero matrix
        if continuity_order == -1:
            return np.zeros((2,N_B_coefficients_global))
        
        # intialize the continuity matrix
        H = np.zeros((N_rows,N_B_coefficients_global))
        
                
        #generate the two blocks which need to be added 
        for i,connected_simplices in enumerate(simplices_connected):
            
            #simplex id's
            simplex1_idx = connected_simplices[0]
            simplex2_idx = connected_simplices[1]
            
            #get the local continuity blocks
            H_simplex1, H_simplex2 = SimplexSpline.continuity_two_simplices(vertices,Simplices,simplex1_idx,simplex2_idx,continuity_order,degree_polynomial)
            
            # fill the entire row to insert later in the global_matrix
            H_single_connection = np.zeros((N_rows_per_connection,N_B_coefficients_global))

            # simplex 1 block
            simplex1_start = N_coefficients_per_simplex *simplex1_idx
            simplex1_end = simplex1_start + N_coefficients_per_simplex
            H_single_connection[:,simplex1_start: simplex1_end] = H_simplex1
            
            # simplex 2 block
            simplex2_start = N_coefficients_per_simplex *simplex2_idx
            simplex2_end = simplex2_start + N_coefficients_per_simplex
            H_single_connection[:, simplex2_start: simplex2_end] = H_simplex2
            
            # fill global continuity matrix per rows segment which is the continuity equations between simplex 1 and simplex 2
            global_start = i * N_rows_per_connection
            global_end = global_start +  N_rows_per_connection
            H[global_start: global_end, :] = H_single_connection
            


        return H
    
    
    def continuity_two_simplices( vertices: np.ndarray, simplices: np.ndarray, simplex1_idx:int, simplex2_idx:int, continuity_order: int, degree_poly: int ):
        """
        Construct continuity constraint rows between two adjacent simplices.

        This function computes the contribution of each of two adjacent simplices to the global continuity
        constraint matrix. These constraints enforce continuity up to a given order between basis functions
        defined on each simplex.

    
        Parameters
        ----------
        vertices : np.ndarray
            Array of vertex coordinates (V x d), where V is the number of vertices and d is the spatial dimension.
        simplices : np.ndarray
            Array of simplex definitions (S x (d+1)), where each row contains indices into `vertices`.
        simplex1_idx : int
            Index of the first (reference) simplex in the `simplices` array.
        simplex2_idx : int
            Index of the adjacent (neighboring) simplex.
        continuity_order : int
            The desired order of continuity across the shared facet (e.g., 0 for C⁰, 1 for C¹).
        degree_poly : int
            Degree of the local polynomial basis functions used in the B-spline formulation.

        Returns
        -------
        lower_simplex : np.ndarray
            Matrix block representing constraint coefficients associated with the first simplex.
        upper_simplex : np.ndarray
            Matrix block representing constraint coefficients associated with the second simplex.
        """
        # get the simplex vertices
        simplex1 = simplices[simplex1_idx,:]
        simplex2 = simplices[simplex2_idx,:]
        
        #now hardcoded but could be set dynamically later
        _ , data_dim = vertices.shape
        # Input cleaning and crash if dimesnions do not match
        assert(simplex1.shape == simplex2.shape)
        assert(len(simplex1) == data_dim +1)

        #get general kappas 
        multi_indices = SimplexPoly.generate_multi_indices(len(simplex1),degree_poly)        
        
        #sizing of arrays
        N_constraints = SimplexSpline.n_continuity_equations(n_edges = 1, polynomial_degree = degree_poly,
                                                             continuity_order = continuity_order, 
                                                             dim_data = data_dim)
        N_multi_indices = len(multi_indices)
        h_simplex1 = np.zeros((N_constraints,N_multi_indices))
        h_simplex2 = np.zeros((N_constraints,N_multi_indices))
                
        #get out of plane vertices index for. Needed based on slide 101
        (OutVertex1, OutVertex2) = SimplexSpline.find_boundary_simplices(simplex1=simplex1, simplex2=simplex2)
        
        #get bary coordinates wrt to second simplex even though location is in the first simplex (slide 105)
        bary_out_of_simplex= SimplexPoly.barycentric_coordinates(data = vertices[simplex2[OutVertex2]],vertices =vertices[simplex1])

        #we loop through the constraints but it is somewhat hard to keep track of the index -> keep manual pointer
        start_row_index = 0
        for order in range(continuity_order+1):
            #finding which kappas are linked to eachother
            LH_kappas, RH_kappas, gammas = SimplexSpline.valid_permutations_multi_index(degree_poly,order, (OutVertex1, OutVertex2))
            LH_indices = SimplexSpline.find_location_specific_multi_index(multi_indices,LH_kappas)
            
            #calculated the multi nomial coefficients which can be used to multiply with the basis functions
            multinomial_coefficients = SimplexPoly.multinomial_coefficients(gammas)

            for i,left_kappa in enumerate(LH_kappas):
                
                row_index = i + start_row_index
                #left matrix
                h_simplex1[row_index,LH_indices[i]] = -1 

                #right matrix
                expension= RH_kappas[i] + gammas
                RH_indices =  SimplexSpline.find_location_specific_multi_index(multi_indices,expension)
                basis_funcs = SimplexPoly.get_basis_function(bary_out_of_simplex,gammas)
                
                #get the higher simplex index with the positive or the B functions
                if order == 0:
                    h_simplex2[row_index,RH_indices] = 1
                else:
                    h_simplex2[row_index,RH_indices] = multinomial_coefficients * basis_funcs
                    
            #update manual pointer to the row. We update it with the length of the diagonal in the simplex that is the continuity order away from the boundary
            start_row_index += degree_poly + 1 - order 
        
        
        return h_simplex1, h_simplex2
        
        
    def make_KKT_matrices(B,H):
        """
        Construct the KKT (Karush-Kuhn-Tucker) system matrix for constrained least squares.

        This function forms the augmented system matrix M that enforces equality constraints
        of the form H @ c = 0 while minimizing the squared error ||B @ c - y||².

        Parameters
        ----------
        B : np.ndarray
            The design matrix (N x P), where each row contains basis function evaluations at a data point.
        H : np.ndarray
            The constraint matrix (C x P), enforcing continuity or other linear constraints on coefficients.

        Returns
        -------
        M : np.ndarray
            The augmented KKT matrix of shape (P + C) x (P + C), used in constrained optimization:
                M = [[BᵀB, Hᵀ],
                     [ H ,  0 ]]
        """
        BTB = B.T @ B       
        HT = H.T          
        zero_block = np.zeros((H.shape[0], H.shape[0]))

        # Stack the blocks to form M
        top = np.hstack((BTB, HT))
        bottom = np.hstack((H, zero_block))
        M = np.vstack((top, bottom))
        return M
        
    
    def find_boundary_simplices(simplex1, simplex2):
        # Find values in simplex1 not in simplex1, and vice versa
        # This assumes that the simplex arrays are sorted based on the vertex number
        out_vertex1 = np.setdiff1d(simplex1, simplex2)
        out_vertex2 = np.setdiff1d(simplex2, simplex1)
        
        odd1_idx = np.where(simplex1 == out_vertex1)[0][0]
        odd2_idx = np.where(simplex2 == out_vertex2)[0][0]
        
        return odd1_idx,odd2_idx
        
      
    def valid_permutations_multi_index(degree_dim:int, continuitity_order:int, position_out_plane_vertices:np.ndarray, data_dim =2):
        kappas = SimplexPoly.generate_multi_indices(data_dim+1, degree_dim)
        gammas = SimplexPoly.generate_multi_indices(data_dim+1, continuitity_order)
        
        #left hand
        LH_kappas = kappas[kappas[:,position_out_plane_vertices[0]] == continuitity_order ]
    
        #right_hand
        RH_kappas = SimplexPoly.generate_multi_indices(data_dim+1, degree_dim-continuitity_order)
        RH_kappas = RH_kappas[RH_kappas[:,position_out_plane_vertices[1]] == 0]
                
        return LH_kappas, RH_kappas, gammas

    def pseudo_inverse_KKT(B:np.ndarray,H:np.ndarray,Y:np.ndarray):
        M = SimplexSpline.make_KKT_matrices(B,H)
        B_y = B.T @ Y
        pinv = np.linalg.pinv(M)
        N_coefficients = len(B_y)
        covariance = pinv[:N_coefficients,:N_coefficients]
        coefficients = covariance @ B_y
        return coefficients , covariance
    
    def Make_B_spline(data: np.ndarray,
                      Y: np.ndarray,
                      vertices: np.ndarray,
                      simplices: np.ndarray,
                      continuity_order: int,
                      polynomial_degree:int,
                      method:int = 0 ) -> Tuple[SimplexSplineEstimator,float]:
        """
        Construct a global B-spline estimator from simplex-based data using one of several fitting methods.

        This function builds the global B-matrix and continuity matrix H, solves the constrained least squares
        problem to determine the B-spline coefficients, and returns an evaluation function along with the
        scaled covariance matrix and estimated training variance.

        Parameters
        ----------
        data : np.ndarray
            The input data points (N x d) where N is the number of samples and d is the dimension.
        Y : np.ndarray
            Output values corresponding to each data point (N x 1).
        vertices : np.ndarray
            Vertices of the mesh (V x d), where V is the number of vertices.
        simplices : np.ndarray
            Array of simplices (S x (d+1)), where each row contains indices into `vertices` defining a simplex.
        continuity_order : int
            The continuity constraint (e.g., 0 for C⁰, 1 for C¹).
        polynomial_degree : int
            Degree of the polynomial used in each simplex basis function.
        method : int, optional
            Method used to solve for spline coefficients:
            - 0: Lagrangian multiplier method (default)
            - 1: Null-space method
            - 2: Pseudo-inverse solution of KKT system

        Returns
        -------
        evaluate_func : SimplexSplineEstimator
            A function that can evaluate the fitted B-spline model at arbitrary input points.
        training_variance : float
            Estimated training variance (mean squared residual error scaled by degrees of freedom).

        Raises
        ------
        ValueError
            If the continuity matrix or B-matrix are invalid, or if an unsupported method is selected.

        Notes
        -----
        This method assumes that the domain is partitioned into a simplicial mesh and constructs a globally
        continuous B-spline basis using simplex splines. The problem is solved via constrained least squares.
        """
        
        
        # find the connected simplies
        connected_simplices = SimplexGrid.find_adjacent_simplices(simplices)
 
        
        # make the global B and H matrices
        B,Y =  SimplexSpline.make_global_B_matrix(data,Y,vertices,simplices, polynomial_degree)
        H = SimplexSpline.make_global_H_matrix(vertices= vertices,
                                       Simplices = simplices,
                                       simplices_connected = connected_simplices,
                                       continuity_order =  continuity_order,
                                       degree_polynomial = polynomial_degree
                                       ) 
        
        M = SimplexSpline.make_KKT_matrices(B,H)

        if not np.all(np.abs(np.sum(H,axis=1)) < 1e-6 ):
            raise ValueError("Continuity matrix rows do not add up to 0")
        if not np.all(np.abs(np.sum(B,axis=1) -1) < 1e-6):
            raise ValueError("B matrix does not add up correctly")

        # calculate the coefficients 
        if method == 0:
            coefficients , covariance = SimplexSpline.langrangian_multiplier_method(B,H,Y)
        elif method == 1:
            coefficients , covariance = SimplexSpline.null_space_method(B,H,Y)
        elif method == 2:
            coefficients , covariance = SimplexSpline.pseudo_inverse_KKT(B,H,Y)
        
        else: 
            maxmethod_number = 2
            raise ValueError(f"Chosen method is not present. Max method number is {maxmethod_number}")

        evaluate_func = SimplexSplineEstimator(coefficients = coefficients,
                                                             vertices = vertices,
                                                             simplices = simplices,
                                                             polynomial_degree=polynomial_degree,
                                                             B = B,
                                                             H= H,
                                                             M = M)
        
        #get the training error 
        train_predictions = evaluate_func(data)
        train_error = train_predictions - Y
        N_datapoints =  len(train_error)
        N_param = len(coefficients)
        residual_variance = (train_error.T @ train_error) / (N_datapoints - N_param)       

        
        #rescale the covariance matrix based on the training_variance 
        covariance = residual_variance * covariance
        evaluate_func.store_covariance(covariance)
                
        return evaluate_func, residual_variance
        
   
        
    def make_casteljau_matrix(directional_coordinate: np.ndarray, poly_degree: int, continuity_order: int, n_vertices: int) -> np.ndarray:
        """
        Computes the de Casteljau matrix P_{d, d-m}(a).
        
        Args:
            a: Directional coordinate (barycentric representation of a direction).
            d: The original polynomial degree.
            m: The order of the derivative (degree reduction amount).
            n_vertices: Number of vertices in the simplex (n + 1).
            
        Returns:
            P: The de Casteljau matrix of shape (d_star_hat, d_hat).
        """
        # Get multi-indices for the original degree d (Columns)
        thetas = SimplexPoly.generate_multi_indices(n_vertices, poly_degree)
        
        # Get multi-indices for the reduced degree d-m (Rows) 
        kappas = SimplexPoly.generate_multi_indices(n_vertices, poly_degree - continuity_order)
        
        # Initialize the matrix with zeros
        P = np.zeros((len(kappas), len(thetas)))
        
        # Iterate through each row (kappa) and column (theta) to find valid relations
        for i, kappa in enumerate(kappas):
            for j, theta in enumerate(thetas):
                gamma = theta - kappa

                if np.all(gamma >= 0) and int(np.sum(gamma)) == int(continuity_order):

                    multinomial_coefficient = SimplexPoly.multinomial_coefficients(np.array([gamma]))
                    basis_terms = SimplexPoly.get_basis_function(directional_coordinate, np.array([gamma]))
                    
                    P[i, j] = multinomial_coefficient * basis_terms
                    
        return P

