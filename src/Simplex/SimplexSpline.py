from src.Simplex.Simplex_poly import SimplexPoly
import numpy as np
from scipy.linalg import null_space
from matplotlib import pyplot as plt
import warnings
from typing import Tuple



class Estimator:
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
                      M):
        
        #generate multi_indices
        N_simplices, N_dim_simplex = simplices.shape #for 2d datapoints -> N_dim_simplex = 3
        self.multi_indices = SimplexPoly.generate_multi_indices(N_dim_simplex, polynomial_degree)
        self.N_coefficients_per_simplex = len(self.multi_indices)
        
        #get coefficient vector and the multi_index coefficiets
        self.coefficients = coefficients
        self.polynomial_coefficients = SimplexPoly.basis_function_coefficients(self.multi_indices)
        
        #vertices and simplices
        self.vertices = vertices
        self.simplices = simplices
        
        #meta data for trouble shooting
        self.B = B
        self.H = H
        self.M = M #KKT
        
    def store_covariance(self,covariance):
        self.variance = np.diag(covariance)
        self.covariance = covariance
    
    def __call__(self,datapoints:np.ndarray) -> np.ndarray:
        
        if len(datapoints.shape) ==1:
               N_datapoints = 1
        else:
           N_datapoints = datapoints.shape[0]
           results = np.zeros(N_datapoints)
           
        #find the correct simplices
        I_map, bary_coordinates = SimplexSpline.tsearchn(datapoints,self.vertices,self.simplices)
        #loop over all the datapoints and store them in the results index
        for location in range(N_datapoints):
             
            #grab bary coordinates and simplex number
            bary_coord = bary_coordinates[location]
            simplex_index = I_map[location]
            
            #Evaluate the basis functions and store it in a row
            basis_func = self.polynomial_coefficients * SimplexPoly.get_basis_function(bary_coord,self.multi_indices)
            
            #Multiply basis functions with the coefficients -> result
            start_index = simplex_index * self.N_coefficients_per_simplex
            end_index = start_index  + self.N_coefficients_per_simplex
            results[location] = self.coefficients[start_index:end_index] @  basis_func
        
        return results
        
        
        

class SimplexSpline:
    
    
    def langrangian_multiplier_method(B:np.ndarray,H:np.ndarray,Y:np.ndarray, epsilon:float = 1e-8,N_iterations = 5):
                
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
        
        #slides 124
        Gamma = null_space(H) #expensive computation
        B_free = B @ Gamma
        C_free = np.linalg.solve(B_free.T @ B_free, B_free.T @ Y)
        
        """ 
        LSE problem in free space. However we only projected these coefficient
        Based on stochastics y = Ax -> cov(y) = A cov(x) A^T
        = 
        """
        
        covariance = Gamma @ np.linalg.inv(B_free.T @ B_free) @ Gamma.T
        
        return Gamma @ C_free, covariance
    
    def tsearchn(data:np.ndarray,vertices:np.ndarray,simplices:np.ndarray) -> Tuple[np.ndarray,np.ndarray]:

        #Implementation of Imap from tsearchn in matlab
        
        #special handling if only 1 datapoints is entered
        if len(data.shape) == 1:
            N_datapoints = 1
            n_dim = len(data)
        else:
            N_datapoints, n_dim = data.shape
        
        #setup initial arrays for the result
        Imap = -1*np.ones(N_datapoints,dtype=np.int8)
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
        
        #s
        N_B_coeficients = SimplexPoly.get_N_B_coefficients(degree, dim_data)
        Imap,BaryCoords = SimplexSpline.tsearchn(data, vertices, simplices)
        
        
        
        #make diagonal block matrix by stepping through each simplex
        B = np.zeros((N_datapoints,N_simplices *N_B_coeficients ))
        Y_reordered = np.zeros(N_datapoints)
        row_index = 0
        for simplex_number,simplex in enumerate(simplices):
           
            #make local b matrix 
            indices = np.argwhere(Imap == simplex_number).flatten() 
            vertices_simplex = np.reshape(vertices[simplex],(dim_data+1,dim_data)) #reshaping cuz some errors from 
            local_B = SimplexPoly.make_B_matrix(data[indices], vertices_simplex, degree)
            
            #update global Bmatrix
            N_local_datapoints = len(indices)
            B[row_index: row_index+N_local_datapoints, simplex_number*N_B_coeficients: simplex_number*N_B_coeficients+N_B_coeficients] = local_B
            
            #update reordered Y matrix
            Y_reordered[row_index: row_index+N_local_datapoints] = Y[indices]

            #update row index
            row_index += N_local_datapoints
        return B, Y_reordered
    

    def find_index_for_indices(A,B):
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
            N_boundary_simplices, _ = simplices_connected.shape
        
        #input cleaning
        if degree_polynomial+1 < continuity_order  : raise ValueError(f'Continuity ({continuity_order}) is too high for degree of simplex polynomial ({degree_polynomial})')
        
        N_coefficients_per_simplex = SimplexPoly.get_N_B_coefficients(degree_polynomial,N_order_simplex-1)
        
        #get dimensions of the H matrix
        N_columns = N_simplices * N_coefficients_per_simplex # this is the length of the coefficient vector
        N_rows_continuity_per_boundary = [(degree_polynomial + 1- i) for i in range(continuity_order+1)] #get the number of conditions that are present based on the contuity order
        N_rows_per_boundary = sum(N_rows_continuity_per_boundary)
        
        N_rows = N_rows_per_boundary *N_boundary_simplices #data dim |* .. * ..
        
        if continuity_order == -1:
            return np.zeros((2,N_columns))
        
        H = np.zeros((N_rows,N_columns))
        
        #generate the two blocks which need to be added 
        for i,connected_simplices in enumerate(simplices_connected):
            
            #simplex id's
            simplex1_idx = connected_simplices[0]
            simplex2_idx = connected_simplices[1]
            
            #get the local continuity block
            lower_simplex, higher_simplex = SimplexSpline.continuity_two_simplices(vertices,Simplices,simplex1_idx,simplex2_idx,continuity_order,degree_polynomial)
            
            for split in range(continuity_order+1):
                
                dN_rows = N_rows_continuity_per_boundary[split]
                row_index_start_global = i * N_rows_per_boundary  + sum(N_rows_continuity_per_boundary[:split])# the number of rows per boundary * ith boundary + local length
                row_index_end_global = row_index_start_global + dN_rows

                #get position for row locations in the lower & higher simplex block
                row_index_start_local = sum(N_rows_continuity_per_boundary[:split])
                row_index_end_local = row_index_start_local + dN_rows
                
                

                #update lower block
                H[row_index_start_global:row_index_end_global, simplex1_idx * N_coefficients_per_simplex: (simplex1_idx+1) * N_coefficients_per_simplex  ] = lower_simplex[row_index_start_local:row_index_end_local ]
                H[row_index_start_global:row_index_end_global, simplex2_idx * N_coefficients_per_simplex: (simplex2_idx+1) * N_coefficients_per_simplex   ] = higher_simplex[row_index_start_local:row_index_end_local ]
        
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

        Notes
        -----
        - The continuity constraints are constructed in barycentric coordinates.
        - The returned matrices can be assembled into a global continuity matrix H.
        - Constraints of order 0 enforce function value continuity (C⁰), order 1 enforces first derivative continuity (C¹), etc.
        - Internally uses geometric arguments from simplex theory and basis expansions across shared facets.
        """
        # get the simplex vertices
        simplex1 = simplices[simplex1_idx,:]
        simplex2 = simplices[simplex2_idx,:]
        
        #now hardcoded but could be set dynamically later
        data_dim = 2
        
        #get general kappas 
        kappas = SimplexPoly.generate_multi_indices(data_dim+1,degree_poly)        
        
        #sizing of arrays
        N_constraints = sum([(degree_poly + 1- i) for i in range(continuity_order+1)])
        N_kappas = len(kappas)
        lower_simplex = np.zeros((N_constraints,N_kappas))
        upper_simplex = np.zeros((N_constraints,N_kappas))
        
        #get bary coordinates wrt to second simplex even though location is in the first simplex (slide 105)
        out_vertex = simplex2[1]
        bary_out_of_simplex= SimplexPoly.barycentric_coordinates(vertices[out_vertex],vertices[simplex1])
        
        #get out of plane vertices index for. Needed based on slide 101
        (OutVertex1, OutVertex2) = SimplexSpline.find_boundary_simplices(simplex1=simplex1, simplex2=simplex2)
        
        #we loop through the constraints but it is somewhat hard to keep track of the index -> keep manual pointer
        start_row_index = 0
        for order in range(continuity_order+1):
            #finding which kappas are linked to eachother
            LH_kappas, RH_kappas, gammas = SimplexSpline.valid_permutations(degree_poly,order, (OutVertex1, OutVertex2))
            LH_indices = SimplexSpline.find_index_for_indices(kappas,LH_kappas)
            
            #calculated the barry coefficients which can be used to multiply with the basis functions
            bary_coeff = SimplexPoly.basis_function_coefficients(gammas)

           # print(LH_kappas)
            for i,left_kappa in enumerate(LH_kappas):
                
                row_index = i + start_row_index
                #left matrix
                lower_simplex[row_index,LH_indices[i]] = -1 

                #right matrix
                expension= RH_kappas[i] + gammas
                RH_indices =  SimplexSpline.find_index_for_indices(kappas,expension)
                basis_funcs = SimplexPoly.get_basis_function(bary_out_of_simplex.T,gammas)
                
                #get the higher simplex index with the positive or the B functions
                if order == 0:
                    upper_simplex[row_index,RH_indices] = 1
                else:
                    upper_simplex[row_index,RH_indices] = bary_coeff * basis_funcs
                    
            #update manual pointer to the row. We update it with the length of the diagonal in the simplex that is the continuity order away from the boundary
            start_row_index += degree_poly + 1 - order 
            
        return lower_simplex, upper_simplex
        
        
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
        
      
    def valid_permutations(degree_dim:int, continuitity_order:int, position_out_plane_vertices:np.ndarray, data_dim =2):
        kappas = SimplexPoly.generate_multi_indices(data_dim+1, degree_dim)
        gammas = SimplexPoly.generate_multi_indices(data_dim+1, continuitity_order)
        
        #left hand
        LH_kappas = kappas[kappas[:,position_out_plane_vertices[0]] == continuitity_order ]
    
        #right_hand
        RH_kappas = SimplexPoly.generate_multi_indices(data_dim+1, degree_dim-continuitity_order)
        RH_kappas = RH_kappas[RH_kappas[:,position_out_plane_vertices[1]] == 0]
                
        return LH_kappas, RH_kappas, gammas

    
   
    
    
    def Make_B_spline(data: np.ndarray,
                      Y: np.ndarray,
                      vertices: np.ndarray,
                      simplices: np.ndarray,
                      connected_simplices:np.ndarray,
                      continuity_order: int,
                      polynomial_degree:int,
                      method:int = 0 ) -> Tuple[callable, np.ndarray, float]:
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
        connected_simplices : np.ndarray
            Adjacency information for each simplex used to enforce continuity across shared facets.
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
        evaluate_func : callable
            A function that can evaluate the fitted B-spline model at arbitrary input points.
        covariance : np.ndarray
            Covariance matrix of the fitted coefficients, scaled by estimated noise variance.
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
            M = SimplexSpline.make_KKT_matrices(B,H)
            B_y = B.T @ Y
            pinv = np.linalg.pinv(M)
            N_coefficients = len(B_y)
            covariance = pinv[:N_coefficients,:N_coefficients]
            coefficients = covariance @ B_y
        
        else: 
            maxmethod_number = 2
            raise ValueError(f"Chosen method is not present. Max method number is {maxmethod_number}")

        evaluate_func = Estimator(coefficients = coefficients,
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
        training_variance = np.mean(train_error**2) / (N_datapoints - N_param)       
        
        #rescale the covariance matrix based on the training_variance 
        covariance = training_variance * covariance
        evaluate_func.store_covariance(covariance)
                
        return evaluate_func, covariance, training_variance
        


if __name__ == "__main__":
    import time
    from SimplexGrid import *
    from ..Plotter import Plotter
    
    def rmse(x:np.ndarray,y:np.ndarray):
        return np.sqrt(np.mean( (x-y)* (x-y)))
    
    
    def generate_random_points_in_square(N:int, center=(1, -0.5), length:float=2.):
        half_len = length / 2
        x_min, x_max = center[0] - half_len, center[0] + half_len
        y_min, y_max = center[1] - half_len, center[1] + half_len

        x = np.random.uniform(x_min, x_max, N)
        y = np.random.uniform(y_min, y_max, N)
    
        return np.vstack((x, y)).T

    
    #This solves for the example 6.8 on slide 126
    
    plotter = Plotter()
    
    #params
    continuity_order = 1
    simplex_poly_degree = 4
    L = 4
    Nx= 3
    Ny= 2
    N_sample_points = 2000
    
    
    #Example data
    #XData = np.array([[0.2,0.8],
    #                  [0.4,0.2],
    #                  [0.8,0.2],
    #                  [0.8,0.6]])
    #YData = np.array([-1,2,2,1])
    
    # make grid 
    vertices = make_grid(Lx= L,
                         Ly = L,
                         Nx = Nx,
                         Ny = Ny)
    simplices = triangulate_grid(Nx,Ny)
    adjacent_simplices = find_adjacent_simplices(simplices)
    
    # generate datapoints
    X = generate_random_points_in_square(N_sample_points,(L/2,L/2),L)
    #Y = 4 + np.sin(0.2*X[:,0]) * (1 + X[:,1] **2) #+ np.random.randn()
    Y = 0.2*X[:,0] * (1 + X[:,1] **2) #+ np.random.randn()
    B = SimplexSpline.make_global_B_matrix(X,vertices,simplices, simplex_poly_degree) 
    H = SimplexSpline.make_global_H_matrix(vertices= vertices,
                                       Simplices = simplices,
                                       simplices_connected = adjacent_simplices,
                                       continuity_order =  continuity_order,
                                       degree_simplex = simplex_poly_degree
                                       )
    #print(np.sum(H,axis=1))
    #print(B)
    #print(SimplexSpline.langrangian_multiplier_method(B,H,Y))
    #print(SimplexSpline.null_space_method(B,H,Y))
    
    B_spline , _ = SimplexSpline.Make_B_spline(X,Y,vertices,simplices,adjacent_simplices,continuity_order, simplex_poly_degree, method = 0)

    y_predict = B_spline(X)
    
    plotter.plot_3d_surface_with_point(X,Y, fignum=0)
    plotter.plot_3d_surface_with_point(X,Y, fignum=1)
    
    plt.show()