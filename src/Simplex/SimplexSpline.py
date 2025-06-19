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
                      polynomial_degree:int):
        
        #generate multi_indices
        N_simplices, N_dim_simplex = simplices.shape #for 2d datapoints -> N_dim_simplex = 3
        self.multi_indices = SimplexPoly.generate_multi_indices(N_dim_simplex, polynomial_degree)
        
        #reshape coefficient vector into matrix where row index is the simplex number
        self.coefficients = coefficients.reshape((N_simplices,len(self.multi_indices))).T
        
        #vertices and simplices
        self.vertices = vertices
        self.simplices = simplices
        
    
    def __call__(self,datapoints:np.ndarray) -> np.ndarray:
        
        if len(datapoints.shape) ==1:
               N_datapoints = 1
        else:
           N_datapoints = datapoints.shape[0]
           results = np.zeros(N_datapoints)
           
        #find the correct simplices
        I_map, bary_coordinates = SimplexSpline.tsearchn(datapoints,self.vertices,self.simplices)
        #loop over all the datapoints and store them in the results index
        for result_index,simplex_index, bary_coord in zip(range(N_datapoints),I_map,bary_coordinates):
             #coef = coefficients[int(simplex_index),:]
             basis_func = SimplexPoly.get_basis_function(bary_coord,self.multi_indices)
             results[result_index] = self.coefficients[:,int(simplex_index)] @ basis_func
        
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
    
    def tsearchn(data:np.ndarray,vertices:np.ndarray,simplices:np.ndarray):

        #Implementation of Imap from tsearchn in matlab
        
        #special handling if only 1 datapoints is entered
        if len(data.shape) == 1:
            N_datapoints = 1
            n_dim = len(data)
        else:
            N_datapoints, n_dim = data.shape
        
        #setup initial arrays for the result
        Imap = -1*np.ones(N_datapoints,dtype=np.int8)
        bary_coordinates = np.ones((N_datapoints,n_dim+1)) 
        
        
        for simplex_number,simplex in enumerate(simplices): 
            
            #find the indices which are in the current simplex
            idx_in_simplex = SimplexPoly.get_datapoints_index_in_simplex(data,vertices[simplex])
            Imap[idx_in_simplex]= int(simplex_number)
            
            #get the bary_coordinates for the certain indices
            bary_coordinates[idx_in_simplex,:] = SimplexPoly.barycentric_coordinates(data[idx_in_simplex,:],vertices[simplex]).T
        
        
        return Imap, bary_coordinates
   
            
    def make_global_B_matrix(data:np.ndarray,vertices:np.ndarray,simplices:np.ndarray, degree:int):
        
        N_simplices, dim_barycoords = simplices.shape
        N_datapoints, dim_data = data.shape
        
        N_B_coeficients = SimplexPoly.get_N_B_coefficients(degree, dim_data)
        
        B = np.zeros((N_datapoints,N_simplices *N_B_coeficients ))
        
        Imap,BaryCoords = SimplexSpline.tsearchn(data, vertices, simplices)
        
        
        
        #make diagonal block matrix by stepping through each simplex
        row_index = 0
        for simplex_number,simplex in enumerate(simplices):
           
            #make local b matrix 
            indices = np.argwhere(Imap == simplex_number).flatten() 
            vertices_simplex = np.reshape(vertices[simplex],(dim_data+1,dim_data)) #reshaping cuz some errors from 
            local_B = SimplexPoly.make_B_matrix(data[indices], vertices_simplex, degree)
            
            #update global Bmatrix
            N_local_datapoints = len(indices)
            B[row_index: row_index+N_local_datapoints, simplex_number*N_B_coeficients: simplex_number*N_B_coeficients+N_B_coeficients] = local_B
            row_index += N_local_datapoints

        return B
    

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
        # returns the part of the row for the first simplex and for the second simplex seperate
        
        simplex1 = simplices[simplex1_idx,:]
        simplex2 = simplices[simplex2_idx,:]
        
        data_dim = 2
        #get general_kappas 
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

    
    #def make_callable_evaluate(coefficients:np.ndarray,
    #                  vertices:np.ndarray,
    #                  simplices: np.ndarray,
    #                  polynomial_degree:int) -> callable :
    #    
    #    #generate multi_indices
    #    N_simplices, N_dim_simplex = simplices.shape #for 2d datapoints -> N_dim_simplex = 3
    #    multi_indices = SimplexPoly.generate_multi_indices(N_dim_simplex, polynomial_degree)
    #    
    #    #reshape coefficient vector into matrix where row index is the simplex number
    #    coefficients = coefficients.reshape((N_simplices,len(multi_indices)))
    #    
    #    def evaluate_func(datapoints:np.ndarray) -> np.ndarray:
    #        
    #        if len(datapoints.shape) ==1:
    #            N_datapoints = 1
    #        else:
    #            N_datapoints = datapoints.shape[0]
    #            results = np.zeros(N_datapoints)
#
    #        #find the correct simplices
    #        I_map, bary_coordinates = SimplexSpline.tsearchn(datapoints,vertices,simplices)
    #        
    #        #loop over all the datapoints and store them in the results index
    #        for result_index,simplex_index, bary_coord in zip(range(N_datapoints),I_map,bary_coordinates):
    #            #coef = coefficients[int(simplex_index),:]
    #            basis_func = SimplexPoly.get_basis_function(bary_coord,multi_indices)
    #            results[result_index] = coefficients[int(simplex_index),:] @ basis_func
    #            
    #        return results
    #     
    #    return evaluate_func
    
    
    def Make_B_spline(data: np.ndarray,
                      Y: np.ndarray,
                      vertices: np.ndarray,
                      simplices: np.ndarray,
                      connected_simplices:np.ndarray,
                      continuity_order: int,
                      polynomial_degree:int,
                      method:int = 0 ) -> Tuple[callable, np.ndarray]:
        
        B =  SimplexSpline.make_global_B_matrix(data,vertices,simplices, polynomial_degree)
        H = SimplexSpline.make_global_H_matrix(vertices= vertices,
                                       Simplices = simplices,
                                       simplices_connected = connected_simplices,
                                       continuity_order =  continuity_order,
                                       degree_polynomial = polynomial_degree
                                       ) 

        if not np.all(np.sum(H,axis=1) ==0):
            raise ValueError("Continuity matrix rows do not add up to 0")
        if not np.all(np.abs(np.sum(B,axis=1) -1) < 1e-6):
            raise ValueError("B matrix does not add up correctly")

        # calculate the coefficients 
        #TODO: might be that the covariance needs to be scaled with the training data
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
            maxmethod_number = 1
            raise ValueError(f"Chosen method is not present. Max method number is {maxmethod_number}")

        evaluate_func = Estimator(coefficients = coefficients,
                                                             vertices = vertices,
                                                             simplices = simplices,
                                                             polynomial_degree=polynomial_degree)
        
        #get the training error #TODO: rescaled the total covariance matrix if needed 
        train_predictions = evaluate_func(data)
        train_error = train_predictions - Y
        N_datapoints =  len(train_error)
        N_param = len(coefficients)
        training_variance = np.mean(train_error**2) / (N_datapoints - N_param)       
        
        
        #print(np.sqrt(np.mean( train_error**2))/ np.mean(Y)) #print rmse
        
        return evaluate_func, covariance, training_variance
        
    
#    def make_continuity_matrix(data: np.ndarray ,vertices:np.ndarray, simplices:np.ndarray , continuity_order: int, degree_simplex: int):
#        """This function only works with 2D inputs
#
#        Args:
#            vertices (np.ndarray): _description_
#            simplices (np.ndarray): _description_
#            continuity_order (int): _description_
#            degree_simplex (int): _description_
#
#        Raises:
#            ValueError: _description_
#            ValueError: _description_
#        """
#        N_vertices,data_dim = vertices.shape #vertices must be order from 0 -> N_simplices
#        N_simplices, N_order_simplex = simplices.shape
#        
#        #input cleaning
#        if degree_simplex < continuity_order  : raise ValueError(f'Continuity ({continuity_order}) is too high for degree of simplex polynomial ({degree_simplex})')
#        if N_order_simplex != data_dim +1: raise ValueError(f'simplex order ({N_order_simplex}) is not consistend with dimension of the data ({data_dim})')
#        
#        #multi_indices
#        kappas = SimplexPoly.generate_multi_indices(data_dim+1,degree_simplex)
#        N_coefficient_single = len(kappas)
#          
#        gammas_for_all_orders = []
#        #get gammas for all orders
#        constrained_indices = []
#        for order in range(continuity_order+1):
#            constrained_indices.extend([kappa for kappa in kappas if kappa[1] == order])
#            gammas_for_all_orders.append(SimplexPoly.generate_multi_indices(data_dim+1,order))
#       
#        #Initialize smoothiness matrix H such that H* c =0
#        N_coefficients = N_coefficient_single * N_simplices
#        N_constraints = len(constrained_indices) * (N_simplices-1) 
#        H = np.zeros((N_constraints,N_coefficients)) #initialize
#        
#        #loop to fill the smoothness matrix. Each constraint is each own row 
#        row = np.zeros(N_coefficients)
#        for simplex_index in range(N_simplices-1):
#            
#            #go through each simplex (This part connects two simplices)
#            #constrained_multi_index is the multi_index which is linked to another point in another simplex
#            for i,constrained_multi_index in enumerate(constrained_indices): 
#                simplex = simplices[simplex_index]
#                next_simplex = simplices[simplex_index+ 1] 
#                
#                #get the order of continuity and the gammas for which it works 
#                cont_order = constrained_multi_index[1] #the second index is the continuity order slide 
#                gammas = gammas_for_all_orders[cont_order]
#                
#                #make calculations to fill the row for
#                row = np.zeros(N_coefficients)
#                
#                #Constrained index of the lower simplex == -1 
#                constrained_index = np.argwhere(np.all(kappas == constrained_multi_index,1)).flatten() + simplex_index* N_coefficient_single # adding the shift in the row based on the index of the simplex 
#                row[constrained_index] = -1
#                
#                #get the linking coefficient for the next simplex
#                out_of_simplex_vertex_index = np.setdiff1d(simplex, next_simplex)
#                bary_coordinate = SimplexPoly.barycentric_coordinates(vertices[out_of_simplex_vertex_index],vertices[next_simplex]) #need the other simplex (slide 105)
#                
#                basis_coefficients = SimplexPoly.basis_function_coefficients(gammas)
#                basis_functions = SimplexPoly.get_basis_function(bary_coordinate.T,gammas)
#                
#                linked_indices = np.argwhere(np.all(kappas == constrained_multi_index + gammas,1)).flatten() + (simplex_index + 1)* N_coefficient_single
#                 
#                row[linked_indices] = np.array([basis_coefficients @ basis_functions])
#                  
#                #Input into smoothness matrix
#                H[i] = row
#        
#        return H
#       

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