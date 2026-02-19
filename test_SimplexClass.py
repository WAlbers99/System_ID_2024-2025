import os, sys
from src.SimplexModule.SimplexClass import Simplex
from src.SimplexModule.Vertex import Vertex
import numpy as np
import scipy.linalg as spla

if __name__ == "__main__":
    v0 = Vertex(np.array([0,1]),0)
    v1 = Vertex(np.array([1,1]),1)
    v2 = Vertex(np.array([1,0]),2)
    v3 = Vertex(np.array([0,0]),3)
    
    poly_degree = 1

    simplex1 = Simplex([v0,v1,v3],0,poly_degree)
    simplex2 = Simplex([v1,v2,v3],1,poly_degree)
    
    # print(simplex1)
    
    # print(simplex2.vertex_is_in([4,1]))
    
    simplices = [simplex1, simplex2]
        
    X = np.array([0.2,0.8,0.4,0.2,0.8,0.2,0.8,0.6]).reshape((4,2))
    Y = np.array([-1,2,2,1])    
    
    
    # simplex2.make_estimator(X, Y)
    tests_indices  = simplex2.multi_indices[1:3]
    print(tests_indices)
    
    print(simplex2.multi_indices[simplex2.find_index_multi_index(tests_indices)])
    
    assert 0 
    print(simplex2.cov_B_coefficients)
    
    B, imap = simplex2.make_regression_matrix(X)
    
    B = B[imap]
    Y = Y[imap]
    
    c = np.linalg.solve(B.T @ B, B.T @ Y)
    
    simplex2.set_B_coefficients(c)
    
    
    print(simplex2(np.array([[0.6,0.4]])))
    
    blocks = []
    y_stacking = []
    
    for simplex in simplices:
        local_b, valid_bool = simplex.make_regression_matrix(X)
        blocks.append(local_b[valid_bool])
        y_stacking.append(Y[valid_bool])
    
    B_global = spla.block_diag(*blocks)
    Y_global = np.concatenate(y_stacking)
    print(B_global)
    print(Y_global)
    
    theta = np.linalg.solve(B_global.T @ B_global, B_global.T @ Y_global)
    print(theta)
    
    # bary_coords = simplex.to_barry(point)
    # print(simplex.B_coefficients_str)
    # B, Imap = simplex.make_regression_matrix(point)
    # print(B[Imap])
    # 
    # print(simplex.location_b_coefficients_cartesian[0])
    
    
    # print(simplex.point_is_in(point))
    # print("Barycentric coordinates:", bary_coords)

    # print((simplex.A))
    # simplex.point_is_in()
    
    # H = np.arange(9)
    # H = H.reshape(3,3)
    # print(H)
    # print(H.sum(axis=1))