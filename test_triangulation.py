from src.SimplexModule import Simplex
from src.SimplexModule.Vertex import Vertex
from src.SimplexModule.Triangulation import Triangulation
import numpy as np
import scipy.linalg as spla


if __name__ == "__main__":
    v0 = Vertex(np.array([0,1]),0)
    v1 = Vertex(np.array([1,1]),1)
    v2 = Vertex(np.array([1,0]),2)
    v3 = Vertex(np.array([0,0]),3)
    # v5 = Vertex(np.array([0,0]),5)

    
   
    
    poly_degree = 1
    order = 0
    simplex1 = Simplex([v0,v1,v3],0,poly_degree)
    simplex2 = Simplex([v1,v2,v3],1,poly_degree)
    
    
    triangulation = Triangulation([simplex1, simplex2])

    
    
    X = np.array([0.2,0.8,0.4,0.2,0.8,0.2,0.8,0.6]).reshape((4,2))
    Y = np.array([-1,2,2,1]) 
    
    
    connected_simplices = triangulation.find_connected_simplices()
    shared_edge = triangulation.find_shared_vertices(*connected_simplices[0])
    out_of_simplex = triangulation.find_out_of_edge_vertices(simplex1.id, simplex2.id)
    print(shared_edge)
    print(out_of_simplex)
    
    
    assert 0
    B, Y, Imap = triangulation.build_regression_matrices(X, Y)
    
    theta = np.linalg.solve(B.T @ B, B.T @Y)
    
    print(theta)
    triangulation.set_B_coefficients(theta)
    print(triangulation.B_coefficients)
    print(triangulation.B_coefficient_names)
    
    for coeff, name in zip(triangulation.B_coefficients, triangulation.B_coefficient_names):
        print(f"{name}: {coeff}")

    
    print(triangulation.B_coefficient_names)
    simplices = [simplex1, simplex2]
        
      
    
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