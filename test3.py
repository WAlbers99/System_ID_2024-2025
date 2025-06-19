import time
from src.Simplex.SimplexGrid import *
from src import Plotter
from src import Simplex_poly, SimplexSpline
import numpy as np
from matplotlib import pyplot as plt
    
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
continuity_order = 0
simplex_poly_degree = 1
L = 1
Nx= 1
Ny= 1
N_sample_points = 30


#Example data
X = np.array([[0.2,0.8],
                  [0.4,0.2],
                  [0.8,0.2],
                  [0.8,0.6]])
Y = np.array([-1,2,2,1])
vertices = np.array([[0,1],[1,1],[1,0],[0,0]])
simplices = np.array([[0,1,3],[1,2,3]])

# make grid 
#vertices = make_grid_origin(Lx= L,
#                     Ly = L,
#                     Nx = Nx,
#                     Ny = Ny)
#simplices = triangulate_grid(Nx,Ny)
adjacent_simplices = find_adjacent_simplices(simplices)

print(vertices)
print(simplices)

## generate datapoints
#X = np.array([[0.8,0.3],
#              [0.77,0.86],
#              [0.12,0.71],
#              [0.85,0.61]])
#X = generate_random_points_in_square(N_sample_points,(L/2,L/2),L)
#print(X.shape)
##Y = 4 + np.sin(0.2*X[:,0]) * (1 + X[:,1] **2) #+ np.random.randn()
#Y = 0.2*X[:,0]  + X[:,1] *2 + 0.1*np.random.randn()
#B = SimplexSpline.make_global_B_matrix(X,vertices,simplices, simplex_poly_degree) 
#H = SimplexSpline.make_global_H_matrix(vertices= vertices,
#                                   Simplices = simplices,
#                                   simplices_connected = adjacent_simplices,
#                                   continuity_order =  continuity_order,
#                                   degree_simplex = simplex_poly_degree
#                                   )
#print(np.sum(H,axis=1))
#print(B)
#print(SimplexSpline.langrangian_multiplier_method(B,H,Y))
#print(SimplexSpline.null_space_method(B,H,Y))

B_spline , covariance, training_variance = SimplexSpline.Make_B_spline(X,Y,
                                                         vertices,simplices,adjacent_simplices,
                                                         continuity_order, simplex_poly_degree, 
                                                         method = 2)
y_predict = B_spline(X)
print(covariance)
print(f'coefficients:')
print(B_spline.coefficients)
xx = np.meshgrid()

plotter.plot_3d_surface_with_point(X[:,0],X[:,1],Y,title = 'true' ,fignum=0)
plotter.plot_3d_surface_with_point(X[:,0],X[:,1],y_predict,title = 'estimated', fignum=1)
plotter.plot_3d_surface_with_point(X[:,0],X[:,1],y_predict - Y,title = 'error', fignum=2)

I_map ,_ = SimplexSpline.tsearchn(X,vertices,simplices)
ax = plotter.plot_simplices(vertices, simplices)
plotter.overlay_scatter(ax,X, labels= I_map)
plt.show()

