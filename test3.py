import time
from src.Simplex.SimplexGrid import *
from src import Plotter
from src import SimplexSpline
from src.Simplex.Simplex_poly import SimplexPoly
import numpy as np
from matplotlib import pyplot as plt
    
def rmse(x:np.ndarray,y:np.ndarray):
    return np.sqrt(np.mean( (x-y)* (x-y)))


def generate_random_points_in_square(N:int, length: float ,center=(1, -0.5),):
    half_len = length / 2
    x_min, x_max = center[0] - half_len, center[0] + half_len
    y_min, y_max = center[1] - half_len, center[1] + half_len
    x = np.random.uniform(x_min, x_max, N)
    y = np.random.uniform(y_min, y_max, N)

    return np.vstack((x, y)).T

#This solves for the example 6.8 on slide 126

plotter = Plotter()

#params
continuity_order = -1
simplex_poly_degree = 2
L = 1
Nx= 1
Ny= 1
N_sample_points = 100


""" 
#trouble_shoot_H
vertices = np.array([[0,0],[1,0],[0,1],[1,1]])
simplices = np.array([[0,2,3],[0,1,3]])
connected_simplices = np.array([[0,1]])


left_matrix, right_matrix = SimplexSpline.continuity_two_simplices(vertices,simplices,0,1,1,4)

#print(left_matrix, " ", right_matrix)


H = SimplexSpline.make_global_H_matrix(vertices,simplices,connected_simplices,continuity_order = 1,degree_polynomial = 4)
print(H)
"""

#Example data
X = np.array([[0.2,0.8],
                  [0.4,0.2],
                  [0.8,0.3],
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

X = generate_random_points_in_square(N = N_sample_points,center=[0.5,0.5],length = L)
Y = 4 * X[:,0]  +5 + 0.1 * np.random.normal(size= N_sample_points)
print(vertices)
print(simplices)


B_spline , covariance, training_variance = SimplexSpline.Make_B_spline(X,Y,
                                                         vertices,simplices,adjacent_simplices,
                                                         continuity_order, simplex_poly_degree, 
                                                         method = 2)

y_predict = B_spline(X)
print(np.diag(covariance))
#print()
#print(B_spline.B)
#print()
#print(B_spline.H)
#print()
#print(B_spline.M)
#print()
print(f'coefficients:' )
print(B_spline.coefficients)
xx = np.meshgrid()

# --- B_spline.B ---
rows_B, cols_B = B_spline.B.shape
aspect_B = cols_B / rows_B 

plt.figure(5)
plt.imshow(B_spline.B, aspect=aspect_B, origin='upper', cmap='viridis')
plt.title("B_spline.B")
plt.colorbar()

# --- B_spline.H ---
rows_H, cols_H = B_spline.H.shape
aspect_H = cols_H / rows_H

plt.figure(6)
plt.imshow(B_spline.H, aspect=aspect_H, origin='upper', cmap='viridis')
plt.title("B_spline.H")
plt.colorbar()



B_coefficient_locations, B_names = SimplexPoly.location_B_coefficients(vertices,simplices,simplex_poly_degree)
B_coefficient_locations = np.reshape( B_coefficient_locations, (len(B_names),B_coefficient_locations.shape[-1] ))
plotter.plot_3d_surface_with_point(X[:,0],X[:,1],Y,title = 'true' ,fignum=0)
ax = plotter.plot_3d_surface_with_point(X[:,0],X[:,1],y_predict,title = 'estimated', fignum=1)
plotter.plot_3d_surface_with_point(X[:,0],X[:,1],y_predict - Y,title = 'error', fignum=2)
plotter.plot_3d_scatter(B_coefficient_locations[:,0],B_coefficient_locations[:,1],B_spline.coefficients.flatten("c"), ax= ax,point_labels=B_names)

ax2 = plotter.plot_simplices(vertices,simplices)

I_map ,_ = SimplexSpline.tsearchn(X,vertices,simplices)
ax = plotter.plot_simplices(vertices, simplices)
plotter.overlay_scatter(ax2,X, labels= I_map)
plt.show()

