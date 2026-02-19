import time
from src.SimplexModule.grid import *
from src import Plotter
from src.SimplexModule import Solver, Vertex, Simplex, Triangulation, Spline
from src.Validation import SplineValidation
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
continuity_order = 2
simplex_poly_degree = 5
L = 4
Nx= 3
Ny= 3
N_sample_points = 1000

# make grid 
# vertices = make_grid_origin(Lx= L,
#                      Ly = L,
#                      Nx = Nx,
#                      Ny = Ny)
# simplices = triangulate_grid(Nx,Ny)

vertices = make_grid_type_ii(mins= [0,0],maxs= [L,L], N_intervals= [Nx,Ny] )

vert = np.array([Vertex(vertex,i) for i,vertex in enumerate(vertices)])
simplices =triangulate_grid_center(Nx, Ny, vertices)

simps = [Simplex(vert[simplex],i,simplex_poly_degree) for i,simplex in enumerate(simplices)]

tri = Triangulation(simps)

spline = Spline(tri, simplex_poly_degree, continuity_order)







# assert(0)

simplices =triangulate_grid_type_ii(Nx, Ny)

X = generate_random_points_in_square(N = N_sample_points,center=[0.5 * L,0.5 * L],length = L)
Y = 4 * (X[:,0] **2 +  X[:,1 ] **2) * np.sin(4*X[:,0]) + 0.1 * np.random.normal(size= N_sample_points)


spline.make_estimator(X, Y, Solver.nullspace_solver)

derivs = spline.directional_derivative(X[:3], np.array([[1,0],[1,0],[1,0]]), 1)

print(derivs)

tol = 1e-3

succesfull, errors, testpoints = SplineValidation.verify_continuity_all_edges(spline, continuity_order,dx = 1e-6, tol= tol)

print(f"continuity check succesfull: {succesfull}" )
print(f"Max smape: {errors.max():.2e}")
for error, point in zip(errors, testpoints):
    
    
    if (error > tol).any():
        print(f'Error at point {point}: {error}')



y_predict = spline.eval(X)

print('validation')
# succeded, smape, points = SplineValidation.verify_continuity_all_edges(B_spline,
#                                                                        vertices, simplices, 
#                                                                        continuity_order, 
#                                                                        dx = 1e-4, tol = 1e-2)


# plt.figure(5)
# plt.imshow(spline.B, origin='upper', cmap='viridis')
# plt.title("B_spline.B")
# plt.colorbar()

# plotter.plot_H_matrix(spline.H, xticks=spline.B_coefficient_names, fignum= 6)

plotter.plot_3d_surface_with_point(X[:,0],X[:,1],Y,title = 'true' ,fignum=0)
ax = plotter.plot_3d_surface_with_point(X[:,0],X[:,1],y_predict,title = 'estimated', fignum=1)
plotter.plot_3d_surface_with_point(X[:,0],X[:,1],y_predict - Y,title = 'error', fignum=2)
# plotter.plot_3d_scatter(spline.location_b_coefficients_cartesian[0,:] ,
                        # spline.location_b_coefficients_cartesian[:,1],spline.B_coefficients, 
                        # ax= ax,point_labels=spline.B_coefficient_names)

ax2 = plotter.plot_simplices(vert,spline.tri.simplices)


plt.show()

