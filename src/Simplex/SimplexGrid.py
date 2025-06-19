from itertools import combinations
import numpy as np

def make_grid_origin(Lx, Ly, Nx, Ny):
    """
    Generate a 2D grid of vertices over a rectangle of size Lx x Ly.

    Parameters:
    - Lx (float): total length in x-direction
    - Ly (float): total length in y-direction
    - Nx (int): number of intervals in x-direction
    - Ny (int): number of intervals in y-direction

    Returns:
    - vertices (ndarray): shape ((Nx+1)*(Ny+1), 2), each row is (x, y)
    """
    dx = Lx / Nx
    dy = Ly / Ny

    x = np.linspace(0, Lx, Nx + 1)
    y = np.linspace(0, Ly, Ny + 1)
    xx, yy = np.meshgrid(x, y)  # shape: (Ny+1, Nx+1)

    vertices = np.column_stack((xx.ravel(), yy.ravel()))
    return vertices

def make_grid(mins:list, maxs:list, N_intervals:list):
    """
    Generate a 2D grid of vertices over a rectangle of size Lx x Ly.

    Parameters:
    - mins (list):[xmin, ymin]
    - maxs (list):[xmax, ymax]
    - N_intervals (list): [Nx, Ny]

    Returns:
    - vertices (ndarray): shape ((Nx+1)*(Ny+1), 2), each row is (x, y)
    """

    x = np.linspace(mins[0], maxs[0], N_intervals[0] + 1)
    y = np.linspace(mins[1], maxs[1], N_intervals[1] + 1)
    xx, yy = np.meshgrid(x, y)  # shape: (Ny+1, Nx+1)

    vertices = np.column_stack((xx.ravel(), yy.ravel()))
    return vertices

def triangulate_grid(Nx, Ny):
    """
    Generate triangle indices for a structured 2D grid.

    Parameters:
    - Nx (int): number of intervals in x-direction
    - Ny (int): number of intervals in y-direction

    Returns:
    - triangles (ndarray): shape (2 * Nx * Ny, 3), each row is (i1, i2, i3)
                           representing vertex indices from the flattened grid
    """
    triangles = []

    for j in range(Ny):
        for i in range(Nx):
            # Index of bottom-left vertex in the (i,j) cell
            v0 = j * (Nx + 1) + i
            v1 = v0 + 1
            v2 = v0 + (Nx + 1)
            v3 = v2 + 1

            #Need to order the simplices with ascending vertices
            # First triangle (v0, v1, v2)
            triangles.append([v0, v2, v3])
            # Second triangle (v1,v2 ,v3)
            triangles.append([v0,v1,v3])

    return np.array(triangles)

def find_adjacent_simplices(simplices):
    #TODO: relatively slow function so if needed speed up
    """
    Find indices of rows (simplices) in the input array that share exactly m-1 entries.
    
    Parameters:
        arr (np.ndarray): An (N x m) array where each row is a simplex.
        
    Returns:
        List of tuples: Each tuple contains a pair of indices of adjacent simplices.
    """
    N, m = simplices.shape
    # Convert each simplex row to a set for easy comparison
    simplex_sets = [set(row) for row in simplices]
    
    adjacent_pairs = []
    for i, j in combinations(range(N), 2):
        # Check if simplices share exactly m-1 vertices
        if len(simplex_sets[i].intersection(simplex_sets[j])) == m - 1:
            adjacent_pairs.append((i, j))
    
    return np.array(adjacent_pairs)



