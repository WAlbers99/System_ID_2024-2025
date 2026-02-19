import numpy as np

# functions that are used to generate the grid
def make_grid_adapted(mins:list, maxs:list, N_intervals:list):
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

    if N_intervals[0] > 1 and N_intervals[1] > 1:
        
        xx[-1,-1] = 0.72
        xx[0,-1] = 0.72
        
        yy[-1,-1] = 0.12
        yy[0,-1] = -0.12
    
    vertices = np.column_stack((xx.ravel(), yy.ravel()))
    return vertices

def make_dense_grid_plotting(xlims:list, ylims:list, N_intervals:list):
    x = np.linspace(xlims[0], xlims[1], N_intervals[0] + 1)
    y = np.linspace(ylims[0], ylims[1], N_intervals[1] + 1)
    xx, yy = np.meshgrid(x, y)  # shape: (Ny+1, Nx+1)
    return np.column_stack([xx.flatten(), yy.flatten()])

def triangulate_grid_center(Nx, Ny, vertices):
    simplices = []

    
    for j in range(Ny):
        for i in range(Nx):
            # Index of bottom-left vertex in the (i,j) cell
            v0 = j * (Nx + 1) + i
            v1 = v0 + 1
            v2 = v0 + (Nx + 1)
            v3 = v2 + 1

            #Need to order the simplices with ascending vertices
            # make sure that the triangles are pointing towards the center.
            if vertices[v3][0] > 0.4 and vertices[v1][1] < 0:
                simplices.append([v0,v1,v2])
                simplices.append([v1,v2,v3])
                
                
            elif vertices[v2][0] < 0 and vertices[v2][1] > 0:
                simplices.append([v0,v1,v2])
                simplices.append([v1,v2,v3])
            else:
                # First triangle (v0, v1, v2)
                simplices.append([v0, v2, v3])
                # Second triangle (v1,v2 ,v3)
                simplices.append([v0,v1,v3])
    return simplices
    


# grid functions that where used for testing multiple purposes 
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
    x = np.linspace(0, Lx, Nx + 1)
    y = np.linspace(0, Ly, Ny + 1)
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



def find_simplex_edge(simplex1_idx:np.ndarray, simplex2_idx:np.ndarray) -> tuple:
    """
    Find the edge (pair of vertex indices) shared between two simplices.

    Parameters:
    - vertices (ndarray): Array of vertex coordinates form ().
    - simplex1_idx (int): Index of the first simplex.
    - simplex2_idx (int): Index of the second simplex.

    Returns:
    - edge (tuple): A tuple of two vertex indices that form the shared edge.
    """
    # Get the vertex indices for both simplices
    simplex1_vertices = set(simplex1_idx)
    simplex2_vertices = set(simplex2_idx)

    # Find the common vertices
    common_vertices = tuple(simplex1_vertices.intersection(simplex2_vertices))

    if len(common_vertices) != len(simplex1_idx) - 1:
        raise ValueError("The provided simplices do not share exactly one edge.")

    return common_vertices

def make_grid_type_ii(mins: list, maxs: list, N_intervals: list):
    """
    Generate vertices for a Type II 2D grid (corners + cell centers).
    """
    Nx, Ny = N_intervals
    
    # 1. Generate standard corner vertices
    x = np.linspace(mins[0], maxs[0], Nx + 1)
    y = np.linspace(mins[1], maxs[1], Ny + 1)
    xx, yy = np.meshgrid(x, y)
    corners = np.column_stack((xx.ravel(), yy.ravel()))
    
    # 2. Generate center vertices for each cell
    x_centers = (x[:-1] + x[1:]) / 2
    y_centers = (y[:-1] + y[1:]) / 2
    c_xx, c_yy = np.meshgrid(x_centers, y_centers)
    centers = np.column_stack((c_xx.ravel(), c_yy.ravel()))
    
    # Combined vertex list: Corners first, then Centers
    vertices = np.vstack((corners, centers))
    return vertices

def triangulate_grid_type_ii(Nx, Ny):
    """
    Generate 4 triangle indices for every cell in a Type II grid.
    """
    triangles = []
    
    # Total number of corner vertices
    N_corners = (Nx + 1) * (Ny + 1)
    
    for j in range(Ny):
        for i in range(Nx):
            # 1. Identify indices of the 4 corners of the current cell
            v0 = j * (Nx + 1) + i      # Bottom-left
            v1 = v0 + 1                # Bottom-right
            v2 = v0 + (Nx + 1)         # Top-left
            v3 = v2 + 1                # Top-right
            
            # 2. Identify the index of the center vertex for this cell
            # It resides in the second part of the vertex array
            vc = N_corners + (j * Nx + i)
            
            # 3. Create 4 triangles connecting corners to the center
            # Note: Simplices should ideally be sorted by index [5, 6]
            triangles.append(sorted([v0, v1, vc])) # Bottom triangle
            triangles.append(sorted([v1, v3, vc])) # Right triangle
            triangles.append(sorted([v3, v2, vc])) # Top triangle
            triangles.append(sorted([v2, v0, vc])) # Left triangle

    return np.array(triangles)



if __name__ == "__main__":
    make_dense_grid_plotting([-0.2,0.8],[-0.2,0.2], [100,100])
    pass