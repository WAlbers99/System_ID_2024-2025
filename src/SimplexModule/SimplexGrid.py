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
    
    # Example usage
    Lx, Ly = 4.0, 3.0
    Nx, Ny = 1, 1

    vertices = make_grid_origin(Lx, Ly, Nx, Ny)
    print("Vertices:\n", vertices)

    simplices = triangulate_grid(Nx, Ny)
    print("Simplices:\n", simplices)

    adjacent_simplices = find_adjacent_simplices(simplices)
    print("Adjacent Simplices:\n", adjacent_simplices)

    # Example of finding shared edge between two simplices
    simplex1_idx = simplices[0]
    simplex2_idx = simplices[1]
    shared_edge = find_simplex_edge(simplex1_idx, simplex2_idx)
    print("Shared edge between simplex 0 and 1:", shared_edge)
    
    
    f = lambda x: x[:,0]**2 + x[:,1]**2
    
    
    
    dx = 1e-1
    tol = 1e-3
    
    # get the shared edge vertices
    shared_vertices = vertices[list(shared_edge)]

    # find the line through the shared edge and the line in normal direction
    theta = np.linalg.lstsq(np.column_stack([np.ones(shared_vertices.shape[0]), shared_vertices[:,0]]),shared_vertices[:,1],rcond=None)[0]    
    normal_direction_boundary = np.array([-theta[1],1])
    normal_direction_boundary = normal_direction_boundary/np.linalg.norm(normal_direction_boundary)
    
    # get a random point on the boundary
    x = np.random.uniform(*shared_vertices[:,0])
    y = theta[0] + theta[1]*x
    boundary_point = np.array([x,y])
    
    N_points_eval = 3
    left_eval_points =  np.array([boundary_point - i * dx * normal_direction_boundary for i in range(1,N_points_eval+1)])
    right_eval_points = np.array([boundary_point + i * dx * normal_direction_boundary for i in range(1,N_points_eval+1)])
    
    left_point =  boundary_point + dx*normal_direction_boundary
    right_point = boundary_point - dx*normal_direction_boundary
    
    f_left = f(left_eval_points)
    f_right = f(right_eval_points)
    
    
    def first_order_derivative(y1, y2, y3, dx):
        return (3* y1 - 4 * y2 + y3) / (2 * dx)
    
    def second_order_derivative(y1, y2, y3, dx):
        return (y1 - 2 * y2 + y3) / (dx ** 2)
    
    
    fprime_left = first_order_derivative(f_left[0], f_left[1], f_left[2], dx)
    fprime_right = first_order_derivative(f_right[0], f_right[1], f_right[2], dx)
    fprime2_left = second_order_derivative(f_left[0], f_left[1], f_left[2], dx)
    fprime2_right = second_order_derivative(f_right[0], f_right[1], f_right[2], dx)
    
    print("First derivative left:", fprime_left)
    print("First derivative right:", fprime_right)
    print("Second derivative left:", fprime2_left)
    print("Second derivative right:", fprime2_right)