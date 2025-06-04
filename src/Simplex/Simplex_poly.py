import numpy as np
from scipy.spatial import tsearch, Delaunay
from itertools import product


class SimplexPoly:
    
    def get_barycentric_coordinates(data:np.ndarray,vertices:np.ndarray)-> np.ndarray:
        """_summary_
        get barycentric coordinates wrt to the simplex specified by vertices for the data

        Args:
            data (np.ndarray): data in cartesian coordinates
            vertices (np.ndarray): vertices in cartestian coordinates
        
        Returns:
            np.ndarray: _description_
        """
        #checking that dimensions are correct 
        n_datapoints , n_dim = np.shape(data)
        n_vertices, ndim = np.shape(vertices)
        
        if n_dim !=ndim: raise ValueError(f"dimensions of data and the vertices are not compatible {n_dim, ndim}")
        if n_vertices != ndim +1: raise ValueError(f'number of vertices does not match the dimension of the data')

        #fill At matrix using slide 39 
        At_inv = np.ones((n_vertices,n_vertices))
        At_inv[1:,:] = vertices.T
        
        #make the datamatrix
        data_m = np.ones((n_vertices,n_datapoints))
        data_m[1:,:] = data.T
        
        return np.linalg.inv(At_inv) @ data_m
    
    def get_kappas(dim: int, degree:int):
     """
     Generate all non-negative integer tuples of length `dim`
     whose elements sum to `degree`, sorted in descending lexicographic order.
     """
     # All combinations in [0, degree]^dim
     candidates = [p for p in product(range(degree + 1), repeat=dim) if sum(p) == degree]

     # Sort them in descending lexicographic order
     sorted_tuples = sorted(candidates, reverse=True)

     return np.array(sorted_tuples)
        
    
    def get_datapoints_index_in_simplex(data:np.ndarray,vertices:np.ndarray)-> np.ndarray:
        """ Function that checks whether the points in a cartesian coordinates system are within the simplex vertices

        Args:
            data (np.ndarray): data in cartesian coordinates
            vertices (np.ndarray): vertices in cartestian coordinates


        Returns:
            _type_: list of indices based on (data) which are within the simplex 
        """
        
        #checking that dimensions are correct 
        n_datapoints , n_dim = np.shape(data)
        n_vertices, ndim = np.shape(vertices)
        
        if n_dim !=ndim: raise ValueError(f"dimensions of data and the vertices are not compatible {n_dim, ndim}")
        if n_vertices != ndim +1: raise ValueError(f'number of vertices does not match the dimension of the vertice')
        
        #use tsearch
        tri = Delaunay(vertices)
        s = tsearch(tri,data)
        
        return np.argwhere([s ==0])[:,1]
    
        
        

if __name__ == "__main__":
    
    
    vertices = np.array([[1,2],[0,0],[2,0]])
    data = np.array([[1,1],[1.5,0.1],[0,2],[1,0.6],[0,2]])
    
    bary_unchecked = SimplexPoly.get_barycentric_coordinates(data,vertices)
    
    index_in_simplex = SimplexPoly.get_datapoints_index_in_simplex(data,vertices)
    bary_checked = SimplexPoly.get_barycentric_coordinates(data[index_in_simplex,:],vertices)
    
    print( SimplexPoly.get_barycentric_coordinates(vertices,vertices))
    

    
    