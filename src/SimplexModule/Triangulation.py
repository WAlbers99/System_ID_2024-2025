from src.SimplexModule.SimplexClass import Simplex
from src.SimplexModule.Vertex import Vertex
from typing import List
import numpy as np

class Triangulation():
    
    def __init__(self, simplices: List[Simplex]):
        """
        Initialize a Triangulation object with a list of simplices.
        
        Parameters
        ----------
        simplices : List[Simplex]
            List of Simplex objects to form the triangulation.
        
        Raises
        ------
        ValueError
            If multiple simplices have the same ID.
        """
        self.simplices = self._validate_simplices(simplices)
        self.vertices = self._vertices()
    
   
    # validation functions
    def _validate_simplices(self, simplices: List[Simplex]) -> List[Simplex]:
        """
        Validate and sort simplices by ID.
        
        Parameters
        ----------
        simplices : List[Simplex]
            List of Simplex objects to validate.
        
        Returns
        -------
        List[Simplex]
            Sorted list of simplices by ID.
        
        Raises
        ------
        ValueError
            If multiple simplices share the same ID.
        """
        # sort simplics by id
        sorted_simplics = sorted(simplices, key = lambda simplex: simplex.id)
        
        # get all unique simplex id's
        simplex_ids = set([simplex.id for simplex in sorted_simplics])
        
        # raise error if the triangulation consists of simplics which have the same id
        if len(simplices) != len(simplex_ids):
            raise ValueError(f"Multiple simplices with same id")
        
        return sorted_simplics
    
     
    def _vertices(self) -> list:
        """
        Extract all unique vertices from the simplices.
        
        Returns
        -------
        list
            List of unique Vertex objects from all simplices.
        """
        vertices = []
        vertex_ids = []
        for simplex in self.simplices:
            
            for vertex in list(simplex.vertices):
                if vertex.id not in vertex_ids:
                    vertices.append(vertex)
                    vertex_ids.append(vertex_ids)
        
        return vertices
            
        
    
    # properties
    @property
    def n_simplices(self):
        """
        Get the number of simplices in the triangulation.
        
        Returns
        -------
        int
            Number of simplices.
        """
        return len(self.simplices)   
    
    @property
    def simplex_ids(self):
        """
        Get the IDs of all simplices in the triangulation.
        
        Returns
        -------
        list
            List of simplex IDs.
        """
        return [simplex.id for simplex in self.simplices]
    
    # utility functions
    
    def get_simplex(self, id: int) -> Simplex:
        """
        Retrieve a simplex by its ID.
        
        Parameters
        ----------
        id : int
            The ID of the simplex to retrieve.
        
        Returns
        -------
        Simplex
            The simplex with the specified ID.
        
        Raises
        ------
        LookupError
            If no simplex with the given ID exists or if multiple simplices share the same ID.
        """
        correct_simplex_index = [simplex.id for simplex in self.simplices if simplex.id == id]
        
        if len(correct_simplex_index) == 0:
            raise LookupError(f"Vertex with index {id} is not in this simplex")
        if len(correct_simplex_index) >1:
            raise LookupError(f"{len(correct_simplex_index)} simplices with index {id} is in this triangulation")
        
        return self.simplices[correct_simplex_index[0]]
 
    def find_connected_simplices(self) -> List[List[int]]:
        """
        Find all pairs of adjacent simplices that share an edge.
        
        Returns
        -------
        List[List[int]]
            List of simplex ID pairs that are connected (share an edge of proper dimension).
        """
        simplex_connections = []
        
        simplex_ids = self.simplex_ids
        n_vertex_edge = self.simplices[0].n_vertices
        
        # loop over all possible combinations, dont do it for the last simplex as it is ran before
        for simplex_id1 in simplex_ids[:-1]:
            for simplex_id2 in simplex_ids[simplex_id1 +1:]:
                
                # find the shared edge vertices and add them if they are the correct dimension
                edge = self.find_shared_vertices(simplex_id1, simplex_id2)
                if len(edge) == n_vertex_edge - 1:
                    simplex_connections.append([simplex_id1, simplex_id2])
                
        return simplex_connections
    
    def find_shared_vertices(self, simplex1_id: int, simplex2_id: int) -> List[Vertex]:
        """
        Find vertices shared by two simplices. ASSUMES THAT THERE IS AN EDGE
        
        Parameters
        ----------
        simplex1_id : int
            ID of the first simplex.
        simplex2_id : int
            ID of the second simplex.
        
        Returns
        -------
        List[Vertex]
            List of Vertex objects shared between the two simplices.
        """
        simplex1 = self.get_simplex(simplex1_id)
        simplex2 = self.get_simplex(simplex2_id)
        
        edge_vertices_mask = simplex2.vertex_is_in(simplex1.vertex_ids)
        
        edge_vertices = simplex1.vertex_ids[edge_vertices_mask]
        
        return simplex1.get_vertices(list(edge_vertices))
    
    
    def find_out_of_edge_vertices(self, simplex1_id: int, simplex2_id: int) -> List[Vertex]:
        """
        Find vertices not shared by two simplices (vertices out of the edge).
        
        Parameters
        ----------
        simplex1_id : int
            ID of the first simplex.
        simplex2_id : int
            ID of the second simplex.
        
        Returns
        -------
        List[Vertex]
            List containing two Vertex objects: one from each simplex that is not on the shared edge.
        """
        simplex1 = self.get_simplex(simplex1_id)
        simplex2 = self.get_simplex(simplex2_id)
        
        edge_vertices_mask_1 = simplex2.vertex_is_in(simplex1.vertex_ids)
        edge_vertices_mask_2 = simplex1.vertex_is_in(simplex2.vertex_ids)

        out_of_edge_1 = simplex1.get_vertex(simplex1.vertex_ids[~edge_vertices_mask_1])
        out_of_edge_2 = simplex2.get_vertex(simplex2.vertex_ids[~edge_vertices_mask_2])

        return [out_of_edge_1, out_of_edge_2]
        

