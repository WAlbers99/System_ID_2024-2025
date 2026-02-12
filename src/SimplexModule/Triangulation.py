from src.SimplexModule.SimplexClass import Simplex
from src.SimplexModule.Vertex import Vertex
from typing import List
import numpy as np
import scipy.linalg as spla

class Triangulation():
    
    def __init__(self, simplices: List[Simplex]):
        
        self.simplices = self._validate_simplices(simplices)
        self.vertices = self._vertices()
    
   
    # validation functions
    def _validate_simplices(self, simplices: List[Simplex]) -> List[Simplex]:
        
        # sort simplics by id
        sorted_simplics = sorted(simplices, key = lambda simplex: simplex.id)
        
        # get all unique simplex id's
        simplex_ids = set([simplex.id for simplex in sorted_simplics])
        
        # raise error if the triangulation consists of simplics which have the same id
        if len(simplices) != len(simplex_ids):
            raise ValueError(f"Multiple simplices with same id")
        
        return sorted_simplics
    
     
    def _vertices(self)-> dict:
        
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
        return len(self.simplices)   
    
    @property
    def simplex_ids(self):
        return [simplex.id for simplex in self.simplices]
    
    # utility functions
    
    def get_simplex(self, id: int) -> Simplex:
        
        
        correct_simplex_index = [simplex.id for simplex in self.simplices if simplex.id == id]
        
        if len(correct_simplex_index) == 0:
            raise LookupError(f"Vertex with index {id} is not in this simplex")
        if len(correct_simplex_index) >1:
            raise LookupError(f"{len(correct_simplex_index)} simplices with index {id} is in this triangulation")
        
        return self.simplices[correct_simplex_index[0]]

   
        
    
    def find_connected_simplices(self) -> List[List[int]]:
        """find the connected simplices and return a list with the pair of ids

        Returns:
            List[List[int]]: _description_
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
    
    def find_shared_vertices(self,simplex1_id: int, simplex2_id: int) -> List[Vertex]:
        # this function assumes that there are are is an 
        simplex1 = self.get_simplex(simplex1_id)
        simplex2 = self.get_simplex(simplex2_id)
        
        edge_vertices_mask = simplex2.vertex_is_in(simplex1.vertex_ids)
        
        edge_vertices = simplex1.vertex_ids[edge_vertices_mask]
        
        return simplex1.get_vertices(list(edge_vertices))
    
    
    def find_out_of_edge_vertices(self,simplex1_id: int, simplex2_id: int) -> List[Vertex]:
        
        simplex1 = self.get_simplex(simplex1_id)
        simplex2 = self.get_simplex(simplex2_id)
        
        edge_vertices_mask_1 = simplex2.vertex_is_in(simplex1.vertex_ids)
        edge_vertices_mask_2 = simplex1.vertex_is_in(simplex2.vertex_ids)

        out_of_edge_1 = simplex1.get_vertex(simplex1.vertex_ids[~edge_vertices_mask_1])
        out_of_edge_2 = simplex2.get_vertex(simplex2.vertex_ids[~edge_vertices_mask_2])

        return [out_of_edge_1, out_of_edge_2]
        

