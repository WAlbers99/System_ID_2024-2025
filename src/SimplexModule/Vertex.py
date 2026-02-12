import numpy as np
from numpy.typing import NDArray

class Vertex:
    def __init__(self, coordinates:NDArray, vertex_index: int):
        
        if not isinstance(coordinates, np.ndarray):
            coordinates = np.array(coordinates)
        
        self.coordinates = coordinates
        self.id = vertex_index
    
    def __repr__(self):
        return f"Vertex {self.id}"
    
    def midpoint(self, other_point: "Vertex") -> NDArray:
        if not isinstance(other_point, Vertex):
            raise TypeError("other must be a Vertex")
        return (self.coordinates + other_point.coordinates) *0.5