import numpy as np
from numpy.typing import NDArray

class Vertex:
    def __init__(self, coordinates:NDArray, vertex_index: int):
        
        if type(coordinates) != np.ndarray:
            coordinates = np.array(coordinates)
        
        self.coordinates = coordinates
        self.id = vertex_index
    
    def __repr__(self):
        return f"Vertex {self.id}"