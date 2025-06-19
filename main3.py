from src.Simplex import SimplexGrid, SimplexPoly, SimplexSpline
from src import Plotter,Loader , DataProccesser

import numpy as np
from matplotlib import pyplot as plt


def rmse(x:np.ndarray,y:np.ndarray):
        return np.sqrt(np.mean( (x-y)* (x-y)))
    
    
if __name__ == "__main__":
    #parameters
    ignore_time= 3 #ignore some time at start cuz IEKF hasn't converged
    training_percentage = 0.6
    sampling_frequency = 100
    Nx = 2
    Ny = 2
    polynomial_degree = 4
    
    
    #initialize utility classes    
    processor = DataProccesser('results2')
    loader = Loader("data")    
    Plot = Plotter()    

    
    #vertices = np.array([[1,0],[-0.18,-0.45],[-0.18,0.45]])
    #process data
    KF_filtered_data = loader.load_KF_Data()
    train_data, validation_data = processor.pre_process(KF_filtered_data, 
                                                        start_index=ignore_time *sampling_frequency, 
                                                        training_percentage=  training_percentage )
    
    special_val_data = loader.load_validation_data()
    #make grid 
    
    #first make standard rectangular grid
    vertices = SimplexGrid.make_grid(mins=[-0.2,-0.2],
                         maxs= [0.75,0.2],
                         N_intervals= [Nx,Ny])
    simplices = SimplexGrid.triangulate_grid(Nx,Ny)
    
    B_coefficient_locations, B_names = SimplexPoly.location_B_coefficients(vertices,simplices,polynomial_degree)
    
    
    #remove simplices which have no data in both datasets.
    I_map1, _ = SimplexSpline.tsearchn(KF_filtered_data.iloc[:,1:3].to_numpy(),vertices,simplices)
    I_map2, _ = SimplexSpline.tsearchn(special_val_data.iloc[:,1:3].to_numpy(),vertices,simplices)
    simplices_with_no_data = np.setdiff1d(np.arange(simplices.shape[0]), np.concatenate((I_map1,I_map2),axis = 0))
    simplices = np.delete(simplices,simplices_with_no_data,axis=0)
    ax = Plot.plot_simplices(vertices,simplices,show_vertices=True)
    
    #Plot.overlay_scatter(ax,special_val_data.iloc[:,1:3].to_numpy())
    Plot.overlay_multi_indices(ax,B_coefficient_locations,len(simplices),B_names)
    plt.show()