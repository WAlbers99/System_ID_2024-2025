from src import Loader , DataProccesser, IEKF, NLSystem, Plotter, LSE, SimplexPoly
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np 

if __name__ == "__main__":
    #parameters
    ignore_time= 3 #ignore some time at start cuz IEKF hasn't converged
    training_percentage = 0.8
    sampling_frequency = 100
    
    
    #initialize utility classes    
    processor = DataProccesser('results2')
    loader = Loader("data")    
    Plot = Plotter()    

    
    vertices = np.array([[1,0],[-0.18,-0.45],[-0.18,0.45]])
    #process data
    KF_filtered_data = loader.load_KF_Data()
    train_data, validation_data = processor.pre_process(KF_filtered_data, 
                                                        start_index=ignore_time *sampling_frequency, 
                                                        training_percentage=  training_percentage )
    

    #Plot.plot_single_simplex(KF_filtered_data.iloc[0,1], KF_filtered_data.iloc[0,2],vertices)
    #b_coordinates = SimplexPoly.get_barycentric_coordinates(KF_filtered_data.iloc[:10,1:3],vertices)

    