from src import Loader , DataProccesser, Plotter
from src.Simplex import SimplexPoly
import matplotlib.pyplot as plt
import numpy as np 
import os 


def rmse(x:np.ndarray,y:np.ndarray):
        return np.sqrt(np.mean( (x-y)* (x-y)))
    
    
if __name__ == "__main__":
    #parameters
    ignore_time= 3 #ignore some time at start cuz IEKF hasn't converged
    training_percentage = 0.5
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
    
    special_val_data = loader.load_validation_data()
    

    
    for order in range(1,10):
        estimator = SimplexPoly.make_estimation_func(train_data.iloc[:,1:3].to_numpy(),train_data.iloc[:,0].to_numpy(),vertices,order)    
    
        y_estimated_training = estimator(train_data.iloc[:,1:3].to_numpy())
        training_rmse = rmse(y_estimated_training,train_data.iloc[:,0].to_numpy())
        training_rmse_percentage = training_rmse / np.abs(np.mean(train_data.iloc[:,0].to_numpy()))*100
        print(f'Model order: {order}, training relative error: {round(training_rmse_percentage,2)}%')
        
                
        y_estimated_validation = estimator(validation_data.iloc[:,1:3].to_numpy())
        validation_rmse = rmse(y_estimated_validation,validation_data.iloc[:,0].to_numpy())
        validation_rmse_percentage = validation_rmse / np.abs(np.mean(validation_data.iloc[:,0].to_numpy()))*100
        print(f'Model order: {order}, validation relative error: {round(validation_rmse_percentage,2)}%')
        
        #TODO: Contains Nan's -> need fixing                
        #y_estimated_validation_special = estimator(special_val_data.iloc[:,1:3].to_numpy())
        #special_validation_rmse = rmse(y_estimated_validation_special,special_val_data.iloc[:,0].to_numpy())
        #validation_rmse_percentage = special_validation_rmse / np.abs(np.mean(special_val_data.iloc[:,0].to_numpy()))*100
        #print(f'Model order: {order}, special validation relative error: {round(validation_rmse_percentage,2)}%')
        
        covariance = SimplexPoly.calculate_covariance(estimator,train_data.iloc[:,1:3].to_numpy(),train_data.iloc[:,0].to_numpy(),vertices,order)
        variances = np.diagonal(covariance)
        
        
        #make plots   
        plt.close("all")
        B_coefficient_locations, B_names = SimplexPoly.location_B_coefficients(vertices,np.array([0,1,2]),order)
        Plot.plot_3d_surface_with_point(validation_data.iloc[:,1],validation_data.iloc[:,2],validation_data.iloc[:,0], fignum=0,
                                        title= "True data",
                                        xlabel= r'$\alpha $',
                                        ylabel= r'$\beta$',
                                        zlabel=r"C_m")
        
        
        Plot.plot_3d_surface_with_point(validation_data.iloc[:,1],validation_data.iloc[:,2],y_estimated_validation, 
                                        title = "Prediction Simplex Polynomial", 
                                        fignum=1,
                                        xlabel= r'$\alpha $',
                                        ylabel= r'$\beta$',
                                        zlabel=r"C_m")
        Plot.plot_3d_surface_with_point(B_coefficient_locations[:,0],B_coefficient_locations[:,1],variances,zlims= [min(variances), max(variances)] ,
                                        title= 'Coefficient Variance Simplex P', 
                                        fignum=2,
                                        xlabel= r'$\alpha $',
                                        ylabel= r'$\beta$',
                                        zlabel=r"$\sigma^2$")
        
        
        
        #store results
        processor.store_parameters(estimator.param_coefficients,covariance,order )
        processor.store_RMSE(training_rmse,np.mean(train_data.iloc[:,0].to_numpy()),order, "training_data")
        processor.store_RMSE(validation_rmse,np.mean(validation_data.iloc[:,0].to_numpy()),order, "own_validation")
        #processor.store_RMSE(special_validation_rmse,np.mean(special_val_data.iloc[:,0].to_numpy()),order, "special_validation")



        storage_path = processor.get_storage_location(order)
        plt.figure(0)
        plt.savefig(os.path.join(storage_path, "trueplot.png"))
                
        plt.figure(1)
        plt.savefig(os.path.join(storage_path, "estimatedplot.png"))
        
        plt.figure(2)
        plt.savefig(os.path.join(storage_path, "varianceplot.png"))
                
    #Plot.plot_single_simplex(KF_filtered_data.iloc[0,1], KF_filtered_data.iloc[0,2],vertices)
    #b_coordinates = SimplexPoly.get_barycentric_coordinates(KF_filtered_data.iloc[:10,1:3],vertices)

    