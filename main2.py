from src import Loader , DataProccesser, Plotter
from src.Simplex import SimplexPoly
from src.validation import rmse, relative_rmse
import matplotlib.pyplot as plt
import numpy as np 
import os 


if __name__ == "__main__":
    #parameters
    ignore_time= 6 #ignore some time at start cuz IEKF hasn't converged
    training_percentage = 0.5
    sampling_frequency = 100
    training_sections = [4,6]
    model_orders = range(1,20)
    # Boolean parameters
    SAVEFIGURES = False
    
    #initialize utility classes    
    processor = DataProccesser('results2')
    loader = Loader("data")    
    Plot = Plotter()    

    
    vertices = np.array([[1,0],[-0.18,-0.45],[-0.18,0.45]])
    #process data
    KF_filtered_data = loader.load_KF_Data()
    train_data, validation_data = processor.pre_process(KF_filtered_data, 
                                                        start_index=ignore_time *sampling_frequency, 
                                                        training_percentage=  training_percentage,
                                                        training_segments= training_sections  )
    
    special_val_data = loader.load_validation_data()
    

    
    for order in model_orders:
        print(f"  \nModel order: {order}")
        estimator = SimplexPoly.make_estimation_func(train_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy(),
                                                     train_data.loc[:,"Cm"].to_numpy(),
                                                     vertices,order)    
        
        # training errors
        y_estimated_training = estimator(train_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())
        training_rmse = rmse(y_estimated_training,train_data.loc[:,"Cm"].to_numpy())
        training_rmse_percentage = relative_rmse (y_estimated_training,train_data.loc[:,"Cm"].to_numpy())*100
        print(f'training rmse: {training_rmse:.5f}, relative rmse: {training_rmse_percentage:.2f})%')
        

        # own validation errors
        y_estimated_validation = estimator(validation_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())
        validation_rmse = rmse(y_estimated_validation,validation_data.loc[:,"Cm"].to_numpy())
        validation_rmse_percentage = relative_rmse(y_estimated_validation , validation_data.loc[:,"Cm"].to_numpy())*100
        print(f'Validation rmse: {validation_rmse:.5f}, relative rmse: {validation_rmse_percentage:.2f}%')
        

        
        # Special validation set errors   
        y_estimated_validation_special = estimator(special_val_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())

        # only compute the indices that are within the simplex
        valid_indices = SimplexPoly.get_datapoints_index_in_simplex(data = special_val_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy(),
                                                                  vertices = vertices)
        special_validation_rmse = rmse(y_estimated_validation_special[valid_indices],special_val_data.loc[:,"Cm"].to_numpy()[valid_indices])
        validation_rmse_percentage = relative_rmse (y_estimated_validation_special[valid_indices] , special_val_data.loc[:,"Cm"].to_numpy()[valid_indices])*100
        print(f'Special Validation rmse: {special_validation_rmse:.5f}, relative rmse: {validation_rmse_percentage:.2f}%')


        
        covariance = SimplexPoly.calculate_covariance(estimator,
                                                      train_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy(),
                                                      train_data.loc[:,"Cm"].to_numpy(),
                                                      vertices,order)
        variances = np.diagonal(covariance)
        
        
        
        #make plots   
        plt.close("all")
        B_coefficient_locations, B_names = SimplexPoly.location_B_coefficients(vertices,np.array([0,1,2]),order)
        Plot.plot_3d_surface_with_point(validation_data.loc[:,"alpha (rad)"],validation_data.loc[:,"beta (rad)"],validation_data.loc[:,"Cm"], fignum=0,
                                        title= "True data",
                                        xlabel= r'$\alpha$',
                                        ylabel= r'$\beta$',
                                        zlabel=r"$C_m$")
        
        
        Plot.plot_3d_surface_with_point(validation_data.loc[:,"alpha (rad)"],validation_data.loc[:,"beta (rad)"],y_estimated_validation, 
                                        title = "Prediction Simplex Polynomial", 
                                        fignum=1,
                                        xlabel= r'$\alpha $',
                                        ylabel= r'$\beta$',
                                       zlabel=r"$C_m$")
        Plot.plot_3d_surface_with_point(B_coefficient_locations[:,0],B_coefficient_locations[:,1],variances,zlims= [min(variances), max(variances)] ,
                                        title= 'Coefficient Variance Simplex P', 
                                        fignum=2,
                                        xlabel= r'$\alpha $',
                                        ylabel= r'$\beta$',
                                        zlabel=r"$\sigma^2$")
        
        
        
        #store results
        processor.store_parameters(estimator.param_coefficients,covariance,order )
        processor.store_RMSE(training_rmse,np.mean(train_data.loc[:,"Cm"].to_numpy()),order, "training_data")
        processor.store_RMSE(validation_rmse,np.mean(validation_data.loc[:,"Cm"].to_numpy()),order, "own_validation")
        processor.store_RMSE(special_validation_rmse,np.mean(special_val_data.loc[:,"Cm"].to_numpy()),order, "special_validation")



        storage_path = processor.get_storage_location(order)

        if SAVEFIGURES:
            plt.figure(0)
            plt.savefig(os.path.join(storage_path, "trueplot.png"))
                    
            plt.figure(1)
            plt.savefig(os.path.join(storage_path, "estimatedplot.png"))

            plt.figure(2)
            plt.savefig(os.path.join(storage_path, "varianceplot.png"))
                
    ax1 = Plot.plot_simplices(vertices,[[0,1,2]], annotate= False,vertices_color='r')
    #b_coordinates = SimplexPoly.get_barycentric_coordinates(KF_filtered_data.iloc[:10,1:3],vertices)
    Plot.overlay_scatter(ax1,train_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())
    # Plot.overlay_scatter(ax1,validation_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())

    ax1.set_xlabel(r"$\alpha$ [rad]")
    ax1.set_ylabel(r"$\beta$ [rad]")
    ax1.set_title(f"Training set overlayed on the simplex ")
    # ax1.set_title(f"Validation data overlayed on the simplex ")




    # make model order vs rmse plot
    rmse_list = []
    for model_order in model_orders:
        _,_, rmse_own_val, rmse_spec_val, training_error = processor.load_results("results2", model_order )
        rmse_list.append([model_order,rmse_own_val[0],rmse_spec_val[0], training_error[0]])
    
    
    model_orders = [result[0] for result in rmse_list]
    rmse_own_val = [result[1] for result in rmse_list]
    rmse_spec_val= [result[2] for result in rmse_list]
    training_error= [result[3] for result in rmse_list]
    
    fig, ax = plt.subplots(1,1)
    ax.plot(model_orders,rmse_own_val, label = 'Validation set')        
    ax.plot(model_orders,rmse_spec_val, label = 'Special Validation set')
    ax.plot(model_orders,training_error, label = 'Training set')
    ax.set_xlabel( 'Model order')
    ax.set_ylabel('RMSE')
    plt.ylim([0,0.03])
    ax = Plot.xlims(ax, model_orders)
    ax.set_xticks(model_orders)
    Plot.add_grid(ax)
    plt.legend()
    plt.tight_layout()

    plt.show()