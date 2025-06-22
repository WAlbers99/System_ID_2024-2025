from src.Simplex import SimplexGrid, SimplexPoly, SimplexSpline
from src import Plotter,Loader , DataProccesser, Validation
import numpy as np
from matplotlib import pyplot as plt
from typing import Tuple
import os


def make_combinations_of_settings(Nxs: list[int], Nys: list[int], polynomial_orders: list[int], continuity_order: list[int]):
        setting = []
        for Nx, Ny in zip(Nxs,Nys):
            for poly_order in polynomial_orders:
                    for cont_order in continuity_order:
                            if cont_order >= poly_order: continue
                            setting.append([(Nx,Ny),poly_order,cont_order])
        return setting
                            
    
    
if __name__ == "__main__":
        #parameters
        ignore_time= 3 #ignore some time at start cuz IEKF hasn't converged
        training_percentage = 0.6
        Nxs = [1,2,2,3,3]
        Nys = [1,1,2,2,3]
        polynomial_degrees = [1,2,3,4,5,6,7,8,9,10]
        continuity_orders = [0,1,2,3]
        
        all_combinations = False
        show_plots = False
        store_plots = False
        store_numerical_results = True
        
        #constants
        sampling_frequency = 100
        rad2deg = np.degrees(1)
        
        #initialize utility classes    
        processor = DataProccesser('results3')
        loader = Loader("data")    
        Plot = Plotter()        

        #process data
        KF_filtered_data = loader.load_KF_Data()
        train_data, validation_data = processor.pre_process(KF_filtered_data, 
                                                            start_index=ignore_time *sampling_frequency, 
                                                            training_percentage=  training_percentage )
        special_val_data = loader.load_validation_data()

        
        #Iterate over all wanted parameters and store the results 
        fitting_parameters = make_combinations_of_settings(Nxs,Nys,polynomial_degrees,continuity_orders)
        for ((Nx,Ny), polynomial_degree, continuity_order) in fitting_parameters:
                print(f'Performing aerodynamical model identification for Nx: {Nx}, Ny: {Ny}, polynomial degree {polynomial_degree}, continuity order {continuity_order}')
                results_location = os.path.join('results3',f'Nx_{Nx}-Ny_{Ny}')
                processor = DataProccesser(results_location)
                
                #first make standard rectangular grid
                vertices = SimplexGrid.make_grid(mins=[-0.2,-0.2],
                                     maxs= [0.75,0.2],
                                     N_intervals= [Nx,Ny])
                simplices = SimplexGrid.triangulate_grid(Nx,Ny)

                #remove simplices which have no data in both datasets.
                I_map1, _ = SimplexSpline.tsearchn(KF_filtered_data.iloc[:,1:3].to_numpy(),vertices,simplices)
                I_map2, _ = SimplexSpline.tsearchn(special_val_data.iloc[:,1:3].to_numpy(),vertices,simplices)
                simplices_with_no_data = np.setdiff1d(np.arange(simplices.shape[0]), np.concatenate((I_map1,I_map2),axis = 0))
                simplices = np.delete(simplices,simplices_with_no_data,axis=0)



                simplex_connections = SimplexGrid.find_adjacent_simplices(simplices)

                estimator, param_covariance, training_variance = SimplexSpline.Make_B_spline(data =train_data.iloc[:,1:3].to_numpy(),
                                        Y = train_data.iloc[:,0].to_numpy(),
                                        vertices = vertices,
                                        simplices = simplices,
                                        connected_simplices = simplex_connections,
                                        continuity_order = continuity_order,
                                        polynomial_degree = polynomial_degree,
                                        method = 2)


                #Calculate RMSE of each dataset
                y_estimated_training = estimator(train_data.iloc[:,1:3].to_numpy())
                training_rmse, training_rmse_percentage,training_data_mean  = Validation.evaluate_residual_error(y_estimated_training,train_data.iloc[:,0].to_numpy())
                #print(f'Model order: {polynomial_degree}, training relative error: {round(training_rmse_percentage,2)}%')

                y_own_validation = estimator(validation_data.iloc[:,1:3].to_numpy())
                validation_rmse, validation_rmse_percentage, own_val_data_mean =Validation.evaluate_residual_error(y_own_validation,validation_data.iloc[:,0].to_numpy())
                #print(f'Model order: {polynomial_degree}, validation relative error: {round(validation_rmse_percentage,2)}%')

                y_special_validation = estimator(special_val_data.iloc[:,1:3].to_numpy())
                special_validation_rmse, special_validation_rmse_percentage, special_val_data_mean =Validation.evaluate_residual_error(y_special_validation,special_val_data.iloc[:,0].to_numpy())
                #print(f'Model order: {polynomial_degree}, validation relative error: {round(special_validation_rmse_percentage,2)}%\n')

                #store numerical results
                if store_numerical_results:

                        processor.store_parameters_spline(estimator.coefficients, estimator.covariance,polynomial_degree, continuity_order)
                        processor.store_RMSE_spline(training_rmse,training_data_mean,polynomial_degree, continuity_order,'training')
                        processor.store_RMSE_spline(validation_rmse,own_val_data_mean,polynomial_degree, continuity_order,"own_validation")
                        processor.store_RMSE_spline(special_validation_rmse,special_val_data_mean,polynomial_degree, continuity_order,'special_validation')

                
                if not show_plots:continue  

                #Plots
                plt.close('all')
                ax = Plot.plot_simplices(vertices,simplices,show_vertices=True, fignum= 0 )
                Plot.overlay_scatter(ax,KF_filtered_data.iloc[:,1:3].to_numpy(),I_map1)


                #make surface plots for the results
                Plot.plot_3d_surface_with_point(train_data.iloc[:,1]*rad2deg,train_data.iloc[:,2]*rad2deg,train_data.iloc[:,0], fignum=2,
                                                title= "True training data",
                                                xlabel= r'$\alpha$ [deg] ',
                                                ylabel= r'$\beta$ [deg] ',
                                                zlabel= r" C_m [-]")
                Plot.plot_3d_surface_with_point(train_data.iloc[:,1]*rad2deg,train_data.iloc[:,2]*rad2deg,y_estimated_training, fignum=3,
                                                title= "Predicted training data",
                                                xlabel= r'$\alpha$ [deg] ',
                                                ylabel= r'$\beta$ [deg] ',
                                                zlabel=r" C_m [-]")
                Plot.plot_3d_surface_with_point(validation_data.iloc[:,1]*rad2deg,validation_data.iloc[:,2]*rad2deg,validation_data.iloc[:,0], fignum=4,
                                                title= "True own validation data",
                                                xlabel= r'$\alpha$ [deg] ',
                                                ylabel= r'$\beta$ [deg] ',
                                                zlabel=r" C_m [-]")
                Plot.plot_3d_surface_with_point(validation_data.iloc[:,1]*rad2deg,validation_data.iloc[:,2]*rad2deg,y_estimated_training, fignum=5,
                                                title= "Estimated own validation data",
                                                xlabel= r'$\alpha$ [deg] ',
                                                ylabel= r'$\beta$ [deg] ',
                                                zlabel=r" C_m [-]")

                #make surface plots for the error
                Plot.plot_3d_surface_with_point(train_data.iloc[:,1]*rad2deg,
                                                train_data.iloc[:,2]*rad2deg,
                                                y_estimated_training-train_data.iloc[:,0], fignum=6,
                                                title= "Error training data",
                                                xlabel= r'$\alpha$ [deg] ',
                                                ylabel= r'$\beta$ [deg] ',
                                                zlabel=r" $\epsilon$ [-]")
                Plot.plot_3d_surface_with_point(special_val_data.iloc[:,1]*rad2deg,
                                                special_val_data.iloc[:,2]*rad2deg,
                                                y_own_validation - validation_data.iloc[:,0], fignum=7,
                                                title= "Error own validation data",
                                                xlabel= r'$\alpha$ [deg] ',
                                                ylabel= r'$\beta$ [deg] ',
                                                zlabel=r" $\epsilon$ [-]")

                #make covariance surface plots 
                B_coefficient_locations, B_names = SimplexPoly.location_B_coefficients(vertices,simplices,polynomial_degree,)
                Plot.plot_3d_surface_with_point(B_coefficient_locations[:,0],B_coefficient_locations[:,1], estimator.variance,fignum=8,
                                                title= f'Variance surface',
                                                xlabel= r'$\alpha$ [deg] ',
                                                ylabel= r'$\beta$ [deg] ',
                                                zlabel=r" Var C_m [-]",
                                                cmap= 'brg')
                #
                ##1d plots
                Validation.SplineValidation.autocorrelation(y_estimated_training,0.95,fignum=9)
                Validation.SplineValidation.B_coefficient_bounds(train_data.iloc[:,0].to_numpy(),y_estimated_training, estimator.coefficients,
                                                                degree= polynomial_degree,continuity_order= continuity_order,fignum=10)
                Validation.SplineValidation.B_coefficient_variance_1dplot(estimator.variance,
                                                                degree= polynomial_degree,continuity_order= continuity_order,fignum=11)
                Validation.SplineValidation.residual_1d_plot(train_data.iloc[:,0].to_numpy() -y_estimated_training,
                                                                 degree= polynomial_degree,continuity_order= continuity_order,fignum=12)
                if not all_combinations:
                        break
                
        plt.show()