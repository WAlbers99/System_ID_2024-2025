from src.Simplex import SimplexGrid, SimplexPoly, SimplexSpline, SimplexSplineEstimator
from src import Plotter,Loader , DataProccesser, Validation
from src.Validation import rmse, relative_rmse
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from typing import Dict, Tuple, List
import os


def make_combinations_of_settings(Nxs: list[int], Nys: list[int], polynomial_orders: list[int], continuity_order: list[int]) -> List[Tuple[Tuple[int,int], int, int]]:
        setting = []
        for Nx, Ny in zip(Nxs,Nys):
            for poly_order in polynomial_orders:
                    for cont_order in continuity_order:
                            if cont_order >= poly_order: continue
                            setting.append([(Nx,Ny),poly_order,cont_order])
        return setting
                            

def perform_B_spline_identification(fitting_parameters: List[Tuple[Tuple[int,int], int, int]], 
                                    train_data: np.ndarray, validation_data: np.ndarray, special_val_data: np.ndarray,
                                    AoAlims_rad: list[float], sideslip_lims_rad: list[float], STORE_NUMERICAL_RESULTS: bool,
                                    ALLCOMBINATIONS: bool, SHOWPLOTS: bool, SPLINEVALDIATION: bool):        
        rad2deg = np.degrees(1)

        for ((Nx,Ny), polynomial_degree, continuity_order) in fitting_parameters:
                
                
                print(f'\nPerforming aerodynamical model identification for Nx: {Nx}, Ny: {Ny}, polynomial degree {polynomial_degree}, continuity order {continuity_order}')
                results_location = os.path.abspath(os.path.join('results3',f'Nx_{Nx}-Ny_{Ny}'))
                processor = DataProccesser(results_location)
                
                #first make standard rectangular grid
                vertices = SimplexGrid.make_grid(mins=[AoAlims_rad[0],sideslip_lims_rad[0]],
                                     maxs= [AoAlims_rad[1],sideslip_lims_rad[1]],
                                     N_intervals= [Nx,Ny])
                simplices = SimplexGrid.triangulate_grid(Nx,Ny)

                #remove simplices which have no data in both datasets.
                I_map1, _ = SimplexSpline.tsearchn(KF_filtered_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy(),vertices,simplices)
                I_map2, _ = SimplexSpline.tsearchn(special_val_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy(),vertices,simplices)
                
                assert (np.unique(I_map1) == np.unique(I_map2)).all() , "Training and validation data cover exactly the same simplices"
                simplices_with_no_data = np.setdiff1d(np.arange(simplices.shape[0]), np.concatenate((I_map1,I_map2),axis = 0))
                simplices = np.delete(simplices,simplices_with_no_data,axis=0)

                # estimate the parameters of the spline
                estimator: SimplexSplineEstimator # Type annotations to help prevent typos
                estimator, training_error = SimplexSpline.Make_B_spline(data =train_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy(),
                                        Y = train_data.loc[:, "Cm"].to_numpy(),
                                        vertices = vertices,
                                        simplices = simplices,
                                        continuity_order = continuity_order,
                                        polynomial_degree = polynomial_degree,
                                        method = 1) # 0 is langragian, 1 is null space, 2 is pseudo inverse


                # #Calculate RMSE of each dataset
                # training errors
                y_estimated_training = estimator(train_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())
                training_rmse = rmse(y_estimated_training,train_data.loc[:,"Cm"].to_numpy())
                training_rmse_percentage = relative_rmse (y_estimated_training,train_data.loc[:,"Cm"].to_numpy())*100
                print(f'Training rmse: {training_rmse:.5f} ',
                       f'relative rmse: {training_rmse_percentage:.2f}% ',
                       f'mean error: {np.mean(y_estimated_training - train_data.loc[:,"Cm"].to_numpy()):.4f}')


                 # own validation errors
                y_own_validation = estimator(validation_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())
                validation_rmse = rmse(y_own_validation,validation_data.loc[:,"Cm"].to_numpy())
                validation_rmse_percentage = relative_rmse(y_own_validation , validation_data.loc[:,"Cm"].to_numpy())*100
                print(f'Validation rmse: {validation_rmse:.5f} ', 
                       f'relative rmse: {validation_rmse_percentage:.2f}% ',
                       f'mean error: {np.mean(y_own_validation -validation_data.loc[:,"Cm"].to_numpy()):.4f}')



                 # Special validation set errors   
                y_estimated_validation_special = estimator(special_val_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())

                # only compute the indices that are within the simplex
                
                valid_indice_special_validation = np.where(~np.isnan(y_estimated_validation_special))[0]
                
                special_validation_rmse = rmse(y_estimated_validation_special[valid_indice_special_validation],special_val_data.loc[:,"Cm"].to_numpy()[valid_indice_special_validation])
                special_validation_rmse_percentage = relative_rmse (y_estimated_validation_special[valid_indice_special_validation] , special_val_data.loc[:,"Cm"].to_numpy()[valid_indice_special_validation])*100
                special_mean_error = np.mean((y_estimated_validation_special - special_val_data.loc[:,"Cm"].to_numpy())[valid_indice_special_validation])
                print(f'Special Validation rmse: {special_validation_rmse:.5f}, ',
                        f'relative rmse: {special_validation_rmse_percentage:.2f}% ',
                        f'mean error: {special_mean_error:.4f}')
                print(f'Number of valid points in special validation set: {len(valid_indice_special_validation)} out of {len(y_estimated_validation_special)}')

                
                is_continuous, discontinuity = Validation.SplineValidation.verify_continuity_all_edges(model = estimator,
                        vertices= vertices,simplices= simplices,
                        continuity_order= continuity_order, dx = 1e-8, tol= 1e-4)
                print(f'Spline continuity of order {continuity_order} satisfied: {is_continuous} with discontinuity {float(discontinuity):.5e}')
                
                
                                        #store numerical results
                if STORE_NUMERICAL_RESULTS:
                        processor.store_parameters_spline(estimator.B_coefficients, estimator.covariance,polynomial_degree, continuity_order)
                        processor.store_RMSE_spline(RMSE_error= training_rmse,
                                                    mean_relative_rmse= training_rmse_percentage,
                                                    mean_error= np.mean(y_estimated_training - train_data.loc[:,"Cm"].to_numpy()) ,
                                                    model_order= polynomial_degree, continuity_order= continuity_order, type_dataset=  'training')
                        processor.store_RMSE_spline(RMSE_error= validation_rmse,
                                                    mean_relative_rmse= validation_rmse_percentage,
                                                    mean_error = np.mean(y_own_validation - validation_data.loc[:,"Cm"].to_numpy()) ,
                                                    model_order= polynomial_degree, continuity_order= continuity_order, type_dataset="own_validation")
                        processor.store_RMSE_spline(RMSE_error= special_validation_rmse,
                                                    mean_relative_rmse= special_validation_rmse_percentage,
                                                    mean_error=np.mean(y_estimated_validation_special - special_val_data.loc[:,"Cm"].to_numpy()) 
                                                    ,model_order= polynomial_degree, continuity_order= continuity_order, type_dataset='special_validation')
                
                if not ALLCOMBINATIONS and not SHOWPLOTS:
                        break
                if not SHOWPLOTS:continue  

                #Plots
                plt.close('all')
                ax = Plot.plot_simplices(vertices,simplices,show_vertices=True, fignum= 1 )
                Plot.overlay_scatter(ax,train_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy(),
                                     SimplexSpline.tsearchn(train_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy(),vertices,simplices)[0])
                Plot.set_labels_standard(ax)
                plt.title('Training data simplex coverage')
                
                ax = Plot.plot_simplices(vertices,simplices,show_vertices=True, fignum= 2 )
                Plot.overlay_scatter(ax,validation_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy(),
                                     SimplexSpline.tsearchn(validation_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy(),vertices,simplices)[0])
                Plot.set_labels_standard(ax)
                plt.title('Validation data simplex coverage')

                #make surface plots for the results
                Plot.plot_3d_surface_with_point(train_data.loc[:,"alpha (rad)"]*rad2deg,train_data.loc[:, "beta (rad)"]*rad2deg,train_data.loc[:, "Cm"], fignum=3,
                                                title= "True training data",
                                                xlabel= r'$\alpha$ [deg] ',
                                                ylabel= r'$\beta$ [deg] ',
                                                zlabel= r"$C_m$ [-]")
                Plot.plot_3d_surface_with_point(train_data.loc[:,"alpha (rad)"]*rad2deg,train_data.loc[:, "beta (rad)"]*rad2deg,y_estimated_training, fignum=4,
                                                title= "Predicted training data",
                                                xlabel= r'$\alpha$ [deg] ',
                                                ylabel= r'$\beta$ [deg] ',
                                                zlabel=r"$C_m$ [-]")
                Plot.plot_3d_surface_with_point(validation_data.loc[:,"alpha (rad)"]*rad2deg,validation_data.loc[:, "beta (rad)"]*rad2deg,validation_data.loc[:, "Cm"], fignum=5,
                                                title= "True own validation data",
                                                xlabel= r'$\alpha$ [deg] ',
                                                ylabel= r'$\beta$ [deg] ',
                                                zlabel=r"$C_m$ [-]")
                Plot.plot_3d_surface_with_point(validation_data.loc[:,"alpha (rad)"]*rad2deg,validation_data.loc[:, "beta (rad)"]*rad2deg,y_own_validation, fignum=6,
                                                title= "Estimated own validation data",
                                                xlabel= r'$\alpha$ [deg] ',
                                                ylabel= r'$\beta$ [deg] ',
                                                zlabel=r"$C_m$ [-]")

                #make surface plots for the error
                Plot.plot_3d_surface_with_point(train_data.loc[:,"alpha (rad)"]*rad2deg,
                                                train_data.loc[:, "beta (rad)"]*rad2deg,
                                                y_estimated_training-train_data.loc[:, "Cm"], fignum=7,
                                                title= "Error training data",
                                                xlabel= r'$\alpha$ [deg] ',
                                                ylabel= r'$\beta$ [deg] ',
                                                zlabel=r" $\epsilon$ [-]")
                Plot.plot_3d_surface_with_point(special_val_data.loc[:,"alpha (rad)"]*rad2deg,
                                                special_val_data.loc[:, "beta (rad)"]*rad2deg,
                                                y_own_validation - validation_data.loc[:, "Cm"], fignum=8,
                                                title= "Error own validation data",
                                                xlabel= r'$\alpha$ [deg] ',
                                                ylabel= r'$\beta$ [deg] ',
                                                zlabel=r" $\epsilon$ [-]")

                #make covariance surface plots 
                B_coefficient_locations, B_names = SimplexPoly.location_B_coefficients(vertices,simplices,polynomial_degree,)
                Plot.plot_3d_surface_with_point(B_coefficient_locations[:,0],B_coefficient_locations[:,1], estimator.variance,fignum=9,
                                                title= f'Variance surface',
                                                xlabel= r'$\alpha$ [deg] ',
                                                ylabel= r'$\beta$ [deg] ',
                                                zlabel=r" Var C_m [-]",
                                                cmap= 'brg')
                
                if not SPLINEVALDIATION:
                        continue
                
                ##1d plots
                Validation.SplineValidation.autocorrelation(y_estimated_training,0.95,fignum=10)
                Validation.SplineValidation.B_coefficient_bounds(train_data.loc[:, "Cm"].to_numpy(),y_estimated_training, estimator.B_coefficients,
                                                                degree= polynomial_degree,continuity_order= continuity_order,fignum=11)
                Validation.SplineValidation.B_coefficient_variance_1dplot(estimator.variance,
                                                                degree= polynomial_degree,continuity_order= continuity_order,fignum=12)
                Validation.SplineValidation.residual_1d_plot(train_data.loc[:, "Cm"].to_numpy() -y_estimated_training,
                                                                 degree= polynomial_degree,continuity_order= continuity_order,fignum=13)
                

                
                 #break if only want to do one
                
                if not ALLCOMBINATIONS:
                        break
        return

def get_rmse_data_from_grid(local_path:str, processor: DataProccesser) -> Dict:
        
        results = {}
        
        for model_order in os.listdir(local_path):
                model_order_path = os.path.join(local_path,model_order)
                mod_order = int(model_order.split('_')[-1])
                for continuity_order in os.listdir(model_order_path):
                        cont_order = int(continuity_order.split('_')[-1])
                        theta, covariance, own_validation_error, special_validation_error, training_error =processor.load_results_spline(local_path, 
                                                      mod_order, 
                                                      cont_order)
                        results[(mod_order, cont_order)] = {
                            "own_validation_error": own_validation_error['RMSE_error'],       
                            "special_validation_error": special_validation_error['RMSE_error'],
                            "training_error": training_error['RMSE_error']
                        }
        return results

if __name__ == "__main__":
        #parameters
        ignore_time= 6 #ignore some time at start cuz IEKF hasn't converged
        training_percentage = 0.5
        training_sections = [4,6]

        Nxs = [1,2,2]
        Nys = [1,1,2]
        polynomial_degrees = list(range(1,10)) 
        continuity_orders = [0,1,2]
        
        AoAlims_rad = [-0.2,0.8]
        sideslip_lims_rad = [-0.2,0.2]  
        
        # Boolean switches
        RUNSPLINES = True
        ALLCOMBINATIONS = True
        SHOWPLOTS = False
        STOREPLOTS = False
        STORE_NUMERICAL_RESULTS = True
        SPLINEVALDIATION = True
        
        
        # figure counter
        #constants
        sampling_frequency = 100
        
        #initialize utility classes    
        processor = DataProccesser('results3')
        loader = Loader("data")    
        Plot = Plotter()        

        #process data
        KF_filtered_data = loader.load_KF_Data()
        
        # Type annotations to help prevent typos
        train_data: pd.DataFrame 
        validation_data: pd.DataFrame
        special_val_data: pd.DataFrame
        
        train_data, validation_data = processor.pre_process(KF_filtered_data, 
                                                            start_index=ignore_time *sampling_frequency, 
                                                            training_percentage=  training_percentage, 
                                                            training_segments= training_sections)
        special_val_data = loader.load_validation_data()



                
        
        
        #Iterate over all wanted parameters and store the results 
        fitting_parameters = make_combinations_of_settings(Nxs,Nys,polynomial_degrees,continuity_orders)
        
        if RUNSPLINES:
                perform_B_spline_identification( fitting_parameters,
                                                train_data,
                                                validation_data,
                                                special_val_data,
                                                AoAlims_rad,
                                                sideslip_lims_rad,
                                                STORE_NUMERICAL_RESULTS,
                                                ALLCOMBINATIONS,
                                                SHOWPLOTS,
                                                SPLINEVALDIATION),
                 
        

        
        
        # Model order vs continuity order
        
       
        
        grids = os.listdir(processor.results_location)
        rmse_results = {}
        for grid in grids:
                grid_result_rmse = {}
                
                local_path = os.path.join(processor.results_location,grid)

                rmse_results[grid] = get_rmse_data_from_grid(local_path, processor= processor)
        
        for i,grid in enumerate(rmse_results.keys()):
                plotting_list = []
                for poly_order, continuity_order in list(rmse_results[grid].keys()):
                        
                        rmse_validation = rmse_results[grid][(poly_order, continuity_order)]
                        plotting_list.extend( [(poly_order, continuity_order, rmse_validation['own_validation_error'],
                                                rmse_validation['training_error'], rmse_validation['special_validation_error'])] )
                        
                plotting_array = np.array(plotting_list)
                plotting_array = plotting_array.reshape(-1,5)
                
                Plot.plot_3d_surface_with_point(plotting_array[:,0],plotting_array[:,1],plotting_array[:,2],
                                        fignum=20+3*i,
                                        title= f'Own validation RMSE for grid {grid} ',
                                        xlabel='Polynomial order',
                                        ylabel='Continuity order',
                                        zlabel='RMSE')
                Plot.plot_3d_surface_with_point(plotting_array[:,0],plotting_array[:,1],plotting_array[:,3],
                                        fignum=21+3*i,
                                        xlabel='Polynomial order',
                                        ylabel='Continuity order',
                                        zlabel='RMSE',
                                        title= f'Training RMSE for grid {grid} ')
                Plot.plot_3d_surface_with_point(plotting_array[:,0],plotting_array[:,1],plotting_array[:,4],
                                        fignum=22+3*i,
                                        xlabel='Polynomial order',
                                        ylabel='Continuity order',
                                        zlabel='RMSE',
                                        title= f'Special validation RMSE for grid {grid} ')
                

        
        # gridsize vs model order
        
                
        plt.show()