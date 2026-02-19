from src.SimplexModule import Vertex, Spline, Triangulation, Simplex, grid
from src.SimplexModule.grid import make_dense_grid_plotting
from src.SimplexModule.Solver import nullspace_solver
from src import Plotter,Loader , DataProccesser, Validation
from src.Validation import rmse, relative_rmse
from src.Validation.SplineValidation import verify_continuity_all_edges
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
                                    train_data: pd.DataFrame, validation_data: pd.DataFrame, special_val_data: pd.DataFrame,
                                    AoAlims_rad: list[float], sideslip_lims_rad: list[float], STORE_NUMERICAL_RESULTS: bool,
                                    ALLCOMBINATIONS: bool, SHOWPLOTS: bool, SPLINEVALDIATION: bool):        

        no_continuity = []
        max_discontinuity = 0
        
        
        for ((Nx,Ny), polynomial_degree, continuity_order) in fitting_parameters:
                
                print(f'\nPerforming aerodynamical model identification for Nx: {Nx}, Ny: {Ny}, polynomial degree {polynomial_degree}, continuity order {continuity_order}')
                results_location = os.path.abspath(os.path.join('results3',f'Nx_{Nx}-Ny_{Ny}'))
                processor = DataProccesser(results_location)
                
                #first make standard rectangular grid
                vertices = grid.make_grid_adapted(mins=[AoAlims_rad[0],sideslip_lims_rad[0]],
                                     maxs= [AoAlims_rad[1],sideslip_lims_rad[1]],
                                     N_intervals= [Nx,Ny])
                simplices = grid.triangulate_grid_center(Nx,Ny,vertices)

                
                # make the instance of the vertices, simplices and the triangulation
                vertices = np.array([Vertex(coord, id) for id, coord in enumerate(vertices)])
                simplices = [Simplex(vertices[simplex],i,polynomial_degree) for i,simplex in enumerate(simplices)]
                triangulation = Triangulation(simplices)
                spline = Spline(triangulation, polynomial_degree, continuity_order)

            
                # estimate the parameters of the spline
                spline.make_estimator(datapoints_c=train_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy(),
                                      Y =train_data.loc[:, "Cm"].to_numpy(),
                                      solver = nullspace_solver
                                #       solver= langrangian_multiplier_method,
                                #       n_iterations = 200,
                                #       tol = 1e-10
                                      )
                

                # Calculate RMSE of each dataset
                # training errors
                y_estimated_training = spline.eval(train_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())
                training_rmse = rmse(y_estimated_training,train_data.loc[:,"Cm"].to_numpy())
                training_rmse_percentage = relative_rmse(y_estimated_training,train_data.loc[:,"Cm"].to_numpy())*100
                print(f'Training rmse: {training_rmse:.5f} ',
                       f'relative rmse: {training_rmse_percentage:.2f}% ',
                       f'mean error: {np.mean(y_estimated_training - train_data.loc[:,"Cm"].to_numpy()):.3e}')


                 # own validation errors
                y_own_validation = spline.eval(validation_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())
                validation_rmse = rmse(y_own_validation,validation_data.loc[:,"Cm"].to_numpy())
                validation_rmse_percentage = relative_rmse(y_own_validation , validation_data.loc[:,"Cm"].to_numpy())*100
                print(f'Validation rmse: {validation_rmse:.5f} ', 
                       f'relative rmse: {validation_rmse_percentage:.2f}% ',
                       f'mean error: {np.mean(y_own_validation -validation_data.loc[:,"Cm"].to_numpy()):.3e}')



                 # Special validation set errors   
                y_estimated_validation_special = spline.eval(special_val_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())

                # only compute the indices that are within the triangulation. There is no model outside the triangulation 
                valid_indice_special_validation = spline.is_in(special_val_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())
                
                special_validation_rmse = rmse(y_estimated_validation_special[valid_indice_special_validation],special_val_data.loc[:,"Cm"].to_numpy()[valid_indice_special_validation])
                special_validation_rmse_percentage = relative_rmse(y_estimated_validation_special[valid_indice_special_validation] , special_val_data.loc[:,"Cm"].to_numpy()[valid_indice_special_validation])*100
                special_mean_error = np.mean((y_estimated_validation_special - special_val_data.loc[:,"Cm"].to_numpy())[valid_indice_special_validation])
                print(f'Special Validation rmse: {special_validation_rmse:.5f}, ',
                        f'relative rmse: {special_validation_rmse_percentage:.2f}% ',
                        f'mean error: {special_mean_error:.3e}')
                print(f'Number of valid points in special validation set: {len(valid_indice_special_validation)} out of {len(y_estimated_validation_special)}')

                tol = 1e-3
                is_continuous, discontinuity, discontinuity_points = verify_continuity_all_edges(model = spline,
                        continuity_order= continuity_order, dx = 1e-8, tol= tol)
                print(f'Spline continuity of order {continuity_order} satisfied: {is_continuous} with max discontinuity {float(max(discontinuity.flatten())):.5e}')
                if not is_continuous:
                        no_continuity.append( (Nx,Ny,polynomial_degree,continuity_order, float(max(discontinuity.flatten())), 0) )
                        for discont, point in zip(discontinuity, discontinuity_points):
                                if np.max(discont) > tol: print(f"point: {point} , errors: {discont}")
                
                max_discontinuity = max(max(discontinuity.flatten()), max_discontinuity)
                                  
    
                if STORE_NUMERICAL_RESULTS:
                        processor.store_parameters_spline(spline.B_coefficients, spline.cov,polynomial_degree, continuity_order)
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
                                                    mean_error=special_mean_error,
                                                    model_order= polynomial_degree, continuity_order= continuity_order, type_dataset='special_validation')
                        
                
                
                if SHOWPLOTS:

                        #Plots
                        plt.close('all')
                        
                
                        # break 
                        ax = Plot.plot_simplices(vertices,simplices,show_vertices=True, fignum= 1 )
                        Plot.overlay_scatter(ax,train_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy(),
                                        spline.find_simplex(train_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy()))
                        Plot.set_labels_standard(ax)
                        plt.title('Training data simplex coverage')
                        
                        ax = Plot.plot_simplices(vertices,simplices,show_vertices=True, fignum= 2 )
                        Plot.overlay_scatter(ax,validation_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy(),
                                        spline.find_simplex(validation_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy()))
                        Plot.set_labels_standard(ax)
                        plt.title('Validation data simplex coverage')

                        #make surface plots for the results
                        Plot.plot_3d_surface_with_point(train_data.loc[:,"alpha (rad)"],train_data.loc[:, "beta (rad)"],train_data.loc[:, "Cm"], fignum=3,
                                                        title= "True training data",
                                                        xlabel= r'$\alpha$ [rad] ',
                                                        ylabel= r'$\beta$ [rad] ',
                                                        zlabel= r"$C_m$ [-]")
                        
                        Plot.plot_3d_surface_with_point(train_data.loc[:,"alpha (rad)"],train_data.loc[:, "beta (rad)"],y_estimated_training, fignum=4,
                                                        title= "Predicted training data",
                                                        xlabel= r'$\alpha$ [rad] ',
                                                        ylabel= r'$\beta$ [rad] ',
                                                        zlabel=r"$C_m$ [-]")
                        Plot.plot_3d_surface_with_point(validation_data.loc[:,"alpha (rad)"],validation_data.loc[:, "beta (rad)"],validation_data.loc[:, "Cm"], fignum=5,
                                                        title= "True own validation data",
                                                        xlabel= r'$\alpha$ [rad] ',
                                                        ylabel= r'$\beta$ [rad] ',
                                                        zlabel=r"$C_m$ [-]")
                        Plot.plot_3d_surface_with_point(validation_data.loc[:,"alpha (rad)"],validation_data.loc[:, "beta (rad)"],y_own_validation, fignum=6,
                                                        title= "Estimated own validation data",
                                                        xlabel= r'$\alpha$ [rad] ',
                                                        ylabel= r'$\beta$ [rad] ',
                                                        zlabel=r"$C_m$ [-]")
                        
                        
                        grid_points = make_dense_grid_plotting([-0.2,0.8],[-0.2,0.2], [30,30])
                        
                        within_simplex = spline.is_in(grid_points)
                        grid_points = grid_points[within_simplex]
                        
                        
                        ax = Plot.plot_3d_surface_with_point(grid_points[:,0],grid_points[:,1], spline.eval(grid_points), 
                                                        fignum=7,
                                                        # title= "Spline model",
                                                        xlabel= r'$\alpha$ [rad] ',
                                                        ylabel= r'$\beta$ [rad] ',
                                                        zlabel=r"$C_m$ [-]", edgecolor = (0.4, 0.4, 0.4, 0.4))
        
                        
                        fig, ax = Plot.plot_result_tricontourf(spline.location_b_coefficients_cartesian[:,0],
                                                        spline.location_b_coefficients_cartesian[:,1],
                                                        np.sqrt(np.diag(spline.cov)) ,
                                                        fignum=8,
                                                        # title = r'$C_m$ spline model std surface',
                                                        xlabel= r'$\alpha$ [rad] ',
                                                        ylabel= r'$\beta$ [rad] ',
                                                        zlabel=r" std ($C_m$) [-]",
                                                        levels  = 60,
                                                        xlim = [-0.21,0.81],
                                                        # xticks = np.arange(-0.2,0.8 + 0.2,0.2)
                                                        )
                        Plot.plot_simplices(vertices= spline.tri.vertices,simplices = spline.tri.simplices,ax = ax)
                        

                        #make surface plots for the error
                        storage_location = processor.get_storage_location_spline(polynomial_degree, continuity_order)
                        Plot.plot_3d_surface_with_point(train_data.loc[:,"alpha (rad)"],
                                                        train_data.loc[:, "beta (rad)"],
                                                        y_estimated_training-train_data.loc[:, "Cm"], fignum=9,
                                                        title= "Error training data",
                                                        xlabel= r'$\alpha$ [rad] ',
                                                        ylabel= r'$\beta$ [rad] ',
                                                        zlabel=r" $\epsilon$ [-]")
                        
                        plt.savefig(os.path.join(storage_location, 'training_error.pdf'))
                        
                        Plot.plot_3d_surface_with_point(validation_data.loc[:,"alpha (rad)"],
                                                        validation_data.loc[:, "beta (rad)"],
                                                        y_own_validation - validation_data.loc[:, "Cm"], fignum=10,
                                                        title= "Error own validation data",
                                                        xlabel= r'$\alpha$ [rad] ',
                                                        ylabel= r'$\beta$ [rad] ',
                                                        zlabel=r" $\epsilon$ [-]")
                        plt.savefig(os.path.join(storage_location, 'validation_error.pdf'))

                        Plot.plot_3d_surface_with_point(special_val_data.loc[:,"alpha (rad)"],
                                                        special_val_data.loc[:, "beta (rad)"],
                                                        y_estimated_validation_special - special_val_data.loc[:, "Cm"], fignum=11,
                                                        title= "Error special validation data",
                                                        xlabel= r'$\alpha$ [rad] ',
                                                        ylabel= r'$\beta$ [rad] ',
                                                        zlabel=r" $\epsilon$ [-]")
                        plt.savefig(os.path.join(storage_location, 'special_validation_error.pdf'))

                        
                        
                        

                        #make covariance surface plots 
                        Plot.plot_3d_surface_with_point(spline.location_b_coefficients_cartesian[:,0],
                                                        spline.location_b_coefficients_cartesian[:,1],
                                                        np.sqrt(np.diag(spline.cov)),
                                                        # spline.companion_spline(spline.location_b_coefficients_cartesian),
                                                        fignum=12,
                                                        # title= f'Variance surface',
                                                        xlabel= r'$\alpha$ [rad] ',
                                                        ylabel= r'$\beta$ [rad] ',
                                                        zlabel=r" std ($C_m$) [-]",
                                                        # cmap= 'brg',
                                                        colorbar= True
                                                        )
                        
                        plt.savefig(os.path.join(storage_location, 'cov_surface.pdf'))

                        
                        ax = Plot.plot_simplices(vertices,simplices,show_vertices=True, fignum= 13 )
                        Plot.set_labels_standard(ax)
                        plt.savefig(os.path.join(storage_location,'triangulation.pdf'))
                        Plot.plot_H_matrix(spline.H, fignum=14,
                                        title= f'Spline H matrix, poly degree {polynomial_degree}, cont. order {continuity_order}')
        
                if SPLINEVALDIATION:
                        
                        storage_location = processor.get_storage_location_spline(polynomial_degree, continuity_order)

                        ##1d plots
                        final_fignum =  Validation.SplineValidation.auto_correlation_distinct_simplices(y_estimated_training - train_data.loc[:, 'Cm'].to_numpy(),
                                                                                        spline.find_simplex(train_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy()),
                                                                                        spline.tri.simplices,
                                                                                        confidence_bounds=0.95,fignum=15)
                        
                        
                        auto_corr_saving_path = os.path.join(storage_location,'training_autocorrelation')
                        if not os.path.exists(auto_corr_saving_path):
                                os.makedirs(auto_corr_saving_path)
                        
                        for num in range(15, final_fignum + 1):
                                ax= plt.figure(num).axes[0]
                                
                                title = ax.get_title().replace(" ", "-").replace("-", "")
                                
                                plt.savefig(os.path.join(storage_location,auto_corr_saving_path, f"autocorr_{title}.pdf"))
                                plt.clf()
                        
                        
                        final_fignum =  Validation.SplineValidation.auto_correlation_distinct_simplices(y_own_validation - validation_data.loc[:, 'Cm'].to_numpy(),
                                                                                        spline.find_simplex(validation_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy()),
                                                                                        spline.tri.simplices,
                                                                                        confidence_bounds=0.95,fignum=15, correction=True)
                        
                        auto_corr_saving_path = os.path.join(storage_location,'validation_autocorrelation')
                        if not os.path.exists(auto_corr_saving_path):
                                os.makedirs(auto_corr_saving_path)
                        
                        for num in range(15, final_fignum + 1):
                                ax= plt.figure(num).axes[0]
                                
                                title = ax.get_title().replace(" ", "-").replace("-", "")
                                
                                plt.savefig(os.path.join(storage_location,auto_corr_saving_path, f"autocorr_{title}.pdf"))
                        
                                
                        
                        Validation.SplineValidation.B_coefficient_bounds(y_estimated_training, spline.B_coefficients,
                                                                        degree= polynomial_degree,continuity_order= continuity_order,fignum=40)
                        plt.savefig(os.path.join(storage_location,"b_coef_bounds_plot.pdf"))
                        Validation.SplineValidation.B_coefficient_variance_1dplot(np.sqrt(np.diag(spline.cov)),
                                                                        degree= polynomial_degree,continuity_order= continuity_order,fignum=41)
                        Validation.SplineValidation.residual_1d_plot(train_data.loc[:, "Cm"].to_numpy() -y_estimated_training,
                                                                        degree= polynomial_degree,continuity_order= continuity_order,fignum=42,
                                                                        )
                
                        ax = Validation.SplineValidation.correlation_matrix(spline.cov, True,n_simplices = spline.tri.n_simplices )
                        
                        Validation.SplineValidation.covariance_matrix(spline.cov, True,n_simplices = spline.tri.n_simplices )
                                
                if not ALLCOMBINATIONS:
                        break
        
        
        if len(no_continuity) == 0: 
                print(f"All combinations passed the continuity tests with tolerance: {tol:.2e} and maximum discontinuity: {max_discontinuity:.2e}")
        else:
                print("\nCombinations that did not satisfy continuity:")
        for no_cont in no_continuity:
                print(f"Nx: {no_cont[0]}, Ny: {no_cont[1]}, polynomial degree: {no_cont[2]}, continuity order: {no_cont[3]}, discontinuity: {no_cont[4]:.2e}")
        
        return 




def get_rmse_data_from_grid(local_path:str, processor: DataProccesser) -> Dict:
        results = {}
        
        for model_order in os.listdir(local_path):
                model_order_path = os.path.join(local_path,model_order)
                
                # input cleaning
                if (not "modelorder" in model_order_path) or (not os.path.isdir(model_order_path)): continue 
                
                mod_order = int(model_order.split('_')[-1])
                for continuity_order in os.listdir(model_order_path):
                        cont_order = int(continuity_order.split('_')[-1])
                        theta, covariance, own_validation_error, special_validation_error, training_error =processor.load_results_spline(local_path, 
                                                      mod_order, 
                                                      cont_order)
                        
                        relative_uncertainty = np.abs(np.sqrt(np.diag(covariance)) / theta.to_numpy().flatten())
                        
                        results[(mod_order, cont_order)] = {
                            "own_validation_error": own_validation_error['RMSE'],       
                            "special_validation_error": special_validation_error['RMSE'],
                            "training_error": training_error['RMSE'],
                            "relative_uncertainty": relative_uncertainty
                        }
        return results

def sensitivity_analysis(processor: DataProccesser, Plot: Plotter):
        # Model order vs continuity orders
        grids = os.listdir(processor.results_location)
        rmse_results = {}
        for grid in grids:
                
                local_path = os.path.join(processor.results_location,grid)

                rmse_results[grid] = get_rmse_data_from_grid(local_path, processor= processor)
        
        for i,grid in enumerate(rmse_results.keys()):
                plotting_list = []
                
                best_comb =  {'value': np.inf, 'poly_order': -1, 'continuity_order': -1}
                
                for poly_order, continuity_order in list(rmse_results[grid].keys()):
                        
                        validation_criteria = 'own_validation_error'
                        
                        rmse_validation = rmse_results[grid][(poly_order, continuity_order)]
                        plotting_list.extend( [(poly_order, continuity_order, rmse_validation['own_validation_error'],
                                                rmse_validation['training_error'], rmse_validation['special_validation_error'])] )
                        
                        if rmse_validation[validation_criteria] < best_comb['value']:
                                best_comb['value'] = round(rmse_validation[validation_criteria],5)
                                best_comb['poly_order'] = poly_order
                                best_comb['continuity_order'] = continuity_order
                                best_comb['max_rel_uncertainty'] =  float(np.quantile(rmse_validation['relative_uncertainty'],0.99))
                                best_comb['mean_rel_uncertainty'] = float(np.median(rmse_validation['relative_uncertainty']))

                
                rmse_results[grid]['best_comb'] = (best_comb['poly_order'], best_comb['continuity_order'], best_comb['value'], best_comb['max_rel_uncertainty'], best_comb['mean_rel_uncertainty'])  
                
                plotting_array = np.array(plotting_list)
                plotting_array = plotting_array.reshape(-1,5)
                
                
                
                Plot.plot_result_tricontourf(plotting_array[:,0],plotting_array[:,1],plotting_array[:,2],
                                        fignum=50+3*i,
                                        title= f'Own validation RMSE for grid {grid} ',
                                        xlabel='Polynomial order',
                                        ylabel='Continuity order',
                                        zlabel='RMSE', zlims= [0,0.1])
                Plot.plot_result_tricontourf(plotting_array[:,0],plotting_array[:,1],plotting_array[:,3],
                                        fignum=51+3*i,
                                        xlabel='Polynomial order',
                                        ylabel='Continuity order',
                                        zlabel='RMSE',
                                        title= f'Training RMSE for grid {grid} ',zlims= [0,0.1])
                Plot.plot_result_tricontourf(plotting_array[:,0],plotting_array[:,1],plotting_array[:,4],
                                        fignum=52+3*i,
                                        xlabel='Polynomial order',
                                        ylabel='Continuity order',
                                        zlabel='RMSE',
                                        title= f'Special validation RMSE for grid {grid}',
                                        zlims= [0,0.1])
                

        
        # gridsize vs model order
        
        print("\nBest combinations per grid:")
        for grid in rmse_results.keys():
                
                metric_names = ['degree', 'order', 'rmse' , '99 % max rel unc', "median"]
                metrics_str = " ".join(
                f"{name}: {val:.3e}"
                for name, val in zip(metric_names, rmse_results[grid]['best_comb'])
                )

                print(f"Grid {grid}: {metrics_str}")

                
if __name__ == "__main__":
        
        # Boolean switches
        RUNSPLINES = True
        ALLCOMBINATIONS = True
        SHOWPLOTS = True
        STORE_NUMERICAL_RESULTS = True
        SPLINEVALDIATION = True
        SENSITIVYANALYSIS = True
        
        
        #parameters
        Nxs = [1,2,2,3,3,3]
        Nys = [1,1,2,2,3,1]
        polynomial_degrees = list(range(1,7)) 
        continuity_orders = [0,1,2]
        
        # comment out when running wanting to run all the parameters
        # this is the selected model
        # Nxs = [3]
        # Nys = [2]
        # polynomial_degrees = [4]
        # continuity_orders = [1]

        # figure counter
        #constants
        sampling_frequency = 100
        ignore_time= 6 #ignore some time at start cuz IEKF hasn't converged
        training_percentage = 0.5
        training_sections = [4,6]

        AoAlims_rad = [-0.18,0.76]
        sideslip_lims_rad = [-0.2,0.2]  
        
        #initialize utility classes    
        processor = DataProccesser('results3')
        loader = Loader("data")    
        Plot = Plotter()        

        #process data
        KF_filtered_data = loader.load_KF_Data()
        
        # Type annotations to help prevent typo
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

        # sensitivy analysis, triangulation, model degree and continuity order
        if SENSITIVYANALYSIS:
                sensitivity_analysis(processor, Plot)
        
        plt.show()