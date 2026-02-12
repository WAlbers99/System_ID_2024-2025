from src import Loader , DataProccesser, Plotter
from src.SimplexModule import SimplexPoly, SimplexPolyEstimator, Simplex, Vertex
from src.Validation import rmse, relative_rmse
import matplotlib.pyplot as plt
import numpy as np 
import os 


if __name__ == "__main__":
    #parameters
    ignore_time= 6 #ignore some time at start cuz IEKF hasn't converged
    training_percentage = 0.5
    sampling_frequency = 100
    training_sections = [4,6]
    polynomial_degrees = range(1,10)
    # Boolean parameters
    SAVEFIGURES = True
    
    #initialize utility classes    
    processor = DataProccesser('results2')
    loader = Loader("data")    
    Plot = Plotter()    

    
    #process data
    KF_filtered_data = loader.load_KF_Data()
    train_data, validation_data = processor.pre_process(KF_filtered_data, 
                                                        start_index=ignore_time *sampling_frequency, 
                                                        training_percentage=  training_percentage,
                                                        training_segments= training_sections  )
    
    special_val_data = loader.load_validation_data()
    
    vertices = [
        Vertex([1,0],0),
        Vertex([-0.2,-0.45],1),
        Vertex([-0.2,0.45],2)
    ]
    
    
    for polynomial_degree in polynomial_degrees:
        # this class does everything under the hood. It makes the estimator and 
        simplex = Simplex(vertices,0, polynomial_degree)
        
        print(f"\nModel degree: {polynomial_degree}")
        simplex.make_estimator(train_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy(), train_data.loc[:,"Cm"].to_numpy())
       
        # training errors
        y_estimated_training = simplex.eval(train_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())
        training_rmse = rmse(y_estimated_training,train_data.loc[:,"Cm"].to_numpy())
        training_rmse_percentage = relative_rmse (y_estimated_training,train_data.loc[:,"Cm"].to_numpy())*100
        print(f'Training rmse: {training_rmse:.5f} ',
              f'relative rmse: {training_rmse_percentage:.2f}% ',
              f'mean error: {np.mean(y_estimated_training - train_data.loc[:,"Cm"].to_numpy()):.4f}')
        

        # own validation errors
        y_estimated_validation = simplex.eval(validation_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())
        validation_rmse = rmse(y_estimated_validation,validation_data.loc[:,"Cm"].to_numpy())
        validation_rmse_percentage = relative_rmse(y_estimated_validation , validation_data.loc[:,"Cm"].to_numpy())*100
        print(f'Validation rmse: {validation_rmse:.5f} ', 
              f'relative rmse: {validation_rmse_percentage:.2f}% ',
              f'mean error: {np.mean(y_estimated_validation -validation_data.loc[:,"Cm"].to_numpy()):.4f}')
        

        
        # Special validation set errors   
        y_estimated_validation_special = simplex.eval(special_val_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())

        # only compute the indices that are within the simplex
        points_in_simplex_special_validation = simplex.point_is_in(special_val_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())
        
        special_validation_rmse = rmse(y_estimated_validation_special[points_in_simplex_special_validation],special_val_data.loc[:,"Cm"].to_numpy()[points_in_simplex_special_validation])
        validation_rmse_percentage = relative_rmse (y_estimated_validation_special[points_in_simplex_special_validation], special_val_data.loc[:,"Cm"].to_numpy()[points_in_simplex_special_validation])*100
        special_mean_error = np.mean((y_estimated_validation_special[points_in_simplex_special_validation] - special_val_data.loc[:,"Cm"].to_numpy()[points_in_simplex_special_validation]))
        print(f'Special Validation rmse: {special_validation_rmse:.5f}, ',
              f'relative rmse: {validation_rmse_percentage:.2f}% ',
              f'mean error: {special_mean_error:.4f}')


        
        variances = np.diagonal(simplex.cov_B_coefficients)
        

        
        #make plots   
        plt.close("all")
        Plot.plot_result_tricontourf(validation_data.loc[:,"alpha (rad)"],validation_data.loc[:,"beta (rad)"],validation_data.loc[:,"Cm"], fignum=0,
                                        title= "True data  (validation set)",
                                        xlabel= r'$\alpha$ [rad]',
                                        ylabel= r'$\beta$ [rad]',
                                        zlabel=r"$C_m$",
                                        simplices =[simplex], vertices = vertices,
                                        zlims = [-0.1,-0.02]
                                        )
        
        
        Plot.plot_result_tricontourf(validation_data.loc[:,"alpha (rad)"],validation_data.loc[:,"beta (rad)"],y_estimated_validation, 
                                        title = "Prediction Simplex Polynomial (validation)", 
                                        fignum=1,
                                        xlabel= r'$\alpha$ [rad]',
                                        ylabel= r'$\beta$ [rad]',
                                        zlabel=r"$C_m$",
                                        simplices =[simplex], vertices = vertices,
                                        zlims = [-0.1,-0.02]
                                        )
        
        Plot.plot_result_tricontourf(validation_data.loc[:,"alpha (rad)"],validation_data.loc[:,"beta (rad)"],y_estimated_validation - validation_data.loc[:,"Cm"], 
                                        title = "Error Simplex Polynomial (validation)", 
                                        fignum=2,
                                        xlabel= r'$\alpha$ [rad]',
                                        ylabel= r'$\beta$ [rad]',
                                        zlabel=r"$C_m$",
                                        simplices =[simplex], vertices = vertices,
                                        )
        
        
        Plot.plot_result_tricontourf(simplex.location_b_coefficients_cartesian[:,0],
                                     simplex.location_b_coefficients_cartesian[:,1],
                                     variances,zlims= [min(variances), max(variances)] ,
                                        title= 'Coefficient Variance Simplex P', 
                                        fignum=3,
                                        xlabel= r'$\alpha$ [rad]',
                                        ylabel= r'$\beta$ [rad]',
                                        zlabel=r"$\sigma^2$",
                                        simplices =[simplex], vertices = vertices,
                                        )
        
        
        Plot.plot_3d_surface_with_point(validation_data.loc[:,"alpha (rad)"],validation_data.loc[:,"beta (rad)"],validation_data.loc[:,"Cm"],
                                        fignum=4,
                                        title= "True data  (validation set)",
                                        xlabel= r'$\alpha$ [rad]',
                                        ylabel= r'$\beta$ [rad]',
                                        zlabel=r"$C_m$",
                                        )
        
        
        Plot.plot_3d_surface_with_point(validation_data.loc[:,"alpha (rad)"],validation_data.loc[:,"beta (rad)"],y_estimated_validation, 
                                        title = "Prediction Simplex Polynomial (validation)", 
                                        fignum=5,
                                        xlabel= r'$\alpha$ [rad]',
                                        ylabel= r'$\beta$ [rad]',
                                        zlabel=r"$C_m$",
                                        )
        
        Plot.plot_3d_surface_with_point(simplex.location_b_coefficients_cartesian[:,0],simplex.location_b_coefficients_cartesian[:,1],variances,zlims= [min(variances), max(variances)] ,
                                        title= 'Coefficient Variance Simplex P', 
                                        fignum=6,
                                        xlabel= r'$\alpha$ [rad]',
                                        ylabel= r'$\beta$ [rad]',
                                        zlabel=r"$\sigma^2$",
                                        )
        
    
        ax = Plot.plot_simplices(vertices= vertices,simplices=[simplex], annotate= False,vertices_color='r', fignum = 7)
        Plot.overlay_multi_indices(ax = ax,
                                   cartesian_location_multi_indices= simplex.location_b_coefficients_cartesian, # need to the list since this funciton can also handle multiple simplices
    
                                   multi_index_label= simplex.B_coefficients_names )
        Plot.set_labels_standard(ax)
        
        Plot.plot_3d_scatter(simplex.location_b_coefficients_cartesian[:,0],simplex.location_b_coefficients_cartesian[:,1],simplex.B_coefficients, 
                                        point_labels= simplex.B_coefficients_names,
                                        title= 'B-Coefficents_location', 
                                        fignum=8,
                                        xlabel= r'$\alpha$ [rad]',
                                        ylabel= r'$\beta$ [rad]',
                                        zlabel=r"$c_{\kappa}$",)
        
        
        Plot.autocorrelation_func(y_estimated_validation - validation_data.loc[:,"Cm"].to_numpy(), validation_data.loc[:,'section'])
        Plot.plot_covariance_imshow(simplex.cov_B_coefficients, 
                                    transformation=lambda C: C / np.outer(np.sqrt(np.diag(C)), np.sqrt(np.diag(C))),
                                    color_bar_name=r'$K_{ij}$')
        Plot.plot_covariance_imshow(simplex.cov_B_coefficients,color_bar_name=r'$\sigma_{ij}^2$')
        if SAVEFIGURES:
            storage_path = processor.get_storage_location(polynomial_degree)

            plt.figure(0)
            plt.savefig(os.path.join(storage_path, "trueplot_2d.pdf"))
                    
            plt.figure(1)
            plt.savefig(os.path.join(storage_path, "estimatedplot_2d.pdf"))
            
            plt.figure(2)
            plt.savefig(os.path.join(storage_path, "errorplot_2d.pdf"))

            plt.figure(3)
            plt.savefig(os.path.join(storage_path, "varianceplot_2d.pdf"))
            
            
            plt.figure(4)
            plt.savefig(os.path.join(storage_path, "trueplot_3d.pdf"))
                    
            plt.figure(5)
            plt.savefig(os.path.join(storage_path, "estimatedplot_3d.pdf"))

            plt.figure(6)
            plt.savefig(os.path.join(storage_path, "varianceplot_3d.pdf"))
            
            plt.figure(7)
            plt.savefig(os.path.join(storage_path, "B_coefficients_location.pdf"))
            
            plt.figure(8)
            plt.savefig(os.path.join(storage_path, "B_coefficients_value.pdf"))
            
            plt.figure(9)
            plt.savefig(os.path.join(storage_path, "acf.pdf"))
            
            plt.figure(10)
            plt.savefig(os.path.join(storage_path, "B_coefficients_corr.pdf"))
            
            plt.figure(11)
            plt.savefig(os.path.join(storage_path, "B_coefficients_covariance.pdf"))
        
        #store results
        processor.store_parameters(simplex.B_coefficients,simplex.cov_B_coefficients,polynomial_degree )
        processor.store_RMSE(RMSE_error= training_rmse,
            mean_error= np.mean(y_estimated_training - train_data.loc[:,"Cm"].to_numpy()),
            mean_data=np.mean(train_data.loc[:,"Cm"].to_numpy()),
            model_order=polynomial_degree, 
            settype= "training_data")
        
        processor.store_RMSE(RMSE_error= validation_rmse,
            mean_error= np.mean(y_estimated_validation - validation_data.loc[:,"Cm"].to_numpy()),
            mean_data=np.mean(validation_data.loc[:,"Cm"].to_numpy()),
            model_order=polynomial_degree, 
            settype = "own_validation")
        
        processor.store_RMSE(RMSE_error= special_validation_rmse,
            mean_error= np.mean((y_estimated_validation_special -special_val_data.loc[:,"Cm"].to_numpy())[points_in_simplex_special_validation] ),
            mean_data=np.mean(special_val_data.loc[:,"Cm"].to_numpy()),
            model_order=polynomial_degree,
            settype = "special_validation")



       
    
    # Plot training set on the simplex
    ax1 = Plot.plot_simplices(vertices,[simplex], annotate= False,vertices_color='r')
    Plot.overlay_scatter(ax1,train_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())
    ax1.set_xlabel(r"$\alpha$ [rad]")
    ax1.set_ylabel(r"$\beta$ [rad]")
    ax1.set_title(f"Training set overlayed on the simplex ")
    plt.tight_layout()

    # Plot validation set on the simplex
    ax2 = Plot.plot_simplices(vertices,[simplex], annotate= False,vertices_color='r')
    Plot.overlay_scatter(ax2,validation_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())
    ax2.set_xlabel(r"$\alpha$ [rad]")
    ax2.set_ylabel(r"$\beta$ [rad]")
    ax2.set_title(f"Validation set overlayed on the simplex ")

    plt.tight_layout()




    # make model order vs rmse plot
    all_results_list = []
    sigmas = []
    for model_order in polynomial_degrees:
        b_coefficients, b_coefficients_cov, rmse_own_val, rmse_spec_val, training_error = processor.load_results("results2", model_order )
        
        variances = np.sqrt(np.diag(b_coefficients_cov))
        all_results_list.append([model_order,rmse_own_val[0],rmse_spec_val[0], training_error[0]])
        sigmas.append([np.mean(variances), np.max(variances)])

    
    polynomial_degrees = [result[0] for result in all_results_list]
    rmse_own_val = [result[1] for result in all_results_list]
    rmse_spec_val= [result[2] for result in all_results_list]
    training_error= [result[3] for result in all_results_list]
    
    fig, ax = plt.subplots(1,1)
    ax.plot(polynomial_degrees,rmse_own_val, label = 'Validation set')        
    ax.plot(polynomial_degrees,rmse_spec_val, label = 'Special Validation set')
    ax.plot(polynomial_degrees,training_error, label = 'Training set')
    ax.set_xlabel( 'Model order')
    ax.set_ylabel('RMSE')
    ax.set_ylim([0,0.03])
    ax = Plot.xlims(ax, polynomial_degrees)
    ax.set_xticks(polynomial_degrees)
    Plot.add_grid(ax)
    plt.legend()
    plt.tight_layout()
    
    fig, ax = plt.subplots(1,1)
    ax.semilogy(polynomial_degrees,[sigma[1] for sigma in sigmas], label = 'Max relative uncertainty')  
    ax.semilogy(polynomial_degrees,[sigma[0] for sigma in sigmas], label = 'Mean relative uncertainty')        
    ax.set_xlabel( 'Model order')
    ax.set_ylabel('Relative uncertainty')

    ax.set_xticks(polynomial_degrees)
    ax.set_xlim([1,14])
    Plot.add_grid(ax)
    plt.ylim([1e-3,5])
    plt.legend()
    plt.tight_layout()

    plt.show()