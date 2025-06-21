from src.Simplex import SimplexGrid, SimplexPoly, SimplexSpline
from src import Plotter,Loader , DataProccesser, validation


import numpy as np
from matplotlib import pyplot as plt



    
if __name__ == "__main__":
        #parameters
        ignore_time= 3 #ignore some time at start cuz IEKF hasn't converged
        training_percentage = 0.6
        sampling_frequency = 100
        Nx = 2
        Ny = 2
        polynomial_degree = 10
        continuity_order = 3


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

        #first make standard rectangular grid
        vertices = SimplexGrid.make_grid(mins=[-0.2,-0.2],
                             maxs= [0.75,0.2],
                             N_intervals= [Nx,Ny])
        simplices = SimplexGrid.triangulate_grid(Nx,Ny)

        B_coefficient_locations, B_names = SimplexPoly.location_B_coefficients(vertices,simplices,polynomial_degree,)


        #remove simplices which have no data in both datasets.
        I_map1, _ = SimplexSpline.tsearchn(KF_filtered_data.iloc[:,1:3].to_numpy(),vertices,simplices)
        I_map2, _ = SimplexSpline.tsearchn(special_val_data.iloc[:,1:3].to_numpy(),vertices,simplices)
        simplices_with_no_data = np.setdiff1d(np.arange(simplices.shape[0]), np.concatenate((I_map1,I_map2),axis = 0))
        simplices = np.delete(simplices,simplices_with_no_data,axis=0)
        ax = Plot.plot_simplices(vertices,simplices,show_vertices=True, fignum= 0)
        Plot.overlay_scatter(ax,KF_filtered_data.iloc[:,1:3].to_numpy(),I_map1)


        simplex_connections = SimplexGrid.find_adjacent_simplices(simplices)

        estimator, param_covariance, training_variance = SimplexSpline.Make_B_spline(data =train_data.iloc[:,1:3].to_numpy(),
                                Y = train_data.iloc[:,0].to_numpy(),
                                vertices = vertices,
                                simplices = simplices,
                                connected_simplices = simplex_connections,
                                continuity_order = continuity_order,
                                polynomial_degree = polynomial_degree,
                                method = 2)
    
        y_estimated_training = estimator(train_data.iloc[:,1:3].to_numpy())
        training_rmse, training_rmse_percentage, _ = validation.evaluate_residual_error(y_estimated_training,train_data.iloc[:,0].to_numpy())
        print(f'Model order: {polynomial_degree}, training relative error: {round(training_rmse_percentage,2)}%')
        
        Plot.plot_3d_surface_with_point(train_data.iloc[:,1],train_data.iloc[:,2],train_data.iloc[:,0], fignum=3,
                                        title= "True data",
                                        xlabel= r'$\alpha $',
                                        ylabel= r'$\beta$',
                                        zlabel=r"C_m")
        Plot.plot_3d_surface_with_point(train_data.iloc[:,1],train_data.iloc[:,2],y_estimated_training, fignum=2,
                                        title= "Predicted data",
                                        xlabel= r'$\alpha $',
                                        ylabel= r'$\beta$',
                                        zlabel=r"C_m")
        
        validation.SplineValidation.autocorrelation(y_estimated_training,0.95,10)
        validation.SplineValidation.B_coefficient_bounds(train_data.iloc[:,0].to_numpy(),y_estimated_training, estimator.coefficients,
                                                         degree= polynomial_degree,continuity_order= continuity_order,fignum=12)
        validation.SplineValidation.B_coefficient_variance_1dplot(estimator.variance,
                                                         degree= polynomial_degree,continuity_order= continuity_order,fignum=13)
        validation.SplineValidation.residual_1d_plot(train_data.iloc[:,0].to_numpy() -y_estimated_training,
                                                         degree= polynomial_degree,continuity_order= continuity_order,fignum=14)
        #Plot.overlay_multi_indices(ax,B_coefficient_locations,len(simplices),B_names)
        plt.show()