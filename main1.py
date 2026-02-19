from src import Loader , DataProccesser, IEKF, NLSystem, Plotter, LSE
from src.Validation import rmse, relative_rmse, evaluate_residual_error
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np 
from numpy import linalg as la
import time
import os


def f_initial(t,x,u_dot:np.ndarray):
        return np.array([[1,0,0],[0,1,0],[0,0,1],[0,0,0]]) @ u_dot
    
    
def output_equation_initial(x):
        u,v,w,c_a_up = x
        
        alpha_m = np.arctan2(w,u) * (1 + c_a_up)
        beta_m = np.arctan2(v, np.sqrt(u*u + w* w))
        velocity_m = np.sqrt(u*u + v*v + w*w)
        
        return np.array([alpha_m, beta_m, velocity_m])
    

def polynomial_for_LSE(x, max_order):
    alpha, beta = x[0], x[1]
    A = []

    # Loop over total degree d = i + j
    for d in range(max_order + 1):
        # For each d, generate terms alpha^i * beta^(d-i)
        # in order i = 0..d  (so beta powers go down, alpha powers go up)
        for i in range(d + 1):
            j = d - i
            A.append((alpha ** i) * (beta ** j))

    return A

                             
def post_processing(KF_measurement: np.ndarray, C_alpha_up: float):
        aerodynamics_states = KF_measurement
        aerodynamics_states[:,0] = KF_measurement[:,0]/ (1+ C_alpha_up)
        return aerodynamics_states

def run_IEKF(data, input_columns, measurement_columns, system, x0, P_0_0):
    #initialize data storage matrices
    
    N_datapoints = data.shape[0]
    
    KF_x = np.zeros((N_datapoints,len(x0))) # [u,v,w,C_alpha_up]
    
    
    KF_measurement = np.zeros((N_datapoints,len(measurement_columns))) #[alpha_m, beta_m, V_m]
    variance_states = np.zeros((N_datapoints,len(x0)))
    variance_states[0,:] = np.diag(P_0_0)
    cov_alpha_C_alpha = np.zeros(N_datapoints)
  
    
    
    Kfilter = IEKF(x0 = x0,
                   dt = 0.01,
                   system=system,
                   cov_estimation_error= P_0_0,
                   epsilon= 1e-3,
                   max_iter=1500)
    Kfilter.discretize_system()
    Kfilter.get_algebraic_Hx()

    #kalman filter to get the states and expected measurements 
    #KF_x and KF_measurement which will be used in post processing
    #to get alpha, beta, velocity 
    
    N_iterations = np.zeros(N_datapoints)
    t_start = time.time()
    print(f"Starting IEKF: cuttof epsilon {Kfilter.epsilon}, max iterations {Kfilter.max_iter}")
    for step in range(N_datapoints):
        z = data.iloc[step,measurement_columns].to_numpy()
        uk = data.iloc[step,input_columns].to_numpy()
        
        KF_x[step,:], KF_measurement[step,:], n_iter = Kfilter.step_IEKF(z, uk,step * 0.01)
        variance_states[step,:] = Kfilter.get_estimated_variances()
        cov_alpha_C_alpha[step] = Kfilter.get_cov_alpha_c_alpha()

        N_iterations[step] = n_iter
        
        update_every = 20  #seconds
        
        if step % (update_every * 100) ==0 and step >0:
            iterations = N_iterations[(step - update_every * 100) :step]
            print(f"Running IEKF: t= {step*0.01} s, time elapsed = {time.time() - t_start:.2f} s, [avg max] iterations= [{iterations.mean():.1f}, {iterations.max():.1f}] ")
            
    
    # Kfilter.calculate_Hx()
    
    #post processing 
    #get last estimate of C_alpha_up because it has converged there
    aerodynamics_states =  post_processing(KF_measurement= KF_measurement, C_alpha_up=KF_x[-1,3]) 
    filtered_data = pd.DataFrame(np.array([data.iloc[:,0].to_numpy(),aerodynamics_states[:,0], aerodynamics_states[:,1],aerodynamics_states[:,2]]).T, columns =   ['Cm', 'alpha (rad)', "beta (rad)", "V (m/s)"])
    
    ##plotting
    Plot = Plotter()    
    Plot.plot_raw_data(data)

    Plot.plot(cov_alpha_C_alpha, headers= 'Covariance alpha, C_alpha_up')
    Plot.plot_estimated_states(KF_x, variance_states)    
    Plot.plot_estimated_measurements(KF_measurement)
    Plot.compare_measurements(aerodynamics_states,data, Corrected= True)
    Plot.plot_variance(variance_states, KF_x)
    
    Plot.plot_iterations(N_iterations)#, headers= r'Number of IEKF iterations per time step with $\epsilon$': + f"{Kfilter.epsilon} and max iterations: {Kfilter.max_iter}")
    
    return filtered_data
    

def run_model_order_LSE(model_order: int,
                    train_data: pd.DataFrame,
                    validation_data: pd.DataFrame,
                    polynomial_for_LSE: callable,
                    loader: Loader,
                    plotter: Plotter,
                    processor: DataProccesser,
                    SAVINGRESULTS: bool):
            # Train the OLS estimator
            print(f"\n\nModel order: {model_order}")
            estimator = LSE( state_data = train_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy(),
                             measurement_data= train_data.loc[:,"Cm"].to_numpy(),
                             model_order= model_order)
            theta, parameter_covariance = estimator.train(P=polynomial_for_LSE)


            # training error
            training_error = estimator.calculate_training_error()
            rmse_training = np.sqrt(np.mean(training_error**2))
            relative_uncertainty = np.abs(np.sqrt(np.diag(parameter_covariance))/theta.flatten())

            print(f'----------\n Training set')
            print(f'RMSE: { rmse_training:.4f}',
                  f'theta_uncertainty: { 1 / (theta @ la.inv(parameter_covariance) @ theta)} ',
                   f'\nmax rel uncertainty: {np.max(relative_uncertainty):.5f}',
                  f'avg rel uncertainty: {np.mean(np.abs(relative_uncertainty)):.5f}')
            

            # validation set
            y_estimated_own = estimator.predict(x=validation_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())
            y_true_own_val = validation_data.loc[:,"Cm"].to_numpy()
            validation_prediction_error = rmse(y_estimated_own, y_true_own_val)
            
            (validation_prediction_error,
             validation_relative_error, 
             validation_mean_residual) =  evaluate_residual_error(y_estimated_own, 
                                                                  validation_data.loc[:,"Cm"].to_numpy() )
            
            print(f'----------\n Own Validation set')
            print(f'RMSE: {validation_prediction_error:.5f}', 
                  f' relative rmse:{ 100* validation_relative_error:.2f} % 0',
                  f' Mean error: {validation_mean_residual:.5f}')
            
            
            # special validation set error
            special_validation_data = loader.load_validation_data()
            y_estimated_special = estimator.predict(
                x=special_validation_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy()
            )

            y_true_special = special_validation_data.loc[:,"Cm"].to_numpy()
            (special_prediction_error,
            special_relative_error,
            special_mean_residual) = evaluate_residual_error(
                y_estimated_special,
                y_true_special
            )

            print(f'----------\n Special Validation set')
            print(f'RMSE: {special_prediction_error:.5f}', 
                f' relative rmse:{ 100* special_relative_error:.2f} % 0',
                f' Mean error: {special_mean_residual:.5f}')
            # Plot the 3d surfaces
            plt.close('all')
            plotter.plot_3d_surface_with_point(special_validation_data.iloc[:,1],special_validation_data.iloc[:,2],y_true_special,fignum=9,
                                               title=r"True $C_m$ (Special validation set)",
                                               xlabel= r'$\alpha $ [rad]',
                                               ylabel= r'$\beta$ [rad]',
                                               zlabel=r"$C_m$")
            
            plotter.plot_3d_surface_with_point(validation_data.iloc[:,1],validation_data.iloc[:,2],y_estimated_own,fignum=10,
                                               title=r'Estimated $C_m$ ' +f"with model order {model_order} (validation set)",
                                               xlabel= r'$\alpha $ [rad]',
                                               ylabel= r'$\beta$ [rad]',
                                               zlabel=r"$C_m$")
            

            
            plotter.plot_3d_surface_with_point(special_validation_data.iloc[:,1],special_validation_data.iloc[:,2],y_estimated_special,fignum=11,
                                               title=r'Estimated $C_m$ ' +f"with model order {model_order} (Special validation set)",
                                               xlabel= r'$\alpha$ [rad]',
                                               ylabel= r'$\beta$ [rad]',
                                               zlabel=r"$C_m$")
            
            plotter.plot_3d_surface_with_point(special_validation_data.iloc[:,1],special_validation_data.iloc[:,2],y_estimated_special - y_true_special,fignum=12,
                                               title=r'$C_m$ error ' +f"with model order {model_order} (Special validation set)",
                                               xlabel= r'$\alpha$ [rad]',
                                               ylabel= r'$\beta$ [rad]',
                                               zlabel=r'$\epsilon$')
            
            plotter.plot_3d_surface_with_point(validation_data.iloc[:,1],validation_data.iloc[:,2],y_estimated_own - validation_data.iloc[:,0],fignum=13,
                                               title=r'$C_m$ error ' +f"with model order {model_order} (validation set)",
                                               xlabel= r'$\alpha $ [rad]',
                                               ylabel= r'$\beta$ [rad]',
                                               zlabel=r'$\epsilon$')        
            

            # Make covariance matrix plot
            plotter.plot_covariance_imshow(parameter_covariance, color_bar_name= r'$\sigma_{ij}^2$')
            plotter.plot_covariance_imshow(parameter_covariance, 
                                        transformation=lambda C: C / np.outer(np.sqrt(np.diag(C)), np.sqrt(np.diag(C))),
                                        color_bar_name=r'$K_{ij}$')
            plotter.autocorrelation_func(y_estimated_own -y_true_own_val )
            
            
                #store results
            if SAVINGRESULTS:

                result_path = processor.get_storage_location(model_order)
                processor.store_parameters(theta, parameter_covariance, model_order)
                processor.store_RMSE(RMSE_error= rmse_training,
                        mean_error= np.mean(training_error),
                        mean_data= np.mean(train_data.iloc[:,0].to_numpy()),
                        model_order= model_order,
                        settype = 'training_data')
                processor.store_RMSE(RMSE_error=validation_prediction_error,
                        mean_error= np.mean(y_estimated_own- y_true_own_val),
                        mean_data=np.mean(y_true_own_val),
                        model_order=model_order,
                        settype="own_validation")

                processor.store_RMSE(RMSE_error=special_prediction_error,
                        mean_error= np.mean(y_estimated_special- y_true_special),
                        mean_data=np.mean(y_true_special),
                        model_order=model_order,
                        settype="special_validation")



                plt.figure(9)
                plt.savefig(os.path.join(result_path, f"true_validation_set_order_{model_order}.pdf"))

                plt.figure(10)
                plt.savefig(os.path.join(result_path, f"estimated_own_validation_order_{model_order}.pdf"))

                plt.figure(11)
                plt.savefig(os.path.join(result_path, f"estimated_special_validation_order_{model_order}.pdf"))
                
                plt.figure(12)
                plt.savefig(os.path.join(result_path, f"error_special_validation_order_{model_order}.pdf"))
                
                plt.figure(13)
                plt.savefig(os.path.join(result_path, f"error_validation_order_{model_order}.pdf"))

                plt.figure(14)
                plt.savefig(os.path.join(result_path, f"covariance_matrix_order_{model_order}.pdf"))
                
                plt.figure(15)
                plt.savefig(os.path.join(result_path, f"correlation_matrix_order_{model_order}.pdf"))

                plt.figure(16)
                plt.savefig(os.path.join(result_path, f"autocorrelation_order_{model_order}.pdf"))


if __name__ == "__main__":

    # booleans
    RUNIEKF = True    
    RUNLSE = True
    SAVINGRESULTS = True
    
    selected_model = 3
    
    
    #define varnames such that I don't need to type them everytime
    headers = ['Cm','alpha_m (rad)', 'beta_m (rad)', 'V_m (m/s)', "u_dot (m/s^2)", "v_dot (m/s^2)", "w_dot (m/s^2)"]
    

    #Simulation parameters
    sampling_frequency = 100

    std_pos = 5
    P_0_0 =  np.diag([std_pos,std_pos,std_pos,4])**2 #inital covariance matrix for IEKF
    x0 = np.array([140,1,1,1]) #estimated initial state
    
    #LSE estimator parameters 
    model_orders = range(1,13) #polynomial model order. 
    ignore_time= 6 #ignore some time at start cuz IEKF hasn't converged
    training_percentage = 0.5 # minimum percentage to check 
    training_sections = [4,6]

    
    #Noise matrices
    Q  = np.diag([1e-3, 1e-3, 1e-3, 0])**2 
    R = np.diag([1.5e-3, 1.5e-3, 1])**2 
    
    #Initialize Utility Classes
    processor = DataProccesser('results1')
    loader = Loader(data_location="data")  
    plotter = Plotter()  
    system_initial = NLSystem(f = f_initial, 
                      h = output_equation_initial, 
                      G =np.eye(4),
                      Q = Q,
                      R = R)

    
    data = loader.load_raw_training_data()

    if RUNIEKF:
        result_data = run_IEKF(
            data=data,
            input_columns=[4,5,6],
            measurement_columns= [1,2,3],
            system=system_initial,
            x0=x0,
            P_0_0=P_0_0)
        loader.dump_KF_filtered_data(result_data)
        print(f'Kalman filter run and results saved in {loader.filtered_training_data_location}')
        # plt.show()
        
        
    #preprocessing of data for LSE
    KF_filtered_data = loader.load_KF_Data()
    train_data, validation_data = processor.pre_process(KF_filtered_data, 
                                                        start_index= ignore_time * sampling_frequency, 
                                                        training_percentage=  training_percentage,
                                                        training_segments= training_sections
                                                        )

    # visualizing the data
    fig,ax = plt.subplots(1,1)
    plotter.plot_domain(train_data['alpha (rad)'], train_data['beta (rad)'], ax, xlabel=r'$\alpha$ [rad]',ylabel= r'$\beta$ [rad]', title='Training set Domain')
    plt.savefig('results1/training_set_domain.pdf')
    fig,ax = plt.subplots(1,1)
    plotter.plot_domain(validation_data['alpha (rad)'], validation_data['beta (rad)'], ax, xlabel=r'$\alpha$ [rad]',ylabel= r'$\beta$ [rad]', title='Validation set Domain')
    plt.savefig('results1/validation_set_domain.pdf')

    #Least square estimation
    for model_order in model_orders:
        if not RUNLSE:
            break
        run_model_order_LSE(model_order, train_data, validation_data, polynomial_for_LSE, loader, plotter, processor, SAVINGRESULTS)
    
    # run selected model for visualisation
    run_model_order_LSE(selected_model, train_data, validation_data, polynomial_for_LSE, loader, plotter, processor, False)

    
    # patches to visualize the datasets
    training_vspan = []
    validation_vspan = []
    corrupted_data = []

    cleaned_data = pd.concat([train_data, validation_data])
    for i in range(cleaned_data['section'].max()+1):#7 segments 
        local_data = cleaned_data[cleaned_data['section'] == i]['original_idx']
        if i in training_sections:
            training_vspan.append((min(local_data), max(local_data)))
        else:
            validation_vspan.append((min(local_data), max(local_data)))

        corrupted_data.extend([min(local_data), max(local_data)])

    corrupted_data = corrupted_data[1:-1]

    corrupted_data = [(corrupted_data[i], corrupted_data[i+1])  for i in range(0,len(corrupted_data),2)]
    ignored_section = (0, min(corrupted_data[0][0], training_vspan[0][0],validation_vspan[0][0]))
    ax = plotter.plot(data.loc[:,'Cm'])

    # make the visualisation of the dataset split
    opacity = 0.3
    ax.axvspan(ignored_section[0],ignored_section[1], color = 'tab:red', alpha= opacity, label ='Removed data')
    ax = plotter.vspans(ax,training_vspan, 'Training set', color ='tab:green', alpha = opacity)
    ax = plotter.vspans(ax,validation_vspan, 'Validation set', color ='tab:gray', alpha = opacity)
    ax = plotter.vspans(ax,corrupted_data,color ='tab:red', alpha = opacity, )
    ax.plot(data.index, np.zeros(len(data.index)), color = 'r', label ='Cutoff')
    ax.set_xticks([i * 100 for i in range(0, 110, 20)], labels=[str(i) for i in range(0, 110, 20)])
    plotter.xlims(ax,data.index)
    ax.set_xlabel(f"t [s]")
    ax.set_ylabel(r'$C_m$')
    plt.legend(loc = 'center right')
    plt.tight_layout()


    # make model order vs rmse plot
    rmse_list = []
    sigmas = []
    for model_order in model_orders:
        theta, covariance, rmse_own_val, rmse_spec_val, training_error = processor.load_results("results1", model_order )
        variances = np.abs(np.sqrt(np.diag(covariance))/theta.to_numpy().flatten())
            
        sigmas.append([np.mean(variances), np.max(variances)])
        rmse_list.append([model_order,rmse_own_val[0],rmse_spec_val[0], training_error[0]])
    
    
    model_orders = [result[0] for result in rmse_list]
    rmse_own_val = [result[1] for result in rmse_list]
    rmse_spec_val= [result[2] for result in rmse_list]
    training_error= [result[3] for result in rmse_list]
    
    fig, ax = plt.subplots(1,1)
    ax.plot(model_orders,rmse_own_val,   label = 'Validation set')        
    ax.plot(model_orders,rmse_spec_val,  label = 'Special Validation set')
    ax.plot(model_orders,training_error, label = 'Training set')
    ax.set_xlabel( 'Model order')
    ax.set_ylabel('RMSE')
    plt.ylim([0,0.03])
    ax = plotter.xlims(ax, model_orders)
    ax.set_xticks(model_orders)
    plotter.add_grid(ax)
    plt.legend()
    plt.tight_layout()
    

    # Relative Uncertainty plotting 
    max_rel_uncertainty = [sigma[1] for sigma in sigmas]
    max_rel_uncertainty = [sigma[1] for sigma in sigmas]

    fig, ax = plt.subplots(1,1)
    ax.plot(model_orders,[abs(sigma[1]) for sigma in sigmas], label = 'Max relative uncertainty')  
    ax.plot(model_orders,[abs(sigma[0]) for sigma in sigmas], label = 'Mean relative uncertainty')        
    ax.set_xlabel( 'Model order')
    ax.set_ylabel('Relative uncertainty')

    ax.set_xticks(model_orders)
    ax.set_xlim([1,8])
    plotter.add_grid(ax)
    plt.ylim([0,2])
    plt.legend()
    plt.tight_layout()

    plt.show()

    
    
   
    
    