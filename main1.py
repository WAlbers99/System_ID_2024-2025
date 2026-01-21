from src import Loader , DataProccesser, IEKF, NLSystem, Plotter, LSE
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np 
import time
import os


def f_initial(t,x,u_dot:np.ndarray):
        return np.array([[1,0,0],[0,1,0],[0,0,1],[0,0,0]]) @ u_dot
    
def f_known_upwash(t,x,u_dot:np.ndarray):
        return np.array([[1,0,0],[0,1,0],[0,0,1]]) @ u_dot
    
def output_equation_initial(x):
        u,v,w,c_a_up = x
        
        alpha_m = np.arctan2(w,u) * (1 + c_a_up)
        beta_m = np.arctan2(v, np.sqrt(u*u + w* w))
        velocity_m = np.sqrt(u*u + v*v + w*w)
        
        return np.array([alpha_m, beta_m, velocity_m])
    

def polynomial_for_LSE(x, max_order):
    alpha, beta = x[0], x[1]
    A = []

    for total_degree in range(max_order + 1):
        for i in range(total_degree + 1):
            j = total_degree - i
            term = (alpha ** i) * (beta ** j)
            A.append(term)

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
    

def rmse(x:np.ndarray,y:np.ndarray):
        assert x.shape == y.shape

        return np.sqrt(np.mean( (x-y)* (x-y)))

def relative_rmse(x:np.ndarray, y:np.ndarray):
     
     assert x.shape == y.shape
     return np.sqrt(np.mean( ((x- y)/ y)**2 ))

if __name__ == "__main__":

    # booleans
    RUNIEKF = False    
    RUNLSE = False
    SAVINGRESULTS = False
    
    
    #define varnames such that I don't need to type them everytime
    headers = ['Cm','alpha_m (rad)', 'beta_m (rad)', 'V_m (m/s)', "u_dot (m/s^2)", "v_dot (m/s^2)", "w_dot (m/s^2)"]
    

    #Simulation parameters
    sampling_frequency = 100

    std_pos = 5
    P_0_0 =  np.diag([std_pos,std_pos,std_pos,4])**2 #inital covariance matrix for IEKF
    x0 = np.array([150,0,0,0]) #estimated initial state
    
    #LSE estimator parameters 
    model_orders = range(2,20) #polynomial model order. 
    ignore_time= 3 #ignore some time at start cuz IEKF hasn't converged
    training_percentage = 0.5
    
    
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

    
    
    if RUNIEKF:
        data = loader.load_raw_training_data()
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
                                                        start_index=ignore_time *sampling_frequency, 
                                                        training_percentage=  training_percentage,
                                                        training_segments= [0,2,3,6]
                                                        )


    #Least square estimation
    for model_order in model_orders:
        if not RUNLSE:
            break
        print(f"\n\nModel order: {model_order}")
        estimator = LSE( state_data = train_data.iloc[:,1:3].to_numpy(),
                         measurement_data= train_data.iloc[:,0].to_numpy(),model_order= model_order)
        theta, parameter_covariance = estimator.train(P=polynomial_for_LSE)
        training_error = estimator.calculate_training_error()
        rmse_training = np.sqrt(np.mean(training_error**2))
        
        print(f'----------\n Training set')
        print(f'RMSE: { rmse_training:.4f}')
        
        y_estimated_own = estimator.predict(x=validation_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())
        y_true_own_val = validation_data.loc[:,"Cm"].to_numpy()
        prediction_error_validation = rmse(y_estimated_own, y_true_own_val)
        
        print(f'----------\n Own Validation set')
        print(f'RMSE: {prediction_error_validation:.5f}', f' relative rmse:{ 100* relative_rmse(y_estimated_own, y_true_own_val):.2f} % ')
        
        special_validation_data = loader.load_validation_data()
        y_estimated_special = estimator.predict(x=special_validation_data.loc[:,["alpha (rad)", "beta (rad)"]].to_numpy())
        y_true_special = special_validation_data.loc[:,"Cm"].to_numpy()
        prediction_error_special_validation = rmse(y_estimated_special, y_true_special)
        print(f'----------\n Special Validation set')
        print(f'RMSE: {prediction_error_special_validation:.5f}', f'relative rmse: { 100* relative_rmse(y_estimated_special, y_true_special):.2f} % ')
        
        
        plt.close('all')
        plotter.plot_3d_surface_with_point(validation_data.iloc[:,1],validation_data.iloc[:,2],y_true_own_val,fignum=9,title="True Cm LSE",
                                           xlabel= r'$\alpha $',
                                           ylabel= r'$\beta$',
                                           zlabel=r"$C_m$")
        
        
        plotter.plot_3d_surface_with_point(validation_data.iloc[:,1],validation_data.iloc[:,2],y_estimated_own,fignum=10,
                                           title=f"Estimated Cm with model order {model_order} (validation set)",
                                           xlabel= r'$\alpha $',
                                           ylabel= r'$\beta$',
                                           zlabel=r"$C_m$")
        
        plotter.plot_3d_surface_with_point(special_validation_data.iloc[:,1],special_validation_data.iloc[:,2],y_estimated_special,fignum=11,
                                           title=f"Estimated Cm with model order {model_order} (special validation set)",
                                           xlabel= r'$\alpha $',
                                           ylabel= r'$\beta$',
                                           zlabel=r"$C_m$")
        
        # plotter.plot_3d_surface_with_point(special_validation_data.iloc[:,1],special_validation_data.iloc[:,2],special_validation_data.iloc[:,0],fignum=50,
        #                                    title=f"Estimated Cm with model order {model_order} (special validation set)",
        #                                    xlabel= r'$\alpha $',
        #                                    ylabel= r'$\beta$',
        #                                    zlabel=r"$C_m$")
        
        
        #store results
        result_path = processor.get_storage_location(model_order)
        processor.store_parameters(theta, parameter_covariance, model_order)
        processor.store_RMSE(rmse_training,np.mean(train_data.iloc[:,0].to_numpy()),model_order,'training_data')
        processor.store_RMSE(prediction_error_validation,np.mean(y_true_own_val), model_order, "own_validation")
        processor.store_RMSE(prediction_error_special_validation,np.mean(y_true_special), model_order, "special_validation")
        
        # plt.show
        
        if SAVINGRESULTS:
            plt.figure(9)
            plt.savefig(os.path.join(result_path, "true_validation_set.png"))

            plt.figure(10)
            plt.savefig(os.path.join(result_path, "estimated_own_validation.png"))

            plt.figure(11)
            plt.savefig(os.path.join(result_path, "estimated_special_validation.png"))

        

        #RMSE list is form [model order, rmse own validation set, rmse special validation set]
    rmse_list = []
    for model_order in range(2,20):
        _,_, rmse_own_val, rmse_spec_val, training_error = processor.load_results("results1", model_order )
        rmse_list.append([model_order,rmse_own_val[0],rmse_spec_val[0], training_error[0]])
    
    
    model_orders = [result[0] for result in rmse_list]
    rmse_own_val = [result[1] for result in rmse_list]
    rmse_spec_val= [result[2] for result in rmse_list]
    training_error= [result[3] for result in rmse_list]
    
    plt.figure()
    plt.plot(model_orders,rmse_own_val, label = 'Validation set')        
    plt.plot(model_orders,rmse_spec_val, label = 'Special Validation set')
    plt.plot(model_orders,training_error, label = 'Training set')
    plt.xlabel( 'Model order')
    plt.ylabel('RMSE')
    plt.ylim([0,0.2])
    plt.xticks(model_orders)
    plt.legend()
    
    
    #print(rmse_list)
    # plt.figure()
    # plt.plot(y_true_own_val, label = 'True')
    # plt.plot(y_estimated_own, label= 'prediction')
    # plt.ylabel("Cm")
    # plt.legend()
        
    
    #plotter.plot_3d_surface_with_point(validation_data.iloc[:,1],validation_data.iloc[:,2],y_true_own_val,fignum=9,title="True Cm")
    #plotter.plot_3d_surface_with_point(validation_data.iloc[:,1],validation_data.iloc[:,2],y_estimated_own,fignum=10,title="Estimated Cm")
#
    plt.show()

    #print(f'Parameter vector: {theta}')
    #print(parameter_covariance)
    
    #print(theta)
    #print(P)
    #plt.imshow( parameter_covariance)
    #plt.colorbar()
    #plt.show()
    #
 


    
    #plt.show()
    
    
   
    
    