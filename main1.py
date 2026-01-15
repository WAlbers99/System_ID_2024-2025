from src import Loader , DataProccesser, IEKF, NLSystem, Plotter, LSE
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np 
import os


def f_NL_func(t,x,u_dot:np.ndarray):
        return np.array([[1,0,0],[0,1,0],[0,0,1],[0,0,0]]) @ u_dot
    
def output_equation(x):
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

def run_IEKF(data, system, x0, P_0_0):
    #initialize data storage matrices
    KF_x = np.zeros((len(data),4)) # [u,v,w,C_alpha_up]
    KF_measurement = np.zeros((len(data),3)) #[alpha_m, beta_m, V_m]
    variance_states = np.zeros((len(data),4))
    variance_states[0,:] = np.diag(P_0_0)
    cov_alpha_C_alpha = np.zeros(len(data))
  
    
    Kfilter = IEKF(x0 = x0,
                   dt = 0.01,
                   system=system,
                   cov_estimation_error= P_0_0,
                   epsilon= 1e-4,
                   max_iter=400)
    Kfilter.discretize_system()
    Kfilter.get_algebraic_Hx()

    #kalman filter to get the states and expected measurements 
    #KF_x and KF_measurement which will be used in post processing
    #to get alpha, beta, velocity 
    for step in range(len(data)):
        z = data.iloc[step,1:4].to_numpy()
        uk = data.iloc[step,4:7].to_numpy()
        
        KF_x[step,:], KF_measurement[step,:] = Kfilter.step_IEKF(z, uk)
        variance_states[step,:] = Kfilter.get_estimated_variances()
        cov_alpha_C_alpha[step] = Kfilter.get_cov_alpha_c_alpha()
    
    
    #post processing 
    #get last estimate of C_alpha_up because it has converged there
    aerodynamics_states =  post_processing(KF_measurement= KF_measurement, C_alpha_up=KF_x[-1,3]) 
    filtered_data = pd.DataFrame(np.array([data.iloc[:,0].to_numpy(),aerodynamics_states[:,0], aerodynamics_states[:,1],aerodynamics_states[:,2]]).T, columns =   ['Cm', 'alpha (rad)', "beta (rad)", "V (m/s)"])
    #filtered_data = pd.DataFrame(np.array([data.iloc[:,0].to_numpy(),KF_measurement[:,0],KF_measurement[:,1],KF_measurement[:,2]]).T, columns = ['Cm', 'alpha (rad)', "beta (rad)", "V (m/s)"])
    # loader.dump_KF_filtered_data(filtered_data)
    
    ##plotting
    Plot = Plotter()    
    Plot.plot_raw_data(data)

    Plot.plot(cov_alpha_C_alpha, headers= 'Covariance alpha, C_alpha_up')
    Plot.plot_estimated_states(KF_x, variance_states)    
    Plot.plot_estimated_measurements(KF_measurement)
    Plot.compare_measurements(aerodynamics_states,data, Corrected= True)
    Plot.plot_variance(variance_states, np.diag(Q))
    
    plt.show()
    return
    

def rmse(x:np.ndarray,y:np.ndarray):
        return np.sqrt(np.mean( (x-y)* (x-y)))

if __name__ == "__main__":

    #define varnames such that I don't need to type them everytime
    headers = ['Cm','alpha_m (rad)', 'beta_m (rad)', 'V_m (m/s)', "u_dot (m/s^2)", "v_dot (m/s^2)", "w_dot (m/s^2)"]
    

    #Simulation parameters
    sampling_frequency = 100
    RunIEKF = True    
    RunLse = False
    std_pos = 10
    P_0_0 =  np.diag([std_pos**2,std_pos**2,std_pos**2,4]) #inital covariance matrix for IEKF
    x0 = np.array([150,1,1,-0.3]) #estimated initial state
    
    #LSE estimator parameters 
    model_orders = range(1,20) #polynomial model order. 
    ignore_time= 3 #ignore some time at start cuz IEKF hasn't converged
    training_percentage = 0.5
    
    
    #Noise matrices
    Q  = np.diag([1e-3, 1e-3, 1e-3, 0])
    R = np.diag([1.5e-3, 1.5e-3, 1])
    
    #Initialize Utility Classes
    processor = DataProccesser('results1')
    loader = Loader(data_location="data")  
    plotter = Plotter()  
    system = NLSystem(f = f_NL_func, 
                      h = output_equation, 
                      G =np.eye(4),
                      Q = Q,
                      R = R)
    
    if RunIEKF:
        data = loader.load_raw_training_data()
        run_IEKF(data,system,x0,P_0_0)
        print(f'Kalman filter run and results saved in {loader.filtered_training_data_location}')
        plt.show()
    #preprocessing of data for LSE
    KF_filtered_data = loader.load_KF_Data()
    train_data, validation_data = processor.pre_process(KF_filtered_data, 
                                                        start_index=ignore_time *sampling_frequency, 
                                                        training_percentage=  training_percentage )

    if not RunLse:
        exit(0)
    #Least square estimation
    for model_order in model_orders:
        estimator = LSE( state_data = train_data.iloc[:,1:4].to_numpy(),
                         measurement_data= train_data.iloc[:,0].to_numpy(),model_order= model_order)
        theta, parameter_covariance = estimator.train(P=polynomial_for_LSE)
        
        y_estimated_own = estimator.predict(x=validation_data.iloc[:,1:4].to_numpy())
        y_true_own_val = validation_data.iloc[:,0].to_numpy()
        prediction_error_validation = rmse(y_estimated_own, y_true_own_val)
        print(f' Own Validation set')
        print(prediction_error_validation, f'{ np.abs(prediction_error_validation/np.mean(y_true_own_val))*100} % ')
        
        special_validation_data = loader.load_validation_data()
        y_estimated_special = estimator.predict(x=special_validation_data.iloc[:,1:4].to_numpy())
        y_true_special = special_validation_data.iloc[:,0].to_numpy()
        prediction_error_special_validation = rmse(y_estimated_special, y_true_special)
        print(f' Special Validation set')
        print(prediction_error_special_validation, f'{ np.abs(prediction_error_special_validation/np.mean(y_true_special))*100} % ')
        
        
        plt.close('all')
        plotter.plot_3d_surface_with_point(validation_data.iloc[:,1],validation_data.iloc[:,2],y_true_own_val,fignum=9,title="True Cm LSE",
                                           xlabel= r'$\alpha $',
                                           ylabel= r'$\beta$',
                                           zlabel=r"r'$C_m$'")
        plotter.plot_3d_surface_with_point(validation_data.iloc[:,1],validation_data.iloc[:,2],y_estimated_own,fignum=10,
                                           title="Estimated Cm LSE",
                                           xlabel= r'$\alpha $',
                                           ylabel= r'$\beta$',
                                           zlabel=r"r'$C_m$'")
        
        plotter.plot_3d_surface_with_point(special_validation_data.iloc[:,1],special_validation_data.iloc[:,2],y_estimated_own,fignum=11,
                                           title="Estimated Cm LSE",
                                           xlabel= r'$\alpha $',
                                           ylabel= r'$\beta$',
                                           zlabel=r"r'$C_m$'")
        
        
        #store results
        result_path = processor.get_storage_location(model_order)
        processor.store_parameters(theta, parameter_covariance, model_order)
        processor.store_RMSE(prediction_error_validation,np.mean(y_true_own_val), model_order, "own_validation")
        processor.store_RMSE(prediction_error_special_validation,np.mean(y_true_special), model_order, "special_validation")
        
        plt.figure(9)
        plt.savefig(os.path.join(result_path, "true.png"))
        
        plt.figure(10)
        plt.savefig(os.path.join(result_path, "estimated_own.png"))

        

        #RMSE list is form [model order, rmse own validation set, rmse special validation set]
    rmse_list = []
    for model_order in range(2,20):
        _,_, rmse_own_val, rmse_spec_val = processor.load_results("results1", model_order )
        rmse_list.append([model_order,rmse_own_val[0],rmse_spec_val[0]])
            
    #print(rmse_list)
    plt.figure()
    plt.plot(y_true_own_val, label = 'True')
    plt.plot(y_estimated_own, label= 'prediction')
    plt.ylabel("Cm")
    plt.legend()
        
    
    #plotter.plot_3d_surface_with_point(validation_data.iloc[:,1],validation_data.iloc[:,2],y_true_own_val,fignum=9,title="True Cm")
    #plotter.plot_3d_surface_with_point(validation_data.iloc[:,1],validation_data.iloc[:,2],y_estimated_own,fignum=10,title="Estimated Cm")
#
    #plt.show()

    #print(f'Parameter vector: {theta}')
    #print(parameter_covariance)
    
    #print(theta)
    #print(P)
    #plt.imshow( parameter_covariance)
    #plt.colorbar()
    #plt.show()
    #
 


    
    #plt.show()
    
    
   
    
    