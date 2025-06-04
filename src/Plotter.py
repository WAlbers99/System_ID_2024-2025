from matplotlib import pyplot as plt
import numpy as np

class Plotter:
    
    def __init__(self):
        self.headers = ['Cm','alpha_m (rad)', 'beta_m (rad)', 'V_m (m/s)', "u_dot (m/s^2)", "v_dot (m/s^2)", "w_dot (m/s^2)"]

    def plot(self, data, headers = ""):
        plt.plot(data)
        plt.title(headers)

        
    def plot_raw_data(self, data):

        fig,axs = plt.subplots(2,2)
        axs = axs.flatten()

        for i,variable in enumerate(self.headers):
            if i == 4: break
            #axs[i].scatter(np.arange(len(data[variable])),data[variable], s = 1)
            axs[i].plot(data.index *1 ,data[variable])
            axs[i].set_title(variable)
            axs[i].set_xlabel('t [s]')
        
        return axs
        
    def plot_estimated_measurements(self,data):
        
        varnames = ['alpha_m (rad)', 'beta_m (rad)', 'V_m (m/s)',]
        
        fig, axs = plt.subplots(1,3)
        axs = axs.flatten()
        
        (N_timesteps, N_states ) = np.shape(data)
        time_axs = np.arange(N_timesteps) * 0.01
        
        for i in range(N_states):
            #Plot data and data +- variance 
            axs[i].plot(time_axs, data[:,i], color = 'b') 
            
            
            axs[i].set_title(varnames[i])
            axs[i].set_xlabel('t [s]')
            axs[i].grid()
            
        return axs
    
    def plot_estimated_states(self,data, variance , varnames=['u (m/s)', 'v (m/s)', 'w (m/s)', 'C_alpha_up'] ):
        
        #varnames = ['u (m/s)', 'v (m/s)', 'w (m/s)', 'C_alpha_up']
        
        fig, axs = plt.subplots(2,2)
        axs = axs.flatten()
        
        (N_timesteps, N_states ) = np.shape(data)
        time_axs = np.arange(N_timesteps) * 0.01
        
        std_dev = np.sqrt(variance)
        
        for i in range(N_states):
            #Plot data and data +- variance 
            axs[i].plot(time_axs, data[:,i], color = 'b', label = 'Estimated States') 
            
            
            axs[i].plot(time_axs, data[:,i]+ 3*std_dev[:,i], linestyle = '--', color = "r", label = r'3 $\sigma$  ') #
            axs[i].plot(time_axs, data[:,i]- 3*std_dev[:,i], linestyle = '--', color = "r") 

            axs[i].set_title(varnames[i])
            axs[i].set_xlabel('t [s]')
            axs[i].grid()
        
        return axs

    def compare_measurements(self,KF_estimate,raw_data, Corrected = False):
        
              
        if Corrected:
            varnames = ['alpha (rad)', 'beta (rad)', 'V (m/s)',]
            legendlabel = ['raw', 'Corrected estimate']

        else:    
            varnames = ['alpha_m (rad)', 'beta_m (rad)', 'V_m (m/s)',]
            legendlabel = ['raw', 'Estimated']
        
        fig, axs = plt.subplots(1,3)
        axs = axs.flatten()
        
        (N_timesteps, N_states ) = np.shape(KF_estimate)
        time_axs = np.arange(N_timesteps) * 0.01
        
        for i in range(N_states):
            #Plot data and data +- variance 
           
            axs[i].plot(time_axs, raw_data[self.headers[i+1]], color = 'b'       , label = legendlabel[0])
            axs[i].plot(time_axs, KF_estimate[:,i], color = 'r', linestyle = '--', label = legendlabel[1]) 
            
            axs[i].set_title(varnames[i])
            axs[i].set_xlabel('t [s]')
            axs[i].grid()
            axs[i].legend()
            
        return axs
            
    def plot_variance(self,data, sensor_noise_var):
        
        varnames = ['Cov u', 'Cov v', ' Cov w', 'cov C_alpha_up']
        
        fig, axs = plt.subplots(2,2)
        axs = axs.flatten()
        
        (N_timesteps, N_states ) = np.shape(data)
        time_axs = np.arange(N_timesteps) * 0.01
        
        
        for i in range(N_states):
            #Plot data and data +- variance 
            axs[i].plot(time_axs, data[:,i], color = 'b', label = 'Estimation covariance') 
            axs[i].plot(time_axs, np.ones(len(time_axs)) * sensor_noise_var[i], color = 'r', linestyle = "--", label = 'Sensor covariance') 
            
            axs[i].set_title(varnames[i])
            axs[i].set_xlabel('t [s]')
            axs[i].grid()
            axs[i].legend()
        
        return axs
    
    def plot_single_simplex(self,alpha, beta, vertices):
        
        n_vertices, ndim = np.shape(vertices)
        plot_vertices = np.zeros((n_vertices+1,ndim))
        plot_vertices[:n_vertices,:] = vertices
        plot_vertices[n_vertices,:] = vertices[0,:]

        plt.scatter(alpha, beta)
        plt.plot(plot_vertices[:,0], plot_vertices[:,1], 'r' )
        plt.grid()
        plt.show()
    
        

    
