from matplotlib import pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection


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
    
    def plot_simplices(self,vertices, simplices, ax=None, annotate=True, show_vertices=True, fignum = None):
        """
        Plot a mesh of simplices and annotate with simplex and vertex indices.
    
        Parameters:
        - vertices (ndarray): shape (N, 2), coordinates of points
        - simplices (ndarray): shape (M, K), indices of vertices per simplex
        - ax: optional matplotlib axis to plot on
        - annotate (bool): whether to label each simplex with its index
        - show_vertices (bool): whether to label each vertex with its index
        """
        if ax is None:
            if fignum: fig, ax = plt.subplots(fignum)
            else: fig, ax = plt.subplots()
        
        # Draw simplex edges
        segments = []
        for i, simplex in enumerate(simplices):
            k = len(simplex)
            for j in range(k):
                start = vertices[simplex[j]]
                end = vertices[simplex[(j + 1) % k]]
                segments.append([start, end])
            
            # Annotate simplex index at centroid
            if annotate:
                centroid = vertices[simplex].mean(axis=0)
                ax.text(*centroid, str(i), color='red', ha='center', va='center', fontsize=9)
        
        lc = LineCollection(segments, colors='black', linewidths=1)
        ax.add_collection(lc)
    
        # Annotate vertex indices
        if show_vertices:
            for i, v in enumerate(vertices):
                ax.text(v[0], v[1], str(i), color='blue', fontsize=8,
                        ha='center', va='center', bbox=dict(facecolor='white', edgecolor='none', alpha=0.6, boxstyle='circle'))
    
        ax.autoscale()
        #ax.set_aspect('equal')
        #ax.set_title('Simplicial Mesh with Indices')
        return ax
    
    def overlay_scatter(self,ax, points, labels=None, cmap='tab10', marker='o', size=30, zorder=3, label_prefix='Class'):
 
        """
        Overlay scatter points with optional class-based coloring.
    
        Parameters:
        - ax: matplotlib Axes object
        - points (ndarray): shape (N, 2), coordinates to scatter
        - labels (ndarray or list): shape (N,), integers indicating class/group
        - cmap (str or Colormap): colormap to use (default: 'tab10')
        - marker (str): matplotlib marker style
        - size (float): size of the markers
        - zorder (int): z-order for layering
        - label_prefix (str): prefix for legend labels
        """
        if labels is None:
            ax.scatter(points[:, 0], points[:, 1], c='green', s=size, marker=marker, zorder=zorder)
        else:
            labels = np.array(labels)
            unique_labels = np.unique(labels)
            colors = plt.get_cmap(cmap)(np.linspace(0, 1, len(unique_labels)))
    
            for i, label in enumerate(unique_labels):
                mask = labels == label
                ax.scatter(points[mask, 0], points[mask, 1],
                           color=colors[i],
                           s=size,
                           marker=marker,
                           label=f"{label_prefix} {label}",
                           zorder=zorder)
    
            ax.legend() 

        
    def plot_3d_surface_with_point(self,x, y, z, highlight_xy= None, xlabel= 'x', ylabel='y', zlabel=None,
                               title=None, xlims=None, ylims=None, zlims=None, grid=False, fignum=0, cmap = 'viridis'):
        
        """
        Plots a 3D surface from scattered (x, y, z) data and highlights a point.

        Parameters:
        - x, y, z: 1D arrays of coordinates and corresponding z values.
        - highlight_xy: tuple (x0, y0) to highlight on the surface.
        - xlabel, ylabel, zlabel, title: optional axis labels and plot title.
        - xlims, ylims, zlims: optional axis limits.
        - grid: boolean, whether to show grid (default False).
        - fignum: figure number (default 0).

        Returns:
        - ax: the matplotlib 3D axis object.
        """
        x = np.asarray(x)
        y = np.asarray(y)
        z = np.asarray(z)

        fig = plt.figure(fignum)
        ax = fig.add_subplot(111, projection='3d')
        # Plot the surface using triangulation
        ax.plot_trisurf(x, y, z, cmap=cmap, edgecolor='none', linewidth=0)

        if highlight_xy is not None:
            x0, y0 = highlight_xy
            distances = np.sqrt((x - x0)**2 + (y - y0)**2)
            idx = np.argmin(distances)
            z0 = z[idx]
            ax.scatter(x0, y0, z0, color='red', s=50, label=f'({x0}, {y0}, {z0:.2f})' ,edgecolor='none', linewidth=0)
            ax.legend()
        
        # Set optional labels and title
        if xlabel: ax.set_xlabel(xlabel)
        if ylabel: ax.set_ylabel(ylabel)
        if zlabel: ax.set_zlabel(zlabel)
        else: ax.set_zlabel('Z')  # Default
        if title: ax.set_title(title)

        # Set optional axis limits
        if xlims: ax.set_xlim(xlims)
        if ylims: ax.set_ylim(ylims)
        if zlims: ax.set_zlim(zlims)

        if grid: ax.grid(True)

        #ax.legend()
        return ax
    
    
    def overlay_multi_indices(self, ax, cartesian_location_multi_indices, N_simplices, multi_index_label):
        dx = 0.01  # x offset for text
        dy = -0.01  # y offset for text

       

        for simplex in range(N_simplices):
            points = cartesian_location_multi_indices[simplex]
            ax.scatter(points[:, 0], points[:, 1], color='k')

            for i in range(points.shape[0]):
                x, y = points[i]
                label = multi_index_label[i]
                ax.text(x + dx, y + dy, label, fontsize=9)
                
        
        return ax
    
    def plot_3d_scatter(self,x, y, z, 
                    point_labels=None, 
                    xlabel='X Axis', ylabel='Y Axis', zlabel='Z Axis', 
                    title='3D Scatter Plot',
                    ax=None, fignum=None):
        """
        Plots a 3D scatter plot with optional point labels and axis labels.
        
        Parameters:
        - x, y, z: Lists or arrays of coordinates
        - point_labels: Optional list of labels for each point
        - xlabel, ylabel, zlabel: Axis labels
        - title: Title of the plot
        - ax: Optional matplotlib 3D axis to plot on
        - fignum: Optional figure number to create a new figure if ax is None
        """
        if ax is None:
            fig = plt.figure(num=fignum)
            ax = fig.add_subplot(111, projection='3d')
    
        ax.scatter(x, y, z, c='r', marker='o')
    
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_zlabel(zlabel)
        ax.set_title(title)
    
        if point_labels is not None:
            
            for xi, yi, zi, label in zip(x, y, z, point_labels):
                ax.text(xi, yi, zi, label, size=10, zorder=1)
        
        return ax


    
