from matplotlib import pyplot as plt
import numpy as np
from scipy.signal import correlate, correlation_lags
from matplotlib.collections import LineCollection
from typing import List, Tuple, Optional, Callable
from matplotlib.axes import Axes
import matplotlib.ticker as mticker
from src.SimplexModule import Simplex, Vertex

class Plotter:
    
    def __init__(self):
        self.headers = ['Cm','alpha_m (rad)', 'beta_m (rad)', 'V_m (m/s)', "u_dot (m/s^2)", "v_dot (m/s^2)", "w_dot (m/s^2)"]

    def plot(self, data, headers:str = False, xlabel: str = False, ylabel: str = False, ax = None, grid_line = True):
        
        if not ax: fig, ax = plt.subplots(1,1)

        ax.plot(data)
        if headers:ax.set_title(headers)
        if grid_line: self.add_grid(ax)
        
        if xlabel:ax.set_xlabel(xlabel)
        if xlabel:ax.set_ylabel(ylabel)
        
        
        
        return ax
    
    def plot_iterations(self, data, headers = "Number of IEKF iterations per time step", xlabel: str = "Time step", ylabel: str = "Number of iterations"):
        fig, ax = plt.subplots(1,1)
        time_instance = np.arange(len(data))*0.01
        ax.plot(time_instance, data, color ='b')
        ax.set_title(headers)
        if xlabel:
            ax.set_xlabel(xlabel)
        if ylabel:
            ax.set_ylabel(ylabel)
        self.add_grid(ax)
        return ax
    
    def clean_var_name(self, varname: str) -> str:
        
        """ Cleans and formats variable names for plotting
        I hate this too but it it works"""
        
        unit_fix =varname.replace('(','[').replace(')',']')

        if 'cov' in unit_fix.lower():
            var = unit_fix[4:]
            unit_fix =  f'Standard deviation of {unit_fix[4:]}'
        
        if unit_fix == 'Cm':
            unit_fix = unit_fix.replace('Cm', r'$C_m$')
        
        if 'C_alpha_up' in unit_fix:
            unit_fix = unit_fix.replace('C_alpha_up', r'$C_{\alpha_{up}}$')
        
        elif any(x in unit_fix for x in ['alpha_m', 'beta_m', 'V_m']):
            unit_fix = unit_fix.replace('alpha_m', r'$\alpha_m$').replace('beta_m', r'$\beta_m$').replace('V_m', r'$V_m$')
        
        elif any(x in unit_fix for x in ['alpha', 'beta', 'V']):
           unit_fix = unit_fix.replace('alpha', r'$\alpha$').replace('beta', r'$\beta$').replace('V', r'$V$')

        
        return unit_fix
         
    def add_grid(self, ax):
        """
        Adds a minor grid to the given axis.
        
        Parameters:
        - ax: matplotlib Axes object
        """
        ax.minorticks_on()
        ax.grid(which='minor', linestyle=':', linewidth=0.5, color='gray', alpha=0.7)
        ax.grid(which='major', linestyle='-', linewidth=1, color='black', alpha=0.9)
        return ax
    
    def plot_domain(self, x, y, ax:Axes , xlabel:str = None, ylabel:str = None, title:str = None, section = None):
        ax.scatter(x, y, color ='b')
        self.add_grid(ax)
        self.xlims(ax,x)
        ax.set_ylim(min(y), max(y))
        
        if xlabel: ax.set_xlabel(xlabel)
        if ylabel: ax.set_ylabel(ylabel)
        if title:  ax.set_title(title)
        
        return

    def set_labels_standard(self, ax: Axes) -> Axes:
        ax.set_xlabel(r"$\alpha$ [rad]")
        ax.set_ylabel(r"$\beta$ [rad]")
        return ax
    
    def xlims(self, ax, indices, correction_factor=1):    
        xlims = (min(indices) * correction_factor, max(indices) * correction_factor)
        ax.set_xlim(xlims)

        return ax
    
    def plot_raw_data(self, data):

        fig,axs = plt.subplots(2,2)
        axs = axs.flatten()
        fig.suptitle('Unfiltered Raw data')
        for i,variable in enumerate(self.headers):
            if i == 4: break
            
            axs[i].plot(data.index * 0.01, data[variable], color = 'b')
            y_label = self.clean_var_name(variable)
            axs[i].set_ylabel(y_label)
            axs[i].set_xlabel('t [s]')
            self.xlims(axs[i], data.index, 0.01)
            self.add_grid(axs[i])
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

            axs[i].set_ylabel(self.clean_var_name(varnames[i]))
            axs[i].set_xlabel('t [s]')
            self.xlims(axs[i], time_axs)
            self.add_grid(axs[i])
            
        return axs
    
    def plot_estimated_states(self,data, variance , varnames=['u (m/s)', 'v (m/s)', 'w (m/s)', 'C_alpha_up'] ):
        
        #varnames = ['u (m/s)', 'v (m/s)', 'w (m/s)', 'C_alpha_up']
        
        fig, axs = plt.subplots(2,2)
        axs = axs.flatten()
        fig.suptitle(r"IEKF Estimated States with $\pm 3 \sigma$ bounds")
        (N_timesteps, N_states ) = np.shape(data)
        time_axs = np.arange(N_timesteps) * 0.01
        
        std_dev = np.sqrt(variance)
        
        for i in range(N_states):
            #Plot data and data +- variance 
            axs[i].plot(time_axs, data[:,i], color = 'b', label = 'State estimate') 
            
            
            axs[i].plot(time_axs, data[:,i]+ 3*std_dev[:,i], linestyle = '--', color = "r", label = r'State estimate $\pm$ 3 $\sigma$  ') #
            axs[i].plot(time_axs, data[:,i]- 3*std_dev[:,i], linestyle = '--', color = "r") 

            axs[i].set_ylabel(self.clean_var_name(varnames[i]))
            axs[i].set_xlabel('t [s]')
            self.add_grid(axs[i])
            self.xlims(axs[i], time_axs)
            axs[i].legend()        
        return axs

    
    def compare_measurements(self,KF_estimate,raw_data, Corrected = False):
        
              
        if Corrected:
            varnames = ['alpha (rad)', 'beta (rad)', 'V (m/s)',]
            legendlabel = ['Measured', 'Corrected estimate']

        else:    
            varnames = ['alpha_m (rad)', 'beta_m (rad)', 'V_m (m/s)',]
            legendlabel = ['Measured', 'Estimated']
        
        fig, axs = plt.subplots(1,3)
        axs = axs.flatten()
        
        (N_timesteps, N_states ) = np.shape(KF_estimate)
        time_axs = np.arange(N_timesteps) * 0.01
        
        for i in range(N_states):
            #Plot data and data +- variance 
           
            axs[i].plot(time_axs, raw_data[self.headers[i+1]], color = 'b'       , label = legendlabel[0])
            axs[i].plot(time_axs, KF_estimate[:,i], color = 'r', linestyle = '--', label = legendlabel[1]) 
            
            axs[i].set_ylabel(self.clean_var_name(varnames[i]))
            axs[i].set_xlabel('t [s]')
            self.add_grid(axs[i])
            axs[i].legend()
            self.xlims(axs[i], time_axs)
        return axs
            
    def plot_variance(self,variances, data = None):
        
        varnames = ['Cov_u (m/s)', 'Cov_v (m/s)', 'Cov_w (m/s)', 'cov_C_alpha_up']
        lims = {
            'Cov_u (m/s)': (0,0.2 ),
            'Cov_v (m/s)': (0,0.2 ),
            'Cov_w (m/s)': (0,0.2 ),
            'cov_C_alpha_up': (0,0.4)
        }
        fig, axs = plt.subplots(2,2)
        axs = axs.flatten()
        
        (N_timesteps, N_states ) = np.shape(data)
        time_axs = np.arange(N_timesteps) * 0.01
        
        
        for i in range(N_states):
            #Plot data and data +- variance 
            axs[i].plot(time_axs, np.sqrt(variances[:,i]), color = 'b', label = 'State std') 
            # axs[i].plot(time_axs, np.ones(len(time_axs)) * sensor_noise_var[i], color = 'r', linestyle = "--", label = 'Process noise covariance') 
            
            axs[i].set_ylabel(self.clean_var_name(varnames[i]))
            self.add_grid(axs[i])
            
            self.xlims(axs[i], time_axs)
            axs[i].set_ylim(lims[varnames[i]])
            
            axs[i].set_xlabel('t [s]')
            
            if data is not None:
                # axs[i].legend(loc = 'upper left')
                axs2 = axs[i].twinx()
                relative_uncertainty= np.abs(np.sqrt(variances[:,i]) /data[:,i]) * 100  
                axs2.plot(time_axs,relative_uncertainty, color = 'r', label = 'Relative uncertainty')
                axs2.legend(loc = 'upper right')
                axs2.set_ylabel('Relative uncertainty %')
                axs[i].legend(loc = 'upper left')

                
                # if i == 1 or i ==2:
                #     axs2.set_ylim([0,25])
                if i ==0:
                    axs2.set_ylim([0,1])
                else:
                    axs2.set_ylim([0,5])

        return axs


    def autocorrelation_func(self, error: np.ndarray, masks: np.ndarray = False, conf_bounds: bool = True, **kwargs):
    

        # error = estimation - true
        error = np.asarray(error, dtype=float).ravel()
        N = len(error)

        # --- segment ids (integer labels, same length as error) ---
        if masks is False or masks is None:
            seg_ids = np.zeros(N, dtype=int)
        else:
            seg_ids = np.asarray(masks)
            if seg_ids.shape[0] != N:
                raise ValueError("masks must have the same length as error.")
            if seg_ids.dtype == bool:
                raise ValueError("masks must be integer segment-ids (not boolean).")

        # preserve first-seen order (stable)
        unique_ids = []
        for s in seg_ids.tolist():
            if s not in unique_ids:
                unique_ids.append(s)

        # collect segments and lengths
        segments = []
        for s in unique_ids:
            seg = error[seg_ids == s]
            if len(seg) >= 2:
                segments.append((s, seg))
        if not segments:
            raise ValueError("No segments with length >= 2 to compute autocorrelation.")

        # common lag grid based on the LONGEST segment (so shorter ones will be NaN-padded)
        max_len = max(len(seg) for _, seg in segments)
        corr_lags = correlation_lags(max_len, max_len)  # symmetric lags

        # matrix for NaN-mean: shape (n_segments, n_lags)
        corr_mat = np.full((len(segments), len(corr_lags)), np.nan, dtype=float)

        fig, ax = plt.subplots(1, 1)

        n_lags_segment = []
        min_lags = 600

        # --- per-segment ACFs (normalized) ---
        for i, (sid, seg) in enumerate(segments):
            seg = np.asarray(seg, dtype=float)
            zeromean_seg = seg - np.mean(seg)

            corr = correlate(zeromean_seg, zeromean_seg, method="fft")
            # normalize like "coeff" for autocorr: lag0 becomes 1
            seg_lags = correlation_lags(len(seg), len(seg))
            min_lags = min(min_lags, len(seg_lags))
            n_lags_segment.append(len(seg_lags))
            # find lag=0 index robustly (don't assume center in case SciPy changes)
            zero_idx = np.where(seg_lags == 0)[0]
            if zero_idx.size == 0:
                raise ValueError("No zero lag found")
            c0 = corr[zero_idx[0]]
            if c0 == 0 or not np.isfinite(c0):
                raise ValueError(f" zero correlation zero lag or infinity corre")
            corr = corr / c0

            # put into the big lag grid
            # seg_lags spans [-(L-1), ..., (L-1)], max grid spans [-(M-1), ..., (M-1)]
            # index mapping: lag -> lag + (M-1)
            big_idx = seg_lags + (max_len - 1)
            corr_mat[i, big_idx] = corr

            # plot individual ACF
            ax.plot(seg_lags, corr, alpha=0.35, label =f'Segment {sid}', **kwargs)



        # --- NaN-mean across segments on the common lag grid ---
        mean_corr = np.nanmean(corr_mat, axis=0)
        ax.plot(corr_lags, mean_corr, color="k", linewidth=2.0, label="Mean")

        if conf_bounds:
            
            n_lags_segment = np.array(n_lags_segment)
            
            N_effective = n_lags_segment.size**2  / np.sum( 1 / n_lags_segment)  
            # print(f'Effective samples size: {N_effective}')
            # print(f"Number of lags for each interval { n_lags_segment}")
            cb = 1.96 / np.sqrt(N_effective)#TODO Implement correct formula
            ax.plot(seg_lags, cb * np.ones_like(seg_lags), "r--", label =r'95% confidence bounds')
            ax.plot(seg_lags, -cb * np.ones_like(seg_lags), "r--")
        

        ax.set_xlabel("Lag")
        ax.set_ylabel("Auto correlation")
        ax = self.add_grid(ax)
        ax = self.xlims(ax, [-min_lags, min_lags])
        ax = self.xlims(ax, [-min_lags, min_lags])
        ax.legend()

        return ax


    def plot_single_simplex(self,alpha, beta, vertices):
        
        n_vertices, ndim = np.shape(vertices)
        plot_vertices = np.zeros((n_vertices+1,ndim))
        plot_vertices[:n_vertices,:] = vertices
        plot_vertices[n_vertices,:] = vertices[0,:]

        plt.scatter(alpha, beta)
        plt.plot(plot_vertices[:,0], plot_vertices[:,1], 'r' )
        plt.grid()
        plt.show()
    
    def plot_simplices(self,vertices: List[Vertex], simplices: List[Simplex], ax=None, annotate=True, show_vertices=True, fignum = None, vertices_color = None):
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
            if fignum: fig, ax = plt.subplots(num = fignum)
            else: fig, ax = plt.subplots()
        
        # Draw simplex edges
        segments = []
        for i, simplex in enumerate(simplices):
            for j,vertex in enumerate(simplex.vertices):
                start = vertex.coordinates
                end = simplex.vertices[(j + 1) % simplex.n_vertices].coordinates
                segments.append([start, end])
            
            # Annotate simplex index at centroid
            if annotate:
                
                centroid =np.array([vertex.coordinates for vertex in simplex.vertices]).mean(axis = 0)
                ax.text(*centroid, str(simplex.id), color='red', ha='center', va='center', fontsize=9)
        
        lc = LineCollection(segments, colors='black', linewidths=1)
        ax.add_collection(lc)
    
        # Annotate vertex indices
        if show_vertices:
            for vertex in vertices:
                ax.text(*vertex.coordinates, str(vertex.id), color='blue', fontsize=8,
                        ha='center', va='center', bbox=dict(facecolor='white', edgecolor=vertices_color, alpha=0.9, boxstyle='circle'))
    
        ax.autoscale()
        self.add_grid(ax)

        return ax
    
    def overlay_scatter(self,ax, points, labels=None, cmap='tab20', marker='o', size=30, zorder=3, label_prefix='Simplex'):
 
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
            ax.scatter(points[:, 0], points[:, 1], c='b', s=size, marker=marker, zorder=zorder)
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
                           label=f"{label_prefix} {int(label)}",
                           zorder=zorder)
    
            # ax.legend(loc="center left", bbox_to_anchor=(1, 0.5)) 

        
    def plot_3d_surface_with_point(self,x, y, z, highlight_xy= None, xlabel= 'x', ylabel='y', zlabel=None,
                               title=None, xlims=None, ylims=None, zlims=None, grid=True, fignum=0, cmap = 'viridis', colorbar: bool = False):
        
        """
        Plots a 3D surface from scattered (x, y, z) data and highlights a point.

        Parameters:
        - x, y, z: 1D arrays of coordinates and corresponding z values.
        - highlight_xy: tuple (x0, y0) to highlight on the surface.
        - xlabel, ylabel, zlabel, title: optional axis labels and plot title.
        - xlims, ylims, zlims: optional axis limits.
        - grid: boolean, whether to show grid (default False).s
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
        surface = ax.plot_trisurf(x, y, z, cmap=cmap, edgecolor='none', linewidth=0.1, antialiased = True)
        
        
        if colorbar:
            fig.colorbar(surface, ax = ax,orientation="horizontal",
                pad=0.1,
                shrink=0.6)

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

        if grid: ax = self.add_grid(ax)

        #ax.legend()
        return ax
    
    
    def overlay_multi_indices(self, ax, cartesian_location_multi_indices, multi_index_label):
        dx = 0.01  # x offset for text
        dy = -0.01  # y offset for text

       

        # points = cartesian_location_multi_indices[simplex]
        ax.scatter(cartesian_location_multi_indices[:, 0], cartesian_location_multi_indices[:, 1], color='k')
        for i in range(cartesian_location_multi_indices.shape[0]):
            x, y = cartesian_location_multi_indices[i]
            label = multi_index_label[i]
            ax.text(x + dx, y + dy, label, fontsize=9)
                
        
        return ax
    
    def plot_3d_scatter(self,x, y, z, 
                    point_labels=None, 
                    *, xlabel='X Axis', ylabel='Y Axis', zlabel='Z Axis', 
                    title='3D Scatter Plot',
                    zlims = None,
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
        
        if zlims: ax.set_zlim(zlims)
        
        return ax
    
    @staticmethod
    def plot_covariance_imshow(parameter_covariance:np.ndarray, 
                               transformation: Callable[[np.ndarray], np.ndarray ] = lambda x: x, 
                               color_bar_name: str = "" , *, fignum: int| None = None):
        """_summary_

        Args:
            parameter_covariance (np.ndarray): matrix with the parameter covariance
            transformation (_type_, optional): Callable to perform a transformation on the data. Defaults to lambdax:x.
            color_bar_name (str, optional): Name of the resulting variable . Defaults to "".
        """
        

        fig, ax = plt.subplots(1,1, num = fignum)
        
        data = transformation(parameter_covariance)
        im = ax.imshow(data, cmap=plt.get_cmap("viridis", 25),vmin = data.min(), vmax = data.max())
        
        # set labels
        ax.set_xlabel(r'Model Coefficient $C_i$')
        ax.set_ylabel(r'Model Coefficient $C_j$')
        fig.colorbar(im, ax= ax, label = color_bar_name)
        
        # force integer ticks since we talk here about 
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer = True))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(integer = True))
        
        plt.tight_layout()
    
    
    def plot_result_tricontourf(
        self,
        x, y, z,
        *, # forces keywords arguments for everything below
        highlight_xy=None,
        zlabel:str=None,
        zlims:List[float]=None,
        grid:bool=True,
        fill:bool = True,
        fignum:int=0,
        levels:int=25,
        **kwargs
        ):
        """
        Plot scattered (x,y,z) data using tricontourf.

        Accepted kwargs:
          - tricontourf kwargs: cmap, norm, alpha, extend, vmin, vmax, ...
          - axes kwargs: xlabel, ylabel, title, xlim, ylim
        """
        
        fig, ax = plt.subplots(1, 1, num=fignum)

        # get the Axes.set_ methods
        ax_keys = {"xlabel", "ylabel", "title", "xlim", "ylim"}
        ax_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in ax_keys}

        vertices = kwargs.pop("vertices", None)
        simplices = kwargs.pop("simplices", None)
        # Color limits
        if zlims:
            levels = np.linspace(zlims[0], zlims[1], levels)

        
        # Plot
        
        if fill:
            im = ax.tricontourf(
                x, y, z,
                levels=levels,
                **kwargs
            )
        else:
            im = ax.tricontour(
                x, y, z,
                levels=levels,
                **kwargs
            )

        # Apply axes properties in one call
        if ax_kwargs:
            ax.set(**ax_kwargs)

        # set the colorbar pararms
        cbar = fig.colorbar(im, ax=ax, label=zlabel)
        cbar.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

        # Highlight point
        if highlight_xy is not None:
            ax.plot(*highlight_xy, "ro")

        # Overlay simplices if given
        if vertices is not None and simplices is not None:
            self.plot_simplices(
                vertices=vertices,
                simplices=simplices,
                ax=ax,
            )

        # Make it nice visually
        ax.set_aspect("equal", adjustable="box")
        if grid: self.add_grid(ax)
        plt.tight_layout()

        return fig, ax

    
    def vspans(
        self,
        ax: plt.Axes,
        segments: List[Tuple[float, float]],
        label: Optional[str] = None,
        **kwargs
    ) -> plt.Axes:
        # This function makes patches such that segments can be visualized.
        for i, (x0, x1) in enumerate(segments):
            ax.axvspan(x0, x1, label=label, **kwargs)
            label = None  # only label the first span

        return ax

    def plot_H_matrix(self, H:np.ndarray, *,xticks:List[str]=None, fignum : int = 0, title: str = None,):
        """
        Plots the measurement matrix H as a heatmap.

        Parameters:
        - H (np.ndarray): The measurement matrix to plot.
        """
        
        H_bw = (H != 0).astype(int)

        fig, ax = plt.subplots(1, 1, num=fignum)
        im = ax.imshow(
                H_bw,
                cmap="gray_r",   # 0=white, 1=black
                vmin=0,
                vmax=1,
                interpolation="none"
    )

        # Set labels
        ax.set_xlabel('global B-Coefficient Index')
        ax.set_ylabel('equality constraint Index')
        # fig.colorbar(im, ax=ax, label='H Value')

        # Force integer ticks since we talk here about indices
        # ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))

        if title is not None:
            ax.set_title(title)
        if xticks is not None:
            ax.set_xticks(np.arange(len(xticks)))
            ax.set_xticklabels(xticks, rotation=90)
        self.add_grid(ax)
        plt.tight_layout()
