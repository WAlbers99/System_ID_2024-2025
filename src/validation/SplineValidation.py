import numpy as np
from numpy.typing import NDArray
import scipy.signal 
import scipy.stats 
import matplotlib.pyplot as plt
from typing import Callable, Optional
import os
from src.SimplexModule import Spline
from src.SimplexModule import SimplexGrid

def autocorrelation(x:NDArray, confidence_bounds: float= None, fignum:int = 0, dt:float = 1, title: str = ""):
    """ 
    Plot the autocorrelation of a 1D signal with optional confidence bounds.
    Parameters
    ----------
    x : NDArray
        Input 1D signal to compute autocorrelation on.
    confidence_bounds : float, optional
        Confidence level between 0 and 1 (e.g., 0.95 for 95% bounds). If provided,
        symmetric horizontal bounds are plotted assuming white noise.
    fignum : int, optional
        Matplotlib figure number. Defaults to 0.
    dt : float, optional
        Time resolution between samples. Used to scale lag axis. If `dt=1` and dt == int, lag
        is plotted in index units; otherwise in seconds.  Defaults to 1.
    title : str, optional
        Title for the plot.
    Returns
    -------
    ax : matplotlib.axes.Axes
        The axis object containing the plot.
    Raises
    ------
    ValueError
        If `confidence_bounds` is not within [0, 1].
    Notes
    -----
    - The autocorrelation is normalized to a maximum of 1.
    - Confidence bounds are computed under the assumption that the input signal
      is white noise (null hypothesis).
    """
    #input cleaning
    if confidence_bounds is not None:
        if (confidence_bounds < 0 or confidence_bounds > 1) : raise ValueError(f'confidence bounds must be within [0,1] -> {confidence_bounds}')
    
    
    #setting up problem
    x = x - np.mean(x)
    N = len(x)
    
    # Full autocorrelation
    corr_full = scipy.signal.correlate(x, x, mode='full')
    corr = corr_full / np.max(corr_full)  # normalize to max=1
    
    lags = scipy.signal.correlation_lags(len(x), len(x), mode='full') * dt #scale indices such that it becomes time based

    #plot
    fig, ax = plt.subplots(num = fignum)
    ax.plot(lags, corr, color='k')
    
    #plot formatting
    ax.set_xlim(xmin= min(lags), xmax = max(lags))
    if (dt != 1) or (type(dt) == float):ax.set_xlabel('lag [s]')
    else:ax.set_xlabel('lag index')
    ax.set_ylabel('Auto correlation')   
    ax.set_title(title)
    ax.grid()
    
    if confidence_bounds:
        alpha = 1 - confidence_bounds
        z = 1.96#scipy.stats.norm.ppf(1-alpha*.5)
        conf_bounds = z / np.sqrt(N)
        
        ax.axhline(conf_bounds, color='r', linestyle='--', label=f'{round(confidence_bounds * 100,2)}% Confidence Bound')
        ax.axhline(-conf_bounds, color='r', linestyle='--')
    
        ax.legend()
    
    
    
    return ax
    
def residual_1d_plot(
residuals: NDArray,
degree: int,
continuity_order: int,
fignum: int = 0,
ax: Optional[plt.Axes] = None,
confidence: Optional[float] = None,
training_variance:Optional[float] = None
) -> plt.Axes:
    """
    Plot 1D spline residuals with optional confidence bounds on the mean.
    Parameters
    ----------
    residuals : NDArray
        Array of residual values from spline fitting (1D).
    degree : int
        Degree of the spline used.
    continuity_order : int
        Continuity order of the spline (e.g., C^1, C^2).
    fignum : int, optional
        Figure number to use when creating a new figure. Default is 0.
    ax : matplotlib.axes.Axes, optional
        Existing axis to plot on. If None, a new figure and axis are created.
    confidence : float, optional
        Confidence level for the bounds around the mean residual (e.g., 0.95 for 95% confidence).
        If None, no bounds are shown.
    Returns
    -------
    ax : matplotlib.axes.Axes
        The axis with the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(num=fignum)
    
    #plot data 
    mean_residual = np.mean(residuals)
    ax.plot(residuals)
    ax.axhline(mean_residual, color='k', linestyle='--', label=f'Mean = {mean_residual:.3f}')
    
    
    if confidence is not None:
        
        #input checking
        if not (0 < confidence < 1):
            raise ValueError("confidence must be between 0 and 1")
        if training_variance is None: raise ValueError(f'No training variance is specified')
        
        #compute confidence bounds #TODO: This does seem to work. Not needed for assignment but nice to implement later 
        alpha = 1 - confidence
        z = scipy.stats.norm.ppf(1 - alpha / 2)
        std_err = np.sqrt(training_variance) 
        bound = z * std_err
        
        #plot confidence bounds
        ax.axhline(mean_residual + bound, linestyle='--', color='r', alpha=0.6,label = f'{int(confidence * 100)}% confidence bounds')
        ax.axhline(mean_residual - bound, linestyle='--', color='r', alpha=0.6)
     
        
    #Labeling and formatting
    ax.set_xlabel('Data index')
    ax.set_ylabel('Spline residual')
    ax.set_title(f"Spline residual for degree {degree}, continuity = {continuity_order}")
    ax.grid(True)
    ax.legend()
    return ax
      
def B_coefficient_variance_1dplot(
    coefficients: NDArray,
    degree: int,
    continuity_order: int,
    fignum: int = 0,
    ax: Optional[plt.Axes] = None) -> plt.Axes:
        """
        Plot 1D variances of B-coefficients for a B-spline or similar basis function.

        Parameters
        ----------
        coefficients : NDArray
            Array of B-coefficient variances (1D).
        degree : int
            Degree of the B-spline basis functions.
        continuity_order : int
            Continuity order of the basis (C^k).
        fignum : int, optional
            Figure number to create if `ax` is not provided.
        ax : matplotlib.axes.Axes, optional
            Existing Matplotlib axis to plot into. If None, a new figure is created.

        Returns
        -------
        ax : matplotlib.axes.Axes
            The axis used for plotting.
         """
        if ax is None:
            fig, ax = plt.subplots(num=fignum)

        ax.plot(coefficients, label = f'degree={degree}, continuity={continuity_order}')
        ax.set_xlabel('B-coefficient index')
        ax.set_ylabel('B-coefficient variance')
        ax.set_title(f"B-coefficient variances degree {degree}, continuity= {continuity_order}")
        ax.grid(True)
        
        if ax is None:
            ax.legend()

        return ax

def B_coefficient_bounds(estimated_data:NDArray, coefficients:NDArray, degree, continuity_order, fignum: int = 0,ax: Optional[plt.Axes] = None):
        if ax is None:
            fig, ax = plt.subplots(num=fignum)

        ax.plot(estimated_data, label = f'Spline estimations', color= 'b')
        
        #make bounds
        ax.axhline(max(coefficients), color = 'r',label = 'B-coefficient bounds' )
        ax.axhline(min(coefficients), color = 'r' )

                
        ax.set_xlabel('Data index')
        ax.set_ylabel('Estimated data')
        ax.set_title(f"B-coefficient bounds degree {degree}, continuity= {continuity_order}")
        ax.grid(True)
        
        if ax is not None:
            ax.legend()

        return ax
    
    
def verify_continuity_single_edge(model: Spline,
                                    simplex1_id: int,
                                    simplex2_id: int,
                                    continuity_order: int,
                                    dx: float = 1e-4,
                                    tol: float = 1e-2,):
    

        
        shared_vertices = model.tri.find_shared_vertices(simplex1_id, simplex2_id)
    
        # find the line through the shared edge and the line in normal direction y = a x
        
        dydx = shared_vertices[1].coordinates - shared_vertices[0].coordinates
        normal_direction_boundary = np.array([-dydx[1],dydx[0]])
        assert(dydx @ normal_direction_boundary) < 1e-6, "Normal direction calculation error"
        normal_direction_boundary = normal_direction_boundary/np.linalg.norm(normal_direction_boundary) 
        
        
        smape = lambda x1, x2: np.abs(x1 - x2) / (np.abs(x1) + np.abs(x2))   
        center_point = np.mean(shared_vertices,axis=0)
        errors = []
        for order in range(continuity_order+1):
            # point on left side
            point_left = center_point - dx * normal_direction_boundary
            # point on right side
            point_right = center_point + dx * normal_direction_boundary
            
            if order == 0:
                evalation_points = np.array([point_left, point_right])
                evaluations = model.eval(evalation_points)
                left_evalation = evaluations[0]
                right_evaluation = evaluations[1]
            else:
                raise NotImplementedError
                left_evalation = model.calculate_directional_derivative(point_left, normal_direction_boundary, order)
                right_evaluation = model.calculate_directional_derivative(point_right, normal_direction_boundary, order)
            
            diff = smape(left_evalation, right_evaluation)
            errors.append(diff)
        
        max_error = max(errors)
        if max_error > tol:
            return False, errors, center_point
        
        return True, errors, center_point
        
        # check continuity at the midpoint of the edge
        

def verify_continuity_single_edge_FDM(model: Callable[[NDArray], NDArray],
                                      vertices: NDArray,
                                      simplex1: NDArray,
                                      simplex2: NDArray,
                                      continuity_order: int,
                                      dx: float = 1e-4,
                                      tol: float = 1e-2,
                                      try_n_points: int = 10) -> None:
    
        shared_vertices_idx = SimplexGrid.find_simplex_edge(simplex1,simplex2)
            # get the shared edge vertices
        shared_vertices = vertices[list(shared_vertices_idx)]

        # find the line through the shared edge and the line in normal direction
        theta = np.linalg.lstsq(np.column_stack([np.ones(shared_vertices.shape[0]), shared_vertices[:,0]]),shared_vertices[:,1],rcond=None)[0]    
        normal_direction_boundary = np.array([-theta[1],theta[0]])
        assert(theta @ normal_direction_boundary) < 1e-6, "Normal direction calculation error"
        normal_direction_boundary = normal_direction_boundary/np.linalg.norm(normal_direction_boundary) 
        
        max_discontinuity = 0
        
        # check continuity at random points along the edge
        for _ in range(try_n_points):
            # get a random point on the boundary
            
            
            if np.abs(shared_vertices[:,0].min() - shared_vertices[:,0].max()) < 1e-8:
                x = shared_vertices[0,0]
                y = np.random.uniform(shared_vertices[:,1].min()+1e-6, shared_vertices[:,1].max()-1e-6)
                boundary_point = np.array([x,y])
            else:
                x = np.random.uniform(shared_vertices[:,0].min()+1e-6, shared_vertices[:,0].max()-1e-6)
                y = theta[0] + theta[1]*x
                boundary_point = np.array([x,y])
        

        
        
            if continuity_order == 0:
                N_points_eval = 1  # first order only not at boundary
                left_eval_points  = np.array([boundary_point - i*dx*normal_direction_boundary for i in range(1, N_points_eval+1)])
                right_eval_points = np.array([boundary_point + i*dx*normal_direction_boundary for i in range(1, N_points_eval+1)])

                left_value  = model(left_eval_points)[0]
                right_value = model(right_eval_points)[0]


            elif continuity_order == 1:
                # 2nd-order accurate one-sided first derivative at boundary
                def d1_forward(f0, f1, f2, h):
                    return (-3*f0 + 4*f1 - f2) / (2*h)

                def d1_backward(f0, f_1, f_2, h):
                    return (3*f0 - 4*f_1 + f_2) / (2*h)

                N_points_eval = 3  # need f0, f1, f2 (or f0, f_-1, f_-2)
                left_eval_points  = np.array([boundary_point - i*dx*normal_direction_boundary for i in  range(0, N_points_eval)])
                right_eval_points = np.array([boundary_point + i*dx*normal_direction_boundary for i in  range(0, N_points_eval)])

                try:
                    left_points  = model(left_eval_points)   # [f0, f_-1, f_-2, f_-3, f_-4]
                    right_points = model(right_eval_points)  # [f0, f1,  f2,  f3,  f4]
                except ValueError as e:
                    print("Error evaluating model for continuity check:", e)
                    continue

                left_value  = d1_backward(left_points[0], left_points[1], left_points[2], dx)
                right_value = d1_forward (right_points[0], right_points[1], right_points[2], dx)


            elif continuity_order == 2:
                # 2nd-order accurate one-sided second derivative at boundary
                def d2_forward(f0, f1, f2, f3, h):
                    return (2*f0 - 5*f1 + 4*f2 - f3) / (h**2)

                def d2_backward(f0, f_1, f_2, f_3, h):
                    return (2*f0 - 5*f_1 + 4*f_2 - f_3) / (h**2)

                N_points_eval = 4  # need f0..f3
                left_eval_points  = np.array([boundary_point - i*dx*normal_direction_boundary for i in  range(0, N_points_eval)])
                right_eval_points = np.array([boundary_point + i*dx*normal_direction_boundary for i in  range(0, N_points_eval)])

                try:
                    left_points  = model(left_eval_points)   # [f0, f_-1, f_-2, f_-3, f_-4]
                    right_points = model(right_eval_points)  # [f0, f1,  f2,  f3,  f4]
                except ValueError as e:
                    print("Error evaluating model for continuity check:", e)
                    continue

                left_value  = d2_backward(left_points[0], left_points[1], left_points[2], left_points[3], dx)
                right_value = d2_forward (right_points[0], right_points[1], right_points[2], right_points[3], dx)


            elif continuity_order == 3:
                # 2nd-order accurate one-sided third derivative at boundary
    
                def d3_forward(f0, f1, f2, f3, f4, h):
                    return (-5*f0 + 18*f1 - 24*f2 + 14*f3 - 3*f4) / (2*h**3)

                def d3_backward(f0, f_1, f_2, f_3, f_4, h):
                    return (5*f0 - 18*f_1 + 24*f_2 - 14*f_3 + 3*f_4) / (2*h**3)

                N_points_eval = 5  # need f0..f4
                left_eval_points  = np.array([boundary_point - i*dx*normal_direction_boundary for i in  range(0, N_points_eval)])
                right_eval_points = np.array([boundary_point + i*dx*normal_direction_boundary for i in  range(0, N_points_eval)])

                try:
                    left_points  = model(left_eval_points)   # [f0, f_-1, f_-2, f_-3, f_-4]
                    right_points = model(right_eval_points)  # [f0, f1,  f2,  f3,  f4]
                except ValueError as e:
                    print("Error evaluating model for continuity check:", e)
                    continue

                left_value  = d3_backward(left_points[0], left_points[1], left_points[2], left_points[3], left_points[4], dx)
                right_value = d3_forward (right_points[0], right_points[1], right_points[2], right_points[3], right_points[4], dx)
                            
             
            else:
                raise NotImplementedError("Higher order continuity checks are not implemented yet")
        denom = np.abs(left_value) + np.abs(right_value)
        # avoid division by zero 
        smape = 0.0 if denom == 0 else 2 * np.abs(left_value - right_value) / denom
        # smape = np.abs(left_value - right_value) #overwrite smape since im not sure if i want to use it
        if smape > tol:
            return False, [smape], [x,y]
        max_discontinuity = max(max_discontinuity, smape)
            
        return True ,[max_discontinuity], [x,y]
    
def verify_continuity_all_edges(model: Callable[[NDArray], NDArray],
                                    vertices: NDArray,
                                    simplices: NDArray,
                                    continuity_order: int,
                                    dx: float = 1e-8,
                                    tol: float = 1e-5) -> tuple[bool, NDArray, list]:
       
        if continuity_order == -1:
            return True,np.array([ 0]),[0] 
       
        adjacent_simplices = SimplexGrid.find_adjacent_simplices(simplices)
        
        
        errors = []
        points = []
        global_continious = True
        for pair in adjacent_simplices:
            simplex1_idx = simplices[pair[0]]
            simplex2_idx = simplices[pair[1]]
            is_continuous, diff, [aoa,beta] = verify_continuity_single_edge(model,
                                                         vertices,
                                                         simplex1_idx,
                                                         simplex2_idx,
                                                         continuity_order,
                                                         dx,
                                                         tol)
            
            errors.append(diff)
            points.append( [aoa,beta])
            if not is_continuous:
                global_continious = False
            
            
            # if not is_continuous:
            #     return False, diff,  [aoa,beta]
        return global_continious, np.array(errors), points
    
    
if __name__ == "__main__": 
    from matplotlib import pyplot as plt
    
    x = np.random.rand(1000)
    
    autocorrelation(x, 0.95, dt = 1.)
    plt.show()


