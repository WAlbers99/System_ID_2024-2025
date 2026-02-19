import numpy as np
from numpy.typing import NDArray
import scipy.signal 
import scipy.stats 
import matplotlib.pyplot as plt
from typing import Callable, Optional, List
import os
from src.SimplexModule import Spline, Simplex
from src import Plotter

def autocorrelation(x:NDArray,  *, confidence_bounds: float= None, fignum:int = 0, dt:float = 1, title: str = "", correction: bool = False):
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
    
    
    y = x - np.mean(x)
    N = len(x)

        
    # Full autocorrelation
    corr_full = scipy.signal.correlate(x, x)
    corr = corr_full / np.max(corr_full)  # normalize to max=1
    
    lags = scipy.signal.correlation_lags(len(x), len(x), mode='full') * dt #scale indices such that it becomes time based

    #plot
    fig, ax = plt.subplots(num = fignum)
    ax.plot(lags, corr, color='k', label = 'raw residuals')
    
    if correction:
        corr_mean_corrected = scipy.signal.correlate(y,y )
        corr_mean_corrected = corr_mean_corrected / np.max(corr_mean_corrected)
        ax.plot(lags, corr_mean_corrected, color = 'orange', label ='mean corrected residuals')
        ax.text(float(lags[int(np.ceil(0.6*  len(lags)))]), -0.72, f'mean residual: {np.mean(x):.2e}', fontsize = 12)

    
    #plot formatting
    ax.set_xlim(xmin= min(lags), xmax = max(lags))
    if (dt != 1) or (type(dt) == float):ax.set_xlabel('lag [s]')
    else:ax.set_xlabel('lag index')
    ax.set_ylabel('Auto correlation')   
    ax.set_title(title)
    ax.set_ylim([-1,1])
    ax.minorticks_on()
    ax.grid(which='minor', linestyle=':', linewidth=0.5, color='gray', alpha=0.7)
    ax.grid(which='major', linestyle='-', linewidth=1, color='black', alpha=0.9)
    
    if confidence_bounds:
        alpha = 1 - confidence_bounds
        z = scipy.stats.norm.ppf(1-alpha*.5)
        conf_bounds = z / np.sqrt(N)
        
        ax.axhline(conf_bounds, color='r', linestyle='--', label=f'{round(confidence_bounds * 100,2)}% Confidence Bound')
        ax.axhline(-conf_bounds, color='r', linestyle='--')
    
        ax.legend(loc = 'lower left')
    
    
    plt.tight_layout()
    return ax



def auto_correlation_distinct_simplices(residuals: NDArray, Imap: NDArray, simplices: List[Simplex],*,confidence_bounds: float= None, 
                                        fignum:int = 0, dt:float = 1, title: str = "", correction: bool = True) -> int:
    """
    Plot autocorrelation of residuals for each simplex separately.
    
    Parameters
    ----------
    residuals : NDArray
        Array of residual values.
    Imap : NDArray
        Array mapping residuals to simplex IDs.
    simplices : List[Simplex]
        List of Simplex objects to process.
    confidence_bounds : float, optional
        Confidence level between 0 and 1. Default is None.
    fignum : int, optional
        Starting figure number. Default is 0.
    dt : float, optional
        Time resolution. Default is 1.
    title : str, optional
        Base title for plots. Default is empty string.
    correction : bool, optional
        Whether to apply mean correction. Default is True.
    
    Returns
    -------
    int
        The last figure number used.
    """
    for simplex in simplices:
        
        local_title = title + f" simplex {simplex.id}"
        
        autocorrelation(residuals[Imap == simplex.id],confidence_bounds= confidence_bounds, dt= dt, title = local_title, fignum= fignum, correction= correction)
        fignum +=1
    return fignum -1
    
        
    

def residual_1d_plot(
residuals: NDArray,
degree: int,
continuity_order: int,
fignum: int = 0,
ax: Optional[plt.Axes] = None,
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
    Returns
    -------
    ax : matplotlib.axes.Axes
        The axis with the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(num=fignum)
    
    #plot data 
    mean_residual = np.mean(residuals)
    ax.plot(residuals, color = 'k')
    ax.axhline(mean_residual, color='r', linestyle='--', label=f'Mean = {mean_residual:.5f}')
    

     
        
    #Labeling and formatting
    ax.set_xlabel('Data index')
    ax.set_ylabel('Spline residual')
    ax.set_title(f"Spline residual for degree {degree}, continuity = {continuity_order}")
    ax.minorticks_on()
    ax.grid(which='minor', linestyle=':', linewidth=0.5, color='gray', alpha=0.7)
    ax.grid(which='major', linestyle='-', linewidth=1, color='black', alpha=0.9)
    ax.legend()
    ax.set_xlim(0, len(residuals))
    # ax.set_ylim([0, max(residuals * 1.2)])
    plt.tight_layout()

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

        ax.plot(coefficients, label = f'degree={degree}, order={continuity_order}', color = 'k')
        ax.set_xlim([0, len(coefficients)])
        ax.set_ylim([0, max(coefficients * 1.2)])
        ax.set_xlabel('B-coefficient index')
        ax.set_ylabel('B-coefficient variance')
        ax.set_title(f"B-coefficient variances degree {degree}, order= {continuity_order}")
        ax.minorticks_on()
        ax.grid(which='minor', linestyle=':', linewidth=0.5, color='gray', alpha=0.7)
        ax.grid(which='major', linestyle='-', linewidth=1, color='black', alpha=0.9)
        if ax is None:
            ax.legend()
        plt.tight_layout()

        return ax

def B_coefficient_bounds(estimated_data: NDArray, coefficients: NDArray, degree, continuity_order, fignum: int = 0, ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Plot estimated data with B-coefficient bounds.
    
    Parameters
    ----------
    estimated_data : NDArray
        Array of estimated values from spline.
    coefficients : NDArray
        Array of B-coefficients.
    degree : int
        Degree of the spline.
    continuity_order : int
        Continuity order of the spline.
    fignum : int, optional
        Figure number. Default is 0.
    ax : matplotlib.axes.Axes, optional
        Existing axis to plot on. If None, a new figure is created.
    
    Returns
    -------
    ax : matplotlib.axes.Axes
        The axis used for plotting.
    """
    if ax is None:
        fig, ax = plt.subplots(num=fignum)

        ax.plot(estimated_data, label = f'Spline estimations', color= 'k')
        ax.set_xlim([0, len(estimated_data)])
        
        #make bounds
        ax.axhline(max(coefficients), color = 'r',label = 'B-coefficient bounds' )
        ax.axhline(min(coefficients), color = 'r' )

                
        ax.set_xlabel('Data index')
        ax.set_ylabel('Estimated data')
        ax.set_title(f"B-coefficient bounds degree {degree}, order= {continuity_order}")
        ax.minorticks_on()
        ax.grid(which='minor', linestyle=':', linewidth=0.5, color='gray', alpha=0.7)
        ax.grid(which='major', linestyle='-', linewidth=1, color='black', alpha=0.9)
        
        if ax is not None:
            ax.legend()

        plt.tight_layout()
        return ax
    
    
def verify_continuity_single_edge(model: Spline,
                                    simplex1_id: int,
                                    simplex2_id: int,
                                    continuity_order: int,
                                    dx: float = 1e-4,
                                    tol: float = 1e-2) -> tuple[bool, list, NDArray]:
    """
    Verify continuity conditions at a single edge between two simplices.
    
    Parameters
    ----------
    model : Spline
        The Spline model to verify.
    simplex1_id : int
        ID of the first simplex.
    simplex2_id : int
        ID of the second simplex sharing an edge.
    continuity_order : int
        Order of continuity to verify (0 for C0, 1 for C1, etc.).
    dx : float, optional
        Distance from edge for evaluation. Default is 1e-4.
    tol : float, optional
        Tolerance for continuity error. Default is 1e-2.
    
    Returns
    -------
    bool
        True if continuity is satisfied, False otherwise.
    list
        List of errors for each continuity order.
    NDArray
        Center point coordinates on the shared edge.
    """
    
    shared_vertices = model.tri.find_shared_vertices(simplex1_id, simplex2_id)
    
    # find the line through the shared edge and the line in normal direction y = a x
    dydx = shared_vertices[1].coordinates - shared_vertices[0].coordinates
    normal_direction_boundary = np.array([-dydx[1],dydx[0]])
    assert(dydx @ normal_direction_boundary) < 1e-6, "Normal direction calculation error"
    normal_direction_boundary = normal_direction_boundary/np.linalg.norm(normal_direction_boundary) 
    
    # make smape function for evaluation
    smape = lambda x1, x2: np.abs(x1 - x2) / (np.abs(x1) + np.abs(x2)) 
    
    center_point =  shared_vertices[0].midpoint(shared_vertices[1])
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

            left_evalation = model.directional_derivative(point_left, normal_direction_boundary, order)
            right_evaluation = model.directional_derivative(point_right, normal_direction_boundary, order)
        
        diff = smape(left_evalation, right_evaluation)
        errors.append(float(diff))
    
    max_error = max(errors)
    if max_error > tol:
        return False, errors, center_point
    
    return True, errors, center_point
        
        
    
def verify_continuity_all_edges(model: Spline,
                                    continuity_order: int,
                                    dx: float = 1e-8,
                                    tol: float = 1e-5) -> tuple[bool, NDArray, list]:
    """
    Verify continuity conditions at all edges in the spline model.
    
    Parameters
    ----------
    model : Spline
        The Spline model to verify.
    continuity_order : int
        Order of continuity to verify. Use -1 to skip verification.
    dx : float, optional
        Distance from edges for evaluation. Default is 1e-8.
    tol : float, optional
        Tolerance for continuity error. Default is 1e-5.
    
    Returns
    -------
    bool
        True if all edges satisfy continuity, False if any edge fails.
    NDArray
        Array of error lists for each edge.
    list
        List of center points for each edge.
    """
    if continuity_order == -1:
        return True,np.array([ 0]),[0] 
       
    adjacent_simplices =  model.tri.find_connected_simplices()
    
    
    errors = []
    points = []
    global_continious = True
    for simplex1_idx, simplex2_idx  in adjacent_simplices:
        
        is_continuous, diff, [aoa,beta] = verify_continuity_single_edge(model,
                                                        simplex1_idx,
                                                        simplex2_idx,
                                                        continuity_order,
                                                        dx,
                                                        tol)
        
        errors.append(diff)
        points.append( [aoa,beta])
        if not is_continuous:
            global_continious = False
    
    return global_continious, np.array(errors), points
    

def correlation_matrix(P: NDArray, simplex_labels: False, **kwargs) -> plt.Axes:
    """
    Plot correlation matrix from covariance matrix.
    
    Parameters
    ----------
    P : NDArray
        Covariance matrix to normalize into correlation matrix.
    simplex_labels : bool
        If True, label axes with simplex IDs instead of coefficient indices.
    **kwargs
        Keyword arguments including:
        - n_simplices (int): Number of simplices (required if simplex_labels is True).
    
    Returns
    -------
    ax : matplotlib.axes.Axes
        The axis containing the correlation matrix plot.
    """
    K = P / np.outer(np.sqrt(np.diag(P)), np.sqrt(np.diag(P)))
    ax = Plotter.plot_covariance_imshow(K, color_bar_name= r'$K_{ij}$')

    if simplex_labels:
        n_simplices = kwargs['n_simplices']
        
        n_b_coefficients_per_simplex = K.shape[0] / n_simplices
        xticks = np.arange(n_simplices) * n_b_coefficients_per_simplex #+ (n_b_coefficients_per_simplex - 1) / 2
        xlabels = [f"{i}" for i in range(n_simplices)]

        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels)
        ax.set_xlabel('Simplex id')
        ax.set_yticks(xticks)
        ax.set_yticklabels(xlabels)
        ax.set_ylabel('Simplex id')


    return ax

def covariance_matrix(P: NDArray, simplex_labels=False, **kwargs) -> plt.Axes:
    """
    Plot covariance matrix as an image.
    
    Parameters
    ----------
    P : NDArray
        Covariance matrix to plot.
    simplex_labels : bool, optional
        If True, label axes with simplex IDs instead of coefficient indices.
        Default is False.
    **kwargs
        Keyword arguments including:
        - n_simplices (int): Number of simplices (required if simplex_labels is True).
    
    Returns
    -------
    ax : matplotlib.axes.Axes
        The axis containing the covariance matrix plot.
    """
    ax = Plotter.plot_covariance_imshow(P, color_bar_name= r'$\sigma^2_{ij}$')

    if simplex_labels:
        n_simplices = kwargs['n_simplices']
        
        n_b_coefficients_per_simplex = P.shape[0] / n_simplices
        xticks = np.arange(n_simplices) * n_b_coefficients_per_simplex #+ (n_b_coefficients_per_simplex - 1) / 2
        xlabels = [f"{i}" for i in range(n_simplices)]

        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels)
        ax.set_xlabel('Simplex id')
        ax.set_yticks(xticks)
        ax.set_yticklabels(xlabels)
        ax.set_ylabel('Simplex id')


    return ax


if __name__ == "__main__": 
    from matplotlib import pyplot as plt
    # plotter = 
    x = np.random.rand(1000)
    
    autocorrelation(x, 0.95, dt = 1.)
    plt.show()


