import numpy as np
import scipy.signal 
import scipy.stats 
import matplotlib.pyplot as plt
from typing import Optional
import os


def autocorrelation(x:np.ndarray, confidence_bounds: float= None, fignum:int = 0, dt:float = 1, title: str = ""):
    """ 
    Plot the autocorrelation of a 1D signal with optional confidence bounds.
    Parameters
    ----------
    x : np.ndarray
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
    lags = np.arange(-N + 1, N) *dt #scale indices such that it becomes time based
    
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
        z = scipy.stats.norm.ppf(1-alpha*.5)
        conf_bounds = z / np.sqrt(N)
        
        ax.axhline(conf_bounds, color='r', linestyle='--', label=f'{round(confidence_bounds * 100,2)}% Confidence Bound')
        ax.axhline(-conf_bounds, color='r', linestyle='--')
    
        ax.legend()
    
    
    
    return ax
    
def residual_1d_plot(
residuals: np.ndarray,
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
    residuals : np.ndarray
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
    coefficients: np.ndarray,
    degree: int,
    continuity_order: int,
    fignum: int = 0,
    ax: Optional[plt.Axes] = None) -> plt.Axes:
        """
        Plot 1D variances of B-coefficients for a B-spline or similar basis function.

        Parameters
        ----------
        coefficients : np.ndarray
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

def B_coefficient_bounds(data:np.ndarray,estimated_data:np.ndarray, coefficients:np.ndarray, degree, continuity_order, fignum: int = 0,ax: Optional[plt.Axes] = None):
        if ax is None:
            fig, ax = plt.subplots(num=fignum)

        ax.plot(coefficients, label = f'B-coefficient values', color= 'b')
        
        #make bounds
        ax.axhline(max(data), color = 'r',label = 'Data bounds' )
        ax.axhline(min(data), color = 'r' )

        ax.axhline(max(estimated_data), color = 'g', label = 'Polynomial bounds' )
        ax.axhline(min(estimated_data), color = 'g')
        
        
        
        ax.set_xlabel('Data index')
        ax.set_ylabel('Estimated data')
        ax.set_title(f"B-coefficient bounds degree {degree}, continuity= {continuity_order}")
        ax.grid(True)
        
        if ax is not None:
            ax.legend()

        return ax
    

def load_rmse_grid(results_dirs:str, type_value: int):
    """
    Load RMSE-related metrics from a grid of model and continuity order directories.

    This function traverses a directory structure organized by model and continuity orders,
    reads RMSE data from specified result files, and returns the collected data along with
    corresponding model and continuity orders.

    Directory structure is expected to follow this format:
        results_dirs/
            model_order_*/            # e.g., model_order_2
                continuity_order_*/   # e.g., continuity_order_1
                    [result_file].csv # Based on type_value

    Parameters
    ----------
    results_dirs : str
        Path to the root results directory containing subdirectories for model orders.
    type_value : int
        Index to select one of the result files:
            0 -> 'trainiing.csv'
            1 -> 'own_validation.csv'
            2 -> 'special_validation.csv'

    Returns
    -------
    Tuple of np.ndarray:
        - rmse_lists (np.ndarray): Array of shape (3, N), where each column contains:
            [0] RMSE,
            [1] RMSE as a percentage,
            [2] Mean of the data.
        - model_order_list (np.ndarray): Array of model orders corresponding to each row.
        - continuity_order_lists (np.ndarray): Array of continuity orders corresponding to each row.
    """
    typename = ['training.csv', 'own_validation.csv', 'special_validation.csv']
    model_order_dirs = os.listdir(results_dirs)
    
    model_order_list =[]
    continuity_order_lists =[]
    rmse_lists = []
    
    for model_order_dir in model_order_dirs:
        model_order_list.append(int(model_order_dir.split("_")[-1]))
        local_dir = os.path.join(results_dirs,model_order_dir)
        cont_order_dirs = os.listdir(local_dir)
        
        for cont_order_dir in cont_order_dirs:
            continuity_order_lists.append(int(cont_order_dir.split("_")[-1]))
            filename = os.path.join(local_dir,cont_order_dir,typename[type_value])
            results = np.loadtxt(filename)
            rmse_lists.append(results)
            

    return np.array(rmse_lists).T, np.array(model_order_list), np.array(continuity_order_lists)
    
    
    
    
    
if __name__ == "__main__": 
    from matplotlib import pyplot as plt
    
    x = np.random.rand(1000)
    
    autocorrelation(x, 0.95, dt = 1.)
    plt.show()


