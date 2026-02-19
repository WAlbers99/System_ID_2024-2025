# System Identification Assignment

## Usage

1. Open the main file corresponding to the chapter.
2. Set the Boolean flags as needed.
3. Run the script.
4. Results will be generated automatically in the "results" folder.
5. For main1/2.py the open plots will be from the selected model which can be chosen at the start of the script. For main3.py. You can comment in the section below:         # comment out when running wanting to run all the parameters
to only run the selected model


## Overview

The main files used to generate the results for the different chapters of the assignment/report are located in the corresponding "main.py" files.

Running a main file for a specific chapter will generate the required outputs inside the "results" folder for each degree/order.  
This folder contains:

- parameter vectors
- parameter covariance matrices
- plots
- RMSE results

The RMSE, relative RMSE, mean residual and mean data are stored in ".json" files, while the parameter vectors and covariance matrices are stored as ".csv" files.

I have included my results in the a seperate folder since it takes quite a while to generate all the results yourself when you're saving the figures
(especially main3).
This folder is called: "MyResults"

---

## Code Structure

The repository is divided into two main parts:

1. **Main files**  
   These execute the tasks required for the assignment chapters.

2. **Source code**  
   Contains the implementation of estimators, filters, spline models and utilities.

Results are saved in "results" directories. These folders are created automatically when a main file is executed if they do not already exist.

---

## Data

The filtered KF dataset

F16traindata_CMab_2025_filtered.csv

is stored in the "data" folder together with the raw data.

---

## Configuration Flags

Each main file contains Boolean flags at the top that allow parts of the workflow to be switched on or off.

Example:

- If the IEKF has already been run and the filtered data has not changed, the "RUNIEKF" flag can be set to "False".

---

## Common Errors

### FileNotFoundError

FileNotFoundError: No such file or directory: 'results1\modelorder_6\theta.csv'


This usually means the parameters were not saved because "STORERESULTS" was set to "False".

Enable "STORERESULTS" and rerun the file with the required flags enabled (e.g. "RUNIEKF", "RUNLSE", or "RUNSPLINES").

---

### No plots in the results directory

Check whether the plotting/saving flags in the main file are enabled.

---

## Source Code Modules

### Kalman Filter

- **IEKF.py**  
  Implements the Iterated Extended Kalman Filter as described in the lectures.

- **NLSystem.py**  
  Wrapper class that stores system dynamics, measurement functions and noise matrices.

---

### Simplex / Spline Modules

- **Vertex.py**  
  Dataclass storing the cartesian location of a vertex together with a vertex ID.

- **SimplexClass.py**  
  Implements the simplex polynomial estimator and contains the logic for evaluation and directional derivatives.

- **Triangulation.py**  
  Container class used to organise the triangulation, validate it and determine shared edges for the smoothness matrix.

- **Spline.py**  
  Generates simplex splines.  
  Constructs the global B matrix by assembling the local matrices from each simplex and builds the smoothness matrix.

- **solver.py**  
  Contains implementations of the null-space method and the Lagrangian multiplier method using iterative solvers.

- **grid.py**  
  Functions for generating vertex grids and connecting vertices into simplices.  
  Only a subset of these functions is used directly in the main files.

- **util.py**  
  Utility functions for generating multi-indices and multinomial coefficients.

---

### Least Squares Estimator

- **LeastSquareEstimator.py**  
  Implements the general OLS estimator and polynomial model evaluation.

---

### Data Handling

- **dataprocessor.py**  
  Handles preprocessing, dataset splitting and storing/loading of parameter estimation results.

- **loader.py**  
  Responsible for loading raw data, filtered data and storing IEKF results.

---

### Plotting

- **Plotter.py**  
  Wrapper around matplotlib to keep plots consistent across the project.

---

### Validation

Contains functions used for validation such as autocorrelation analysis and continuity checks between simplices.

---

