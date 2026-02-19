from src.SimplexModule import Triangulation, generate_multi_indices, multinomial_coefficients
import scipy.linalg as spla
import numpy as np
from numpy.typing import NDArray
import scipy.stats
from typing import List, Callable
import inspect

class Spline():
    """Multivariate spline defined over a triangulation of simplices.

    This class manages a collection of simplex polynomial patches that
    together form a spline. It builds global regression and smoothness
    matrices, fits B-coefficients using a supplied solver, evaluates the
    spline and directional derivatives, and exposes convenience
    properties (global coefficient vector, names and coefficient
    locations).

    Attributes
    ----------
    tri : Triangulation
        Triangulation object containing `Simplex` instances used by the
        spline.
    polynomial_degree : int
        Degree of the polynomial basis on each simplex.
    continuity_order : int
        Order of continuity enforced between adjacent simplices.
    map_to_global_b_coefficients : dict
        Mapping from simplex id to slice indices in the global B vector.
    n_b_coefficients : int
        Total number of B-coefficients across all simplices.
    cov : NDArray
        Covariance matrix (estimated) for the global B-coefficients.
    N_datapoints : int or None
        Number of datapoints used in the most recent fit (set by
        `make_estimator`).
    B : NDArray
        Last assembled global regression matrix (stored for
        visualization/debugging).
    H : NDArray
        Last assembled smoothness matrix (stored for
        visualization/debugging).

    """

    def __init__(self, tri: Triangulation,
                 polynomial_degree: int, continuity_order: int):
        """Initialize a `Spline` over a triangulation.

        Parameters
        ----------
        tri : Triangulation
            Triangulation containing `Simplex` instances used by the
            spline.
        polynomial_degree : int
            Degree of each simplex polynomial basis.
        continuity_order : int
            Required continuity order across simplex boundaries
            (0 = C0 continuity, 1 = C1, ...). Use -1 for no
            continuity enforcement.
        """
        self.tri = tri
        self.polynomial_degree = polynomial_degree
        self.continuity_order = continuity_order
        
        # input validations
        self._validate_correct_order_simplices()
        self._validate_polynomial_degree_vs_continuity_order()
        
        # generate mapping between simplex id's and the global b_coefficients vector
        self.map_to_global_b_coefficients = self._build_simplex_to_global_mapping()
        self.n_b_coefficients = sum([len(self.map_to_global_b_coefficients[res]) for res in self.map_to_global_b_coefficients])
        
        # covariance matrix
        self.cov = np.full((self.n_b_coefficients, self.n_b_coefficients), np.nan)
        self.N_datapoints = None
        

    
    # public API
    def make_estimator(self, datapoints_c: NDArray, Y: NDArray, solver: Callable, **kwargs) -> None:
        """Fit the spline B-coefficients using a provided solver.

        The method constructs the global regression matrix `B` and the
        smoothness/continuity matrix `H`, calls `solver(B=..., Y=..., H=...)`
        and stores the returned B-coefficients and their covariance. The
        estimated residual variance is used to scale the covariance.

        Parameters
        ----------
        datapoints_c : NDArray
            Coordinates of datapoints in Cartesian or already mapped
            coordinate system expected by simplices (rows = points).
        Y : NDArray
            Observations/targets corresponding to `datapoints_c`.
        solver : Callable
            Solver function that accepts keyword arguments `B`, `Y`,
            `H` and returns `(b_coefficients, covariance)`.
        **kwargs : dict
            Additional keyword arguments forwarded to `solver` (only
            valid signature args are passed through).

        Notes
        -----
        After fitting, `self.cov` holds the estimated covariance matrix
        for the global B-coefficients and `self.N_datapoints` is set
        for confidence-interval calculations.
        """

        self.N_datapoints = len(Y)
        valid_solver_args = inspect.signature(solver).parameters.keys()
        solver_args = {key: value for key, value in kwargs.items() if key in valid_solver_args}
        
        # estimate B-coefficients
        B_global, Y_global, I_map = self._build_regression_matrices( datapoints_c, Y)
        H_global = self._build_smoothness_matrix()
        b_coefficients, covariance = solver(B = B_global,Y =  Y_global,H = H_global, **solver_args)
        self._set_B_coefficients(b_coefficients)
        
        
        # estimate covariance matrix
        estimation = self.eval(datapoints_c)
        error = estimation - Y
        training_var = (error.T @ error) / (len(Y) - self.n_b_coefficients)
        self.cov = training_var * covariance
        
        # store matrices for visualisation
        self.H = H_global
        self.B = B_global
        
    def is_in(self, datapoints_c: NDArray) -> NDArray[np.bool]:
        """Return boolean mask of points that lie inside any simplex.

        Parameters
        ----------
        datapoints_c : NDArray
            Array of query points (rows = points).

        Returns
        -------
        NDArray[np.bool_]
            1D boolean array where True indicates the corresponding
            point falls inside at least one simplex of the triangulation.
        """

        result = np.full(datapoints_c.shape[0], np.False_)
        for simplex in self.tri.simplices:
            
            mask = simplex.point_is_in(datapoints_c)
            result[mask] = np.True_
        
        return result
    
    def find_simplex(self, datapoints_c: NDArray) -> NDArray[np.int_]:
        """Return the simplex id for each query point.

        Points outside all simplices will have `nan` in the returned
        array.

        Parameters
        ----------
        datapoints_c : NDArray
            Array of query points (rows = points).

        Returns
        -------
        NDArray[np.int_]
            1D array of simplex ids or `nan` for points outside.
        """

        result = np.full(datapoints_c.shape[0], np.nan)
        for simplex in self.tri.simplices:
            
            mask = simplex.point_is_in(datapoints_c)
            result[mask] = simplex.id
        
        return result
    
    def eval(self, datapoints_c: NDArray) -> NDArray:
        """Evaluate the spline at the provided query points.

        This iterates over simplices, evaluates the local polynomial on
        points that fall inside that simplex, and assembles the global
        result vector.

        Parameters
        ----------
        datapoints_c : NDArray
            Query points to evaluate (rows = points). If a 1-D array is
            provided it will be treated as a single point.

        Returns
        -------
        NDArray
            1-D array of evaluated spline values corresponding to each
            input point.
        """

        # make sure that the correct shape is there for generating the results vector
        if datapoints_c.ndim ==1:
           datapoints_c.reshape(1,-1)
        results = np.full(datapoints_c.shape[0], np.nan)
        
        # looping all the simplices to evaluate the correct simplex
        # evaluate the simplex polynomials at the simplex class level.
        for simplex in self.tri.simplices:
            
            is_in_simplex = simplex.point_is_in(datapoints_c)
            results[is_in_simplex] = simplex.eval(datapoints_c[is_in_simplex])
        
        return results
            
    def directional_derivative(self, datapoints_c: NDArray, direction: NDArray, order ) -> NDArray:
        """Compute directional derivative of the spline at query points.

        For each point (and matching `direction` vector) the method
        finds the containing simplex and delegates the derivative
        computation to the simplex implementation.

        Parameters
        ----------
        datapoints_c : NDArray
            Query points (rows = points).
        direction : NDArray
            Direction vectors for which the derivative is computed.
            Must have the same shape / number of rows as
            `datapoints_c`.
        order : int
            Derivative order (non-negative integer).

        Returns
        -------
        NDArray
            1-D array of directional derivative values (one per point).
        """

        # make sure that the correct shape is there for generating the results vector
        if datapoints_c.ndim ==1:
           datapoints_c = datapoints_c.reshape(1,-1)
        if direction.ndim ==1:
            direction = direction.reshape(1,-1)
           
           
        assert (datapoints_c.shape == direction.shape)
        
        n_datapoints = datapoints_c.shape[0]
        results = np.full(n_datapoints, np.nan)
        
        
        
        # looping all the simplices to evaluate the correct simplex
        # evaluate the simplex polynomials at the simplex class level.
        for simplex in self.tri.simplices:
            
            is_in_simplex = simplex.point_is_in(datapoints_c)
            
            if (n_datapoints ==1 and not is_in_simplex) or not is_in_simplex.all():
                continue
                        
            results[is_in_simplex] = simplex.directional_derivative(datapoints_c[is_in_simplex], direction[is_in_simplex], order)
        
        return results
    # spline properties
    @property
    def B_coefficient_names(self)-> NDArray[np.str_]:
        """Return global names for each B-coefficient.

        The names are assembled by concatenating the `B_coefficients_names`
        attribute from each simplex in triangulation order.

        Returns
        -------
        NDArray[np.str_]
            List-like (1-D) collection of coefficient name strings.
        """

        names = []
        
        for simplex in self.tri.simplices:
            names.extend(simplex.B_coefficients_names)
        return names
    
    @property
    def location_b_coefficients_cartesian(self) -> NDArray:
        """Return cartesian locations of every B-coefficient.

        Each simplex provides the Cartesian coordinates of its local
        B-coefficients. This property stacks these locations in the same
        order as the global coefficient vector.

        Returns
        -------
        NDArray
            2-D array of shape (n_b_coefficients, spatial_dim).
        """

        locations = []
        
        for simplex in self.tri.simplices:
            locations.append(simplex.location_b_coefficients_cartesian)
        return np.vstack(locations)
    
    @property
    def B_coefficients(self) -> NDArray[np.float64]:
        """Return the global B-coefficient vector.

        The vector is assembled by concatenating each simplex's local
        `B_coefficients` in triangulation order.

        Returns
        -------
        NDArray[np.float64]
            1-D array of length `self.n_b_coefficients`.
        """

        coefficients = []

        for simplex in self.tri.simplices:
            coefficients.append(simplex.B_coefficients)

        return np.concatenate(coefficients)
       
    def companion_spline(self, datapoints_c: NDArray, confidence_level_percentage= 5):
        """Compute a companion (confidence) spline envelope.

        Uses the estimated coefficient covariance to compute a scaled
        standard-error envelope for the spline prediction at
        `datapoints_c`.

        Parameters
        ----------
        datapoints_c : NDArray
            Query points to evaluate the envelope at (rows = points).
        confidence_level_percentage : float, optional
            Two-sided confidence level percent (default 5 → 95% CI),
            used to compute the t-quantile scale factor.

        Returns
        -------
        NDArray
            1-D array of envelope half-widths for each query point.
        """

        alpha = confidence_level_percentage / 100 / (2 * self.n_b_coefficients)
        
        scaling_factor =scipy.stats.t.ppf(1 - alpha,self.N_datapoints - self.n_b_coefficients) 
        print(f"scaling factor companion spline: {scaling_factor}")
        covs = np.sqrt(np.diag(self.cov))
        
        
        # make sure that the correct shape is there for generating the results vector
        if datapoints_c.ndim ==1:
           datapoints_c.reshape(1,-1)
        results = np.full(datapoints_c.shape[0], np.nan)
        
        # looping all the simplices to evaluate the correct simplex
        # evaluate the simplex polynomials at the simplex class level.
        for simplex in self.tri.simplices:
            
            B, valid_points  = simplex.make_regression_matrix(datapoints_c)
            coef_indices = self.map_to_global_b_coefficients[simplex.id]
            
            results[valid_points] = scaling_factor *B[valid_points] @ covs[coef_indices]
            
        return results
        
    
    # internal building functions
    def _build_regression_matrices(self, datapoints_c: NDArray, Y: NDArray) -> NDArray:
        """Assemble the global regression matrix `B` and stacked `Y`.

        Iterates over simplices, asks each simplex for its local design
        matrix and valid-row mask, and blocks these into a global
        `B` matrix. Also collects a stacked `Y` vector and an index map
        indicating the originating simplex for each stacked row.

        Parameters
        ----------
        datapoints_c : NDArray
            Query points (rows = points).
        Y : NDArray
            Observations corresponding to `datapoints_c`.

        Returns
        -------
        tuple
            `(B_global, Y_global, Imap)` where `B_global` is a block-diagonal
            design matrix, `Y_global` is the stacked observations array,
            and `Imap` maps each stacked row back to the originating
            simplex id.
        """

        # make lists to store the results which are later used to make the (block) matrices/vectors
        blocks = []
        y_stacking = []
        Imap = []
    
        for simplex in self.tri.simplices:
            B_local, valid_row_in_B = simplex.make_regression_matrix(datapoints_c)
            
            # append to the lists
            blocks.append(B_local[valid_row_in_B])
            y_stacking.append(Y[valid_row_in_B])
            Imap.append(simplex.id * np.ones(len(Y[valid_row_in_B])))

        # Assemble the global matrices
        B_global = spla.block_diag(*blocks)
        Y_global = np.concatenate(y_stacking)
        Imap = np.concatenate(Imap)
            
        
        return B_global, Y_global, Imap
        
    def _build_smoothness_matrix(self):
        """Build the global smoothness (continuity) constraint matrix `H`.

        For each connected simplex pair and for each continuity order up
        to `self.continuity_order` the corresponding local smoothness
        rows are constructed and stacked into the global `H` matrix.

        Returns
        -------
        NDArray
            2-D array where each row corresponds to a linear continuity
            constraint on the global B-coefficients. If
            `continuity_order == -1` an empty placeholder is returned.
        """

        connected_simplices = self.tri.find_connected_simplices()
        
        H = []
        
        if self.continuity_order == -1:
            return np.zeros((2,self.n_b_coefficients))
        
        for order in range(self.continuity_order+1):
            for id1, id2 in connected_simplices:
                
                H.append(self._local_smoothness_matrix(id1,id2,order))
            
            
        
        return np.vstack(H)  
    
    def _set_B_coefficients(self, B_coefficients: NDArray) -> None:
        """Distribute the global `B_coefficients` vector to simplices.

        Parameters
        ----------
        B_coefficients : NDArray
            Global 1-D B-coefficient vector whose entries will be
            assigned to each simplex according to
            `self.map_to_global_b_coefficients`.
        """

        # go over all simplices in the triangulation
        for simplex in self.tri.simplices:            
            simplex.set_B_coefficients(B_coefficients[self.map_to_global_b_coefficients[simplex.id]])
        

        
     
    def _build_simplex_to_global_mapping(self) -> dict[int, List[int]]:
        """Create mapping from simplex ids to global coefficient indices.

        Returns
        -------
        dict[int, List[int]]
            Dictionary where keys are simplex ids and values are 1-D
            integer arrays of global indices into the concatenated
            B-coefficient vector.
        """

        start_pointer = 0
        mapping = {}
        for simplex in self.tri.simplices:
            end_point = start_pointer + simplex.n_b_coefficients
            mapping[simplex.id] = np.array(list(range(start_pointer, end_point)))
            
            start_pointer = end_point
        return mapping
            
            
    def _local_smoothness_matrix(self, simplex_id1: int, simplex_id2: int, desired_order: int) -> NDArray:
        """Construct local smoothness rows between two adjacent simplices.

        Parameters
        ----------
        simplex_id1, simplex_id2 : int
            IDs of the adjacent simplices.
        desired_order : int
            Derivative order (0 => function value continuity).

        Returns
        -------
        NDArray
            2-D array with one or more constraint rows for this pair.
        """

        simplex1 = self.tri.get_simplex(simplex_id1)
        simplex2 = self.tri.get_simplex(simplex_id2)
        simplex2 = self.tri.get_simplex(simplex_id2)
        
        # find the edge and the out of edge vertex
        edge_vertices = self.tri.find_shared_vertices(simplex_id1, simplex_id2)
        out_vertex_1, out_vertex_2 = self.tri.find_out_of_edge_vertices(simplex_id1, simplex_id2)
        
        # check that we get a feasible input, 
        # dont have to check the vertices as that is done in the retrieval itself
        if len(edge_vertices) != simplex1.n_vertices - 1:
            raise ValueError(f'{simplex1} and {simplex2} do not share an edge')

        
        index_out_vertex_1 = simplex1.position_vertex(out_vertex_1.id)

       # The edge consists of n-1 vertices, where n is total amount of indices
        left_multi_indices = generate_multi_indices(simplex1.n_vertices,self.polynomial_degree)
        mask = left_multi_indices[:,index_out_vertex_1] == desired_order
        left_multi_indices = left_multi_indices[mask.ravel()]
        expension_terms =  generate_multi_indices(simplex1.n_vertices,desired_order)
        
        
        # map k0, k1 from LH to k0,k1 on RH
        right_multi_indicies = np.zeros(left_multi_indices.shape)
        edge_vertices_idx_1 = simplex1.position_vertex([vertex.id for vertex in edge_vertices])
        edge_vertices_idx_2 = simplex2.position_vertex([vertex.id for vertex in edge_vertices])
        right_multi_indicies[:,edge_vertices_idx_2] = left_multi_indices[:,edge_vertices_idx_1]

        
        # calculate the coordinates of the continuity point with respect to the continuity plane
        bary_out_vertex_1 = simplex2._to_barry(out_vertex_1.coordinates.reshape(1,-1))
        H_two_simplices = []
        
        for left_multi_index, right_multi_index in zip(left_multi_indices,right_multi_indicies):
            # get a clean row to 
            H_row = np.zeros(self.n_b_coefficients)
            final_multi_indics_RH = []
            
            
            # get all the correct multi indices for the rh side
            for term in expension_terms:
                final_multi_indics_RH.append(right_multi_index + term)
            
            
            # calculate the terms for the RH side of the equal sign at 73
            RH_entries = multinomial_coefficients(expension_terms)* simplex2.get_basis_function(bary_out_vertex_1, expension_terms)
            
        
            # first find the index in the b-coefficient vector for the multi indices and map that to the global vector
            LH_index_local = simplex1.find_index_multi_index(left_multi_index)
            H_row[self.map_to_global_b_coefficients[simplex1.id][LH_index_local]] = -1.0
                
            RH_index_local = simplex2.find_index_multi_index(final_multi_indics_RH)
            H_row[self.map_to_global_b_coefficients[simplex2.id][RH_index_local]] = RH_entries

            H_two_simplices.append(H_row)
 
        
        return np.vstack(H_two_simplices)
        
        
   
    #    validation functions
    def _validate_correct_order_simplices(self) -> None:
        """Validate that all simplices use the spline's polynomial degree.

        Raises
        ------
        ValueError
            If any simplex has a different `polynomial_degree` than the
            spline.
        """

        for simplex in self.tri.simplices:
            
            if  simplex.polynomial_degree != self.polynomial_degree:
                raise ValueError(f"inconsistent polynomial degree ({simplex.polynomial_degree}) for simplex {simplex.id}  and B-spline ({self.polynomial_degree})")
    
    def _validate_polynomial_degree_vs_continuity_order(self) -> None:
        """Ensure the polynomial degree is strictly greater than the continuity order.

        Raises
        ------
        ValueError
            If `polynomial_degree` is not larger than `continuity_order`.
        """

        if self.polynomial_degree > self.continuity_order:
            return

        raise ValueError(f"Spline degree ({self.polynomial_degree}) must be larger than continuity order {self.continuity_order} ")
           
       
        
       