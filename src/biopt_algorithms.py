"""
Algorithms for solving bilevel portfolio optimization problems
with uncertainty in the expected return vector and covariance matrix.
"""

import numpy as np
from opt_mu_sigma import *

def check_obj_convergence(prev_obj_value, current_obj_value, obj_tol):
    """Check convergence of the outer objective function.

    Input:
        prev_obj_value: objective value from the previous iteration
        current_obj_value: objective value from the current iteration
        obj_tol: convergence tolerance for the objective value

    Output:
        True if the convergence criterion is satisfied, False otherwise
    """
    obj_change = abs(current_obj_value - prev_obj_value)
    return obj_change < obj_tol 


def check_x_convergence(prev_x_optimal, current_x_optimal, tol_x):
    """Check convergence of the portfolio weights.

    Input:
        prev_x_optimal: portfolio weights from the previous iteration
        current_x_optimal: portfolio weights from the current iteration
        tol_x: convergence tolerance for the portfolio weights

    Output:
        True if the convergence criterion is satisfied, False otherwise
    """
    x_change = np.linalg.norm(current_x_optimal - prev_x_optimal)
    return x_change < tol_x


# Bilevel optimization with box uncertainty for mu and box uncertainty for Sigma 
def biopt_box_box(mu_sample, risk_aversion, delta, Sigma_lower, Sigma_upper, x0, tolerance, max_iterations):
    """Solve the bilevel problem with box uncertainty sets for mu and Sigma.

    Input:
        mu_sample: sample mean return vector
        risk_aversion: risk-aversion parameter
        delta: uncertainty-set parameter for mu
        Sigma_lower: lower bounds for the covariance matrix
        Sigma_upper: upper bounds for the covariance matrix
        x0: initial portfolio weights
        tolerance: convergence tolerance
        max_iterations: maximum number of iterations

    Output:
        best_x_optimal: portfolio weights corresponding to the best objective value found during the iterations
    """
    
    n = len(mu_sample)
   
    iteration = 0
    x = x0
    obj_optimal = None
    obj_values = []
    prev_obj_value = float('inf')
    best_obj_value = float('inf')  
    best_x_optimal = None

    while True:
        iteration += 1

        # Solve the inner problem for the expected return vector
        mu_optimal = solve_inner_problem_mu_box(x0, mu_sample, delta)

        # Solve the inner problem for the covariance matrix
        Sigma_optimal = solve_inner_problem_Sigma_box(x0, n, Sigma_lower, Sigma_upper)

        L_optimal = np.linalg.cholesky(Sigma_optimal)
        x_optimal, _, obj_optimal = solve_outer_problem(n, risk_aversion, mu_optimal, L_optimal)
    
        obj_values.append(obj_optimal)

        # Initialize the best solution with the first solution found
        if best_x_optimal is None:
            best_x_optimal = x_optimal

        # Update the best solution if the objective value decreases
        if obj_optimal < best_obj_value:
            best_obj_value = obj_optimal
            best_x_optimal = x_optimal

        # Stop if the objective value increases
        if obj_optimal > prev_obj_value:
            break  

        # Check convergence in the objective function
        if check_obj_convergence(prev_obj_value, obj_optimal, tolerance):
            #print(f"Converged at iteration {iteration}")
            break

        # Check convergence in the portfolio weights
        if check_x_convergence(x, x_optimal, tolerance):
            #print(f"Converged at iteration {iteration}")
            break

        # Stop if the maximum number of iterations is reached
        if iteration >= max_iterations:
            break

        # Update variables for next iteration
        x = x_optimal
        prev_obj_value = obj_optimal

    return best_x_optimal


# Bilevel optimization with box uncertainty for mu and ellipsoidal uncertainty for Sigma
def biopt_box_ellips(T, mu_sample, Sigma_sample, risk_aversion, delta, alpha, x0, tolerance, max_iterations):
    """Solve the bilevel problem with box uncertainty for mu and ellipsoidal uncertainty for Sigma.

    Input:
        T: sample size
        mu_sample: sample mean return vector
        Sigma_sample: sample covariance matrix
        risk_aversion: risk-aversion parameter
        delta: uncertainty-set parameter for mu
        alpha: confidence level for the uncertainty set of Sigma
        x0: initial portfolio weights
        tolerance: convergence tolerance
        max_iterations: maximum number of iterations

    Output:
        best_x_optimal: portfolio weights corresponding to the best objective value found during the iterations
    """

    n = len(mu_sample)

    iteration = 0
    x = x0
    obj_optimal = None
    obj_values = []
    prev_obj_value = float('inf')
    best_obj_value = float('inf')  
    best_x_optimal = None

    while True:
        iteration += 1

        # Solve the inner problem for the expected return vector
        mu_optimal = solve_inner_problem_mu_box(x0, mu_sample, delta)

        # Solve the inner problem for the covariance matrix
        Sigma_optimal = solve_inner_problem_Sigma_ellips(x0, n, T, Sigma_sample, alpha)

        L_optimal = np.linalg.cholesky(Sigma_optimal)
        x_optimal, _, obj_optimal = solve_outer_problem(n, risk_aversion, mu_optimal, L_optimal)
    
        obj_values.append(obj_optimal)

        # Initialize the best solution with the first solution found
        if best_x_optimal is None:
            best_x_optimal = x_optimal

        # Update the best solution if the objective value decreases
        if obj_optimal < best_obj_value:
            best_obj_value = obj_optimal
            best_x_optimal = x_optimal

        # Stop if the objective value increases
        if obj_optimal > prev_obj_value:
            break  

        # Check convergence in the objective function
        if check_obj_convergence(prev_obj_value, obj_optimal, tolerance):
            break

        # Check convergence in the portfolio weights
        if check_x_convergence(x, x_optimal, tolerance):
            break

        # Stop if the maximum number of iterations is reached
        if iteration >= max_iterations:
            break

        # Update variables for next iteration
        x = x_optimal
        prev_obj_value = obj_optimal

    return best_x_optimal


# Bilevel optimization with box uncertainty for mu and vectorization-based uncertainty for Sigma
def biopt_box_vec(tableRend, mu_sample, Sigma_sample,  risk_aversion, delta, alpha, n_bootstrap, bootstrap, x0, tolerance, max_iterations):
    """Solve the bilevel problem with box uncertainty for mu and vectorization-based uncertainty for Sigma.

    Input:
        tableRend: matrix of asset returns
        mu_sample: sample mean return vector
        Sigma_sample: sample covariance matrix
        risk_aversion: risk-aversion parameter
        delta: uncertainty-set parameter for mu
        alpha: confidence level for the uncertainty set of Sigma
        n_bootstrap: number of bootstrap samples
        bootstrap: whether to estimate S_Sigma using bootstrap resampling
        x0: initial portfolio weights
        tolerance: convergence tolerance
        max_iterations: maximum number of iterations

    Output:
        best_x_optimal: portfolio weights corresponding to the best objective value found during the iterations
    """
    
    n = len(mu_sample)
    T = len(tableRend)
    
    iteration = 0
    x = x0
    obj_optimal = None
    obj_values = []
    prev_obj_value = float('inf')
    best_obj_value = float('inf')  
    best_x_optimal = None

    while True:
        iteration += 1

        # Solve the inner problem for the expected return vector
        mu_optimal = solve_inner_problem_mu_box(x0, mu_sample, delta)
        
        # Solve the inner problem for the covariance matrix
        Sigma_optimal = solve_inner_problem_Sigma_vec(x0, n, T, tableRend, Sigma_sample, alpha, n_bootstrap, bootstrap) 

        L_optimal = np.linalg.cholesky(Sigma_optimal)
        x_optimal, _, obj_optimal = solve_outer_problem(n, risk_aversion, mu_optimal, L_optimal)
    
        obj_values.append(obj_optimal)

        # Initialize the best solution with the first solution found
        if best_x_optimal is None:
            best_x_optimal = x_optimal

        # Update the best solution if the objective value decreases
        if obj_optimal < best_obj_value:
            best_obj_value = obj_optimal
            best_x_optimal = x_optimal

        # Stop if the objective value increases
        if obj_optimal > prev_obj_value:
            break  

        # Check convergence in the objective function
        if check_obj_convergence(prev_obj_value, obj_optimal, tolerance):
            break

        # Check convergence in the portfolio weights
        if check_x_convergence(x, x_optimal, tolerance):
            break

        # Stop if the maximum number of iterations is reached
        if iteration >= max_iterations:
            break

        # Update variables for next iteration
        x = x_optimal
        prev_obj_value = obj_optimal

    return best_x_optimal


# Bilevel optimization with ellipsoidal uncertainty for mu and box uncertainty for Sigma
def biopt_ellips_box(T, mu_sample, Sigma_sample,  risk_aversion, alpha, Sigma_lower, Sigma_upper, x0, tolerance, max_iterations):
    """Solve the bilevel problem with ellipsoidal uncertainty for mu and box uncertainty for Sigma.

    Input:
        T: sample size
        mu_sample: sample mean return vector
        Sigma_sample: sample covariance matrix
        risk_aversion: risk-aversion parameter
        alpha: confidence level for the uncertainty set of mu
        Sigma_lower: lower bounds for the covariance matrix
        Sigma_upper: upper bounds for the covariance matrix
        x0: initial portfolio weights
        tolerance: convergence tolerance
        max_iterations: maximum number of iterations

    Output:
        best_x_optimal: portfolio weights corresponding to the best objective value found during the iterations
    """
    
    n = len(mu_sample)
    
    iteration = 0
    x = x0
    obj_optimal = None
    obj_values = []
    prev_obj_value = float('inf')
    best_obj_value = float('inf')  
    best_x_optimal = None

    while True:
        iteration += 1

        # Solve the inner problem for the expected return vector
        mu_optimal = solve_inner_problem_mu_ellips(x0, mu_sample, Sigma_sample, alpha, T)
        
        # Solve the inner problem for the covariance matrix
        Sigma_optimal = solve_inner_problem_Sigma_box(x0, n, Sigma_lower, Sigma_upper)

        L_optimal = np.linalg.cholesky(Sigma_optimal)
        x_optimal, _, obj_optimal = solve_outer_problem(n, risk_aversion, mu_optimal, L_optimal)
    
        obj_values.append(obj_optimal)

        # Initialize the best solution with the first solution found
        if best_x_optimal is None:
            best_x_optimal = x_optimal

        # Update the best solution if the objective value decreases
        if obj_optimal < best_obj_value:
            best_obj_value = obj_optimal
            best_x_optimal = x_optimal

        # Stop if the objective value increases
        if obj_optimal > prev_obj_value:
            break  

        # Check convergence in the objective function
        if check_obj_convergence(prev_obj_value, obj_optimal, tolerance):
            break

        # Check convergence in the portfolio weights
        if check_x_convergence(x, x_optimal, tolerance):
            break

        # Stop if the maximum number of iterations is reached
        if iteration >= max_iterations:
            break

        # Update variables for next iteration
        x = x_optimal
        prev_obj_value = obj_optimal

    return best_x_optimal


# Bilevel optimization with ellipsoidal uncertainty for mu and Sigma
def biopt_ellips_ellips(T, mu_sample, Sigma_sample,  risk_aversion, alpha, x0, tolerance, max_iterations):
    """Solve the bilevel problem with ellipsoidal uncertainty for both mu and Sigma.

    Input:
        T: sample size
        mu_sample: sample mean return vector
        Sigma_sample: sample covariance matrix
        risk_aversion: risk-aversion parameter
        alpha: confidence level for the uncertainty sets
        x0: initial portfolio weights
        tolerance: convergence tolerance
        max_iterations: maximum number of iterations

    Output:
        best_x_optimal: portfolio weights corresponding to the best objective value found during the iterations
    """
    
    n = len(mu_sample)
    
    iteration = 0
    x = x0
    obj_optimal = None
    obj_values = []
    prev_obj_value = float('inf')
    best_obj_value = float('inf')  
    best_x_optimal = None

    while True:
        iteration += 1

        # Solve the inner problem for the expected return vector
        mu_optimal = solve_inner_problem_mu_ellips(x, mu_sample, Sigma_sample, alpha, T)
        
        # Solve the inner problem for the covariance matrix
        Sigma_optimal = solve_inner_problem_Sigma_ellips(x, n, T, Sigma_sample, alpha)

        L_optimal = np.linalg.cholesky(Sigma_optimal)
        x_optimal, _, obj_optimal = solve_outer_problem(n, risk_aversion, mu_optimal, L_optimal)

        obj_values.append(obj_optimal)

        # Initialize the best solution with the first solution found
        if best_x_optimal is None:
            best_x_optimal = x_optimal

        # Update the best solution if the objective value decreases
        if obj_optimal < best_obj_value:
            best_obj_value = obj_optimal
            best_x_optimal = x_optimal

        # Stop if the objective value increases
        if obj_optimal > prev_obj_value:
            break  

        # Check convergence in the objective function
        if check_obj_convergence(prev_obj_value, obj_optimal, tolerance):
            break

        # Check convergence in the portfolio weights
        if check_x_convergence(x, x_optimal, tolerance):
            break

        # Stop if the maximum number of iterations is reached
        if iteration >= max_iterations:
            break

        # Update variables for next iteration
        x = x_optimal
        prev_obj_value = obj_optimal

    return best_x_optimal        


# Bilevel optimization with ellipsoidal uncertainty for mu and vectorization-based uncertainty for Sigma
def biopt_ellips_vec(tableRend, mu_sample, Sigma_sample,  risk_aversion, alpha, n_bootstrap, bootstrap, x0, tolerance, max_iterations):
    """Solve the bilevel problem with ellipsoidal uncertainty for mu and vectorization-based uncertainty for Sigma.

    Input:
        tableRend: matrix of asset returns
        mu_sample: sample mean return vector
        Sigma_sample: sample covariance matrix
        risk_aversion: risk-aversion parameter
        alpha: confidence level for the uncertainty sets
        n_bootstrap: number of bootstrap samples
        bootstrap: whether to estimate S_Sigma using bootstrap resampling
        x0: initial portfolio weights
        tolerance: convergence tolerance
        max_iterations: maximum number of iterations

    Output:
        best_x_optimal: portfolio weights corresponding to the best
        objective value found during the iterations
    """
    
    n = len(mu_sample)
    T = len(tableRend)
    
    iteration = 0
    x = x0
    obj_optimal = None
    obj_values = []
    prev_obj_value = float('inf')
    best_obj_value = float('inf')  
    best_x_optimal = None

    while True:
        iteration += 1

        # Solve the inner problem for the expected return vector
        mu_optimal = solve_inner_problem_mu_ellips(x0, mu_sample, Sigma_sample, alpha, T)
        
        # Solve the inner problem for the covariance matrix
        Sigma_optimal = solve_inner_problem_Sigma_vec(x0, n, T, tableRend, Sigma_sample, alpha, n_bootstrap, bootstrap) 

        L_optimal = np.linalg.cholesky(Sigma_optimal)
        x_optimal, _, obj_optimal = solve_outer_problem(n, risk_aversion, mu_optimal, L_optimal)
    
        obj_values.append(obj_optimal)
        
        # Initialize the best solution with the first solution found
        if best_x_optimal is None:
            best_x_optimal = x_optimal

        # Update the best solution if the objective value decreases
        if obj_optimal < best_obj_value:
            best_obj_value = obj_optimal
            best_x_optimal = x_optimal

        # Stop if the objective value increases
        if obj_optimal > prev_obj_value:
            break  

        # Check convergence in the objective function
        if check_obj_convergence(prev_obj_value, obj_optimal, tolerance):
            break

        # Check convergence in the portfolio weights
        if check_x_convergence(x, x_optimal, tolerance):
            break

        # Stop if the maximum number of iterations is reached
        if iteration >= max_iterations:
            break

        # Update variables for next iteration
        x = x_optimal
        prev_obj_value = obj_optimal

    return best_x_optimal