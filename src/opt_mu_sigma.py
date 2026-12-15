"""
Optimization models for portfolio selection under uncertainty in both
the expected return vector and covariance matrix.

The file contains inner problems for the worst-case expected return and
covariance matrix, together with the outer robust portfolio problem.
"""

import numpy as np
import mosek.fusion as mf
import scipy.stats as stats
from scipy.linalg import inv
from bootstrapping import *

# Inner problems for the expected return vector
#
# General worst-case expected return problem:
#
#     min.  mu^T x
#     s.t.  mu in U_mu
#
# where U_mu denotes the uncertainty set for the expected return vector.


# Box uncertainty set with conic reformulation:
#
#     min.  mu^T x
#     s.t.  mu - mu_hat <= delta
#           mu_hat - mu <= delta
#
# where mu_hat is the sample mean return vector.

def solve_inner_problem_mu_box(x, mu_sample, delta):
    """Solve the worst-case expected return problem under a box uncertainty set.
    
    Input:
        x: portfolio weights
        mu_sample: sample mean return vector
        delta: uncertainty-set parameter

    Output:
        mu_optimal: worst-case expected return vector"""

    with mf.Model() as i1:
        n = np.size(mu_sample)
        mu = i1.variable("mu", n, mf.Domain.unbounded())
        
        # Define constraints and objective function
        i1.constraint('ineq1', mf.Expr.sub(mu,mu_sample), mf.Domain.lessThan(delta))
        i1.constraint('ineq2', mf.Expr.sub(mu_sample,mu), mf.Domain.lessThan(delta))
        i1.objective(mf.ObjectiveSense.Minimize, mf.Expr.dot(mu,x))

        # Optimize the problem
        try:
            i1.solve()
            i1.acceptedSolutionStatus(mf.AccSolutionStatus.Optimal)
            mu_optimal = i1.getVariable('mu').level()

        except mf.OptimizeError as e:
            print("Optimization failed. Error: {0}".format(e))
        except mf.SolutionError as e:
            print("Requested solution was not available.")
            prosta = i1.getProblemStatus()
            if prosta == mf.ProblemStatus.DualInfeasible:
                print("Dual infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.PrimalInfeasible:
                print("Primal infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.Unknown:
                print("The solution status is unknown.")
                symname, desc = mf.Env.getcodedesc(mf.rescode(int(i1.getSolverIntInfo("optimizeResponse"))))
                print(" Termination code: {0} {1}".format(symname, desc))
            else:
                print("Another unexpected problem status {0} is obtained.".format(prosta))
        except Exception as e:
            print("Unexpected error: {0}".format(e))

    return mu_optimal


# Ellipsoidal uncertainty set with conic reformulation:
#
#     min.  mu^T x
#     s.t. (delta, y-C^T mu_hat) in Q^(n+1)
#          y - C^T mu = 0
#
# where Sigma_mu = Sigma_sample / T 
# and Sigma_mu^{-1} = C C^T.
  
def solve_inner_problem_mu_ellips(x, mu_sample, Sigma_sample, alpha, T):
    """Solve the worst-case expected return problem under an ellipsoidal uncertainty set.
    Input:
        x: portfolio weights
        mu_sample: sample mean return vector
        Sigma_sample: sample covariance matrix
        alpha: confidence level for the ellipsoidal uncertainty set
        T: sample size

    Output:
        mu_optimal: worst-case expected return vector"""
    
    with mf.Model() as i1:
        n = np.size(mu_sample)

        # Define variables
        mu = i1.variable("mu", n, mf.Domain.unbounded())
        y = i1.variable('y', n, mf.Domain.unbounded())

        # Uncertainty-set parameter
        delta = stats.chi2.ppf(alpha, n)
        # Covariance matrix of the sample mean
        Sigma_mu = Sigma_sample / T
        Sigma_mu_inv = inv(Sigma_mu)
        C = np.linalg.cholesky(Sigma_mu_inv)
        C_T =  C.transpose()
        
        # Used to define conic constraint (delta, y - C^T mu_sample) in Q^{n+1}
        elem_1 = delta
        elem_2 = mf.Expr.sub(y, C_T@mu_sample)
        z = mf.Expr.vstack(elem_1, elem_2)

        # Define constraints and objetive function
        i1.constraint('eq', mf.Expr.sub(y,mf.Expr.mul(C_T,mu)), mf.Domain.equalsTo(np.zeros(n)))
        i1.constraint('quad_constr', z, mf.Domain.inQCone(n+1))
        i1.objective(mf.ObjectiveSense.Minimize, mf.Expr.dot(mu,x))

        # Optimize the problem
        try:
            i1.solve()
            i1.acceptedSolutionStatus(mf.AccSolutionStatus.Optimal)
            mu_optimal = i1.getVariable('mu').level()

        except mf.OptimizeError as e:
            print("Optimization failed. Error: {0}".format(e))
        except mf.SolutionError as e:
            print("Requested solution was not available.")
            prosta = i1.getProblemStatus()
            if prosta == mf.ProblemStatus.DualInfeasible:
                print("Dual infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.PrimalInfeasible:
                print("Primal infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.Unknown:
                print("The solution status is unknown.")
                symname, desc = mf.Env.getcodedesc(mf.rescode(int(i1.getSolverIntInfo("optimizeResponse"))))
                print(" Termination code: {0} {1}".format(symname, desc))
            else:
                print("Another unexpected problem status {0} is obtained.".format(prosta))
        except Exception as e:
            print("Unexpected error: {0}".format(e))

    return mu_optimal
    


    
# Inner problems for the covariance matrix
#
# General worst-case covariance problem:
#
#     min.  -x^T Sigma x
#     s.t.  Sigma in U_Sigma
#
# where U_Sigma denotes the uncertainty set for the covariance matrix.


## Box uncertainty set:
#
#     min.  -x^T Sigma x
#     s.t.  Sigma_L <= Sigma <= Sigma_U
#           Sigma \succeq 0
#
# where Sigma_L and Sigma_U are the lower and upper bounds for the covariance matrix.

def solve_inner_problem_Sigma_box(x, n, Sigma_lower, Sigma_upper):
    """Solve the worst-case covariance problem under a box uncertainty set.
    
    Input:
        x: portfolio weights
        n: number of assets
        Sigma_lower: lower bounds for the covariance matrix
        Sigma_upper: upper bounds for the covariance matrix

    Output:
        Sigma_optimal: worst-case covariance matrix"""

    with mf.Model() as i2:
        Sigma = i2.variable("Sigma", mf.Domain.inPSDCone(n)) 
        
        # Box uncertainty set:
        #     Sigma_lower <= Sigma <= Sigma_upper
        i2.constraint('ineq1', Sigma, mf.Domain.greaterThan(Sigma_lower))
        i2.constraint('ineq2', Sigma, mf.Domain.lessThan(Sigma_upper))

        # Objective:
        #     min. -x^T Sigma x
        i2.objective(mf.ObjectiveSense.Minimize, mf.Expr.neg(mf.Expr.dot(mf.Expr.mul(x,Sigma),x))) 

        # Optimize the problem
        try:
            i2.solve()
            i2.acceptedSolutionStatus(mf.AccSolutionStatus.Optimal)
            Sigma_optimal_flat = i2.getVariable('Sigma').level()
            Sigma_optimal = np.array(Sigma_optimal_flat).reshape((n, n))

        except mf.OptimizeError as e:
            print("Optimization failed. Error: {0}".format(e))
        except mf.SolutionError as e:
            print("Requested solution was not available.")
            prosta = i2.getProblemStatus()
            if prosta == mf.ProblemStatus.DualInfeasible:
                print("Dual infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.PrimalInfeasible:
                print("Primal infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.Unknown:
                print("The solution status is unknown.")
                symname, desc = mf.Env.getcodedesc(mf.rescode(int(i2.getSolverIntInfo("optimizeResponse"))))
                print(" Termination code: {0} {1}".format(symname, desc))
            else:
                print("Another unexpected problem status {0} is obtained.".format(prosta))
        except Exception as e:
            print("Unexpected error: {0}".format(e))

    return Sigma_optimal  


# Ellipsoidal uncertainty set:
#
#     min.  -x^T Sigma x
#     s.t.  [ (2 delta^2)/(T-1)       vec(Sigma - Sigma_hat)^T ]
#           [ vec(Sigma - Sigma_hat)   Sigma_hat ⊗ Sigma_hat   ] \succeq 0
#           Sigma \succeq 0
#
# where Sigma_hat is the sample covariance matrix 
# and ⊗ denotes the Kronecker product.

def solve_inner_problem_Sigma_ellips(x, n, T, Sigma_sample, alpha):
    """Solve the worst-case covariance problem under an ellipsoidal uncertainty set.
    
    Input:
        x: portfolio weights
        n: number of assets
        T: sample size
        Sigma_sample: sample covariance matrix
        alpha: confidence level for the ellipsoidal uncertainty set

    Output:
        Sigma_optimal: worst-case covariance matrix"""
    
    with mf.Model() as i2:
        delta = stats.chi2.ppf(alpha, n*(n+1)/2)
        Sigma = i2.variable("Sigma", mf.Domain.inPSDCone(n)) 

        # Difference between the covariance matrix and its sample estimate
        diff = mf.Expr.sub(Sigma,Sigma_sample)

        # Construct the block matrix defining the LMI constraint
        top_left = (2 * delta**2) / (T-1)
        top_right = mf.Expr.transpose(mf.Expr.flatten(diff))
        bottom_left = mf.Expr.flatten(diff)
        bottom_right = mf.Expr.constTerm(np.kron(Sigma_sample, Sigma_sample))
 
        top = mf.Expr.hstack(top_left, top_right)
        bottom = mf.Expr.hstack(bottom_left, bottom_right)
        LMI_matrix = mf.Expr.vstack(top, bottom)

        # Define constraint and objective function
        i2.constraint(LMI_matrix, mf.Domain.inPSDCone(n*n+1))
        i2.objective(mf.ObjectiveSense.Minimize, mf.Expr.neg(mf.Expr.dot(mf.Expr.mul(x,Sigma),x))) 

        # Optimize the problem
        try:
            i2.solve()
            i2.acceptedSolutionStatus(mf.AccSolutionStatus.Optimal)
            Sigma_optimal_flat = i2.getVariable('Sigma').level()
            Sigma_optimal = np.array(Sigma_optimal_flat).reshape((n, n))

        except mf.OptimizeError as e:
            print("Optimization failed. Error: {0}".format(e))
        except mf.SolutionError as e:
            print("Requested solution was not available.")
            prosta = i2.getProblemStatus()
            if prosta == mf.ProblemStatus.DualInfeasible:
                print("Dual infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.PrimalInfeasible:
                print("Primal infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.Unknown:
                print("The solution status is unknown.")
                symname, desc = mf.Env.getcodedesc(mf.rescode(int(i2.getSolverIntInfo("optimizeResponse"))))
                print(" Termination code: {0} {1}".format(symname, desc))
            else:
                print("Another unexpected problem status {0} is obtained.".format(prosta))
        except Exception as e:
            print("Unexpected error: {0}".format(e))

    return Sigma_optimal

# Sigma vectorization-based uncertainty set
#
#     min.  -x^T Sigma x
#     s.t.  [ delta^2                   vec(Sigma - Sigma_hat)^T ]
#           [ vec(Sigma - Sigma_hat)     S_Sigma                 ] \succeq 0
#           Sigma \succeq 0
#
# where S_Sigma is the covariance matrix of vec(Sigma)

def solve_inner_problem_Sigma_vec(x, n, T, data, Sigma_sample, alpha, n_bootstrap, bootstrap): 
    """Solve the worst-case covariance problem under a vectorization-based uncertainty set.
    
    Input:
        x: portfolio weights
        n: number of assets
        T: sample size
        data: matrix of asset returns
        Sigma_sample: sample covariance matrix
        alpha: confidence level for the ellipsoidal uncertainty set
        n_bootstrap: number of bootstrap samples
        bootstrap: whether to estimate S_Sigma using bootstrap resampling or analytical approximation
            if bootstrap = True: S_{\Sigma} is calculated by bootstrap resampling
            else (bootstrap = False): S_{\Sigma} is calculates by analytical approximation using (2/(T-1)) * Sigma_sample \otimes Sigma_sample (\otimes: kronecker product)

    Output:
        Sigma_optimal: worst-case covariance matrix"""

    with mf.Model() as i2:
        delta = stats.chi2.ppf(alpha, n*(n+1)/2)
        Sigma = i2.variable("Sigma", mf.Domain.inPSDCone(n)) 

        # Difference between the covariance matrix and its sample estimate
        diff = mf.Expr.sub(Sigma, Sigma_sample)
        
        # Construct the blocks of the LMI matrix
        top_left = delta**2
        top_right = mf.Expr.transpose(mf.Expr.flatten(diff))
        bottom_left = mf.Expr.flatten(diff)

        if bootstrap:
            # Estimate S_Sigma by bootstrap resampling
            bottom_right = mf.Expr.constTerm( bootstrapping_S_Sigma(data, n_bootstrap) )
        else:
            # Analytical approximation: S_{\Sigma} = (1/(T-1)) * Sigma_sample \otimes Sigma_sample (\otimes: kronecker product)
            bottom_right = mf.Expr.constTerm((2/(T-1)) * np.kron(Sigma_sample, Sigma_sample))
 
        # Assemble the LMI matrix
        top = mf.Expr.hstack(top_left, top_right)
        bottom = mf.Expr.hstack(bottom_left, bottom_right) 
        LMI_matrix = mf.Expr.vstack(top,
        bottom)

        # Define constraint and objetive function
        i2.constraint(LMI_matrix, mf.Domain.inPSDCone(n*n+1))
        i2.objective(mf.ObjectiveSense.Minimize, mf.Expr.neg(mf.Expr.dot(mf.Expr.mul(x,Sigma),x)))

        # Optimize the problem
        try:
            i2.solve()
            i2.acceptedSolutionStatus(mf.AccSolutionStatus.Optimal)
            Sigma_optimal_flat = i2.getVariable('Sigma').level()
            Sigma_optimal = np.array(Sigma_optimal_flat).reshape((n, n))

        except mf.OptimizeError as e:
            print("Optimization failed. Error: {0}".format(e))
        except mf.SolutionError as e:
            print("Requested solution was not available.")
            prosta = i2.getProblemStatus()
            if prosta == mf.ProblemStatus.DualInfeasible:
                print("Dual infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.PrimalInfeasible:
                print("Primal infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.Unknown:
                print("The solution status is unknown.")
                symname, desc = mf.Env.getcodedesc(mf.rescode(int(i2.getSolverIntInfo("optimizeResponse"))))
                print(" Termination code: {0} {1}".format(symname, desc))
            else:
                print("Another unexpected problem status {0} is obtained.".format(prosta))
        except Exception as e:
            print("Unexpected error: {0}".format(e))

    return Sigma_optimal
    



# Outer robust portfolio optimization problem:
#
# General formulation:
#
#     max.  (mu_optimal)^T x - lambda x^T Sigma_optimal x
#     s.t.  x^T 1 = 1
#           x >= 0  (optional)

# where mu_optimal and Sigma_optimal are the optimal solutions of the
# corresponding inner problems.
#
# Conic reformulation:
#
#     max.  (mu_optimal)^T x - lambda t
#     s.t.  (0.5, t, L^T x) in Q_r^(n+2)
#           x^T 1 = 1
#           x >= 0  (optional)
#
# where Sigma_optimal* = L L^T.

def solve_outer_problem( n, risk_aversion, mu_optimal, L_optimal):
    """Solve the outer robust portfolio optimization problem.
    
    Input:
        n: number of assets
        risk_aversion: risk-aversion parameter
        mu_optimal: worst-case expected return vector
        L_optimal: matrix factor such that Sigma_optimal = L_optimal L_optimal^T

    Output:
        x_optimal: optimal portfolio weights
        t_optimal: optimal value of the auxiliary variable for the quadratic risk term
        obj_optimal: optimal objective value"""

    with mf.Model('robust_mu_sig') as o:
        # Define variables
        x = o.variable('x', n, mf.Domain.greaterThan(0.0)) # mf.Domain.unbounded() or mf.Domain.greaterThan(0.0)
        t = o.variable('t')

        # Used to define the quadratic cone constraint (0.5, t1, L1^T x) in Q_r^{n+2}
        elem_1 = 0.5
        elem_2 = t
        elem_3 = mf.Expr.mul( L_optimal.T, x)
        z = mf.Expr.vstack(elem_1, elem_2, elem_3)

        # Define constraints and objective function
        o.constraint('quad_constr_o', z, mf.Domain.inRotatedQCone(n+2))
        o.constraint('sum_constr', mf.Expr.sum(x), mf.Domain.equalsTo(1.0))
        o.objective(mf.ObjectiveSense.Minimize, mf.Expr.sub(mf.Expr.mul(risk_aversion,t),  mf.Expr.dot(mu_optimal,x)))  #!!!!!

        # Optimize the problem
        try:
            o.solve()
            o.acceptedSolutionStatus(mf.AccSolutionStatus.Optimal)
            x_optimal = o.getVariable('x').level()
            t_optimal = o.getVariable('t').level()
            obj_optimal = o.primalObjValue()

        except mf.OptimizeError as e:
            print("Optimization failed. Error: {0}".format(e))
        except mf.SolutionError as e:
            print("Requested solution was not available.")
            prosta = o.getProblemStatus()
            if prosta == mf.ProblemStatus.DualInfeasible:
                print("Dual infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.PrimalInfeasible:
                print("Primal infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.Unknown:
                print("The solution status is unknown.")
                symname, desc = mf.Env.getcodedesc(mf.rescode(int(o.getSolverIntInfo("optimizeResponse"))))
                print(" Termination code: {0} {1}".format(symname, desc))
            else:
                print("Another unexpected problem status {0} is obtained.".format(prosta))
        except Exception as e:
            print("Unexpected error: {0}".format(e))

    return x_optimal, t_optimal, obj_optimal