"""
Conic optimization models for mean-variance and robust mean-variance portfolios.

The models include the minimum-variance portfolio, the classical
mean-variance portfolio, and three robust mean-variance formulations
for uncertainty in the expected return vector: box, ellipsoidal,
and zero-net-adjustment uncertainty sets.
"""

import numpy as np
import mosek.fusion as mf
import scipy.stats as stats


# Minimum-variance portfolio formulated as a conic quadratic optimization problem: 
# 
# Original formulation: 
#   min. x^T Sigma x 
#   s.t. sum(x) = 1 
#        x >= 0 (optional)
#  
# Conic reformulation: 
#   min. t 
#   s.t. t >= x^T Sigma x <=> (0.5, t, L^T x) in Q_r^(n+2), where Sigma = L L^T 
#        sum(x) = 1 
#        x >= 0 (optional)

def minmv_port(Sigma):
    """Compute the minimum-variance portfolio.
    
    Input:
        Sigma: covariance matrix of asset returns

    Output:
        x_optimal: optimal portfolio weights"""

    with mf.Model('minmv') as m:

        n,_ = np.shape(Sigma)

        # Cholesky factorization: Sigma = L L^T
        L = np.linalg.cholesky(Sigma)
        L_T =  L.transpose()

        # Define portfolio weights and auxiliary variable
        x = m.variable('x', n, mf.Domain.greaterThan(0.0)) # mf.Domain.unbounded() or mf.Domain.greaterThan(0.0)
        t = m.variable()
        
        # t >= x^T Sigma x 
        # (0.5, t, L^T x) belongs to the rotated quadratic cone
        LTx = mf.Expr.mul(L_T, x)  # Perform the matrix multiplication L^T x
        elem_1 = 0.5
        elem_2 = t
        elem_3 = LTx
        z = mf.Expr.vstack(elem_1, elem_2, elem_3)

        # Define constraints and objetive function
        m.constraint('quad_constr', z, mf.Domain.inRotatedQCone(n+2))
        m.constraint('sum_constr', mf.Expr.sum(x), mf.Domain.equalsTo(1.0))
        m.objective(mf.ObjectiveSense.Minimize, t)

        # Optimize the problem
        try:
            m.solve()
            m.acceptedSolutionStatus(mf.AccSolutionStatus.Optimal)
            x_optimal = m.getVariable('x').level()
            
        except mf.OptimizeError as e:
            print("Optimization failed. Error: {0}".format(e))
        except mf.SolutionError as e:
            print("Requested solution was not available.")
            prosta = m.getProblemStatus()
            if prosta == mf.ProblemStatus.DualInfeasible:
                print("Dual infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.PrimalInfeasible:
                print("Primal infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.Unknown:
                print("The solution status is unknown.")
                symname, desc = mf.Env.getcodedesc(mf.rescode(int(m.getSolverIntInfo("optimizeResponse"))))
                print(" Termination code: {0} {1}".format(symname, desc))
            else:
                print("Another unexpected problem status {0} is obtained.".format(prosta))
        except Exception as e:
            print("Unexpected error: {0}".format(e))
    
    return x_optimal


# Classical mean-variance portfolio formulated as a conic quadratic optimization problem:
#
# Original formulation: 
#   min. -x^T mu + lambda x^T Sigma x 
#   s.t. sum(x) = 1 
#        x >= 0 (optional)
# 
# Conic reformulation: 
#   min. -x^T mu + lambda t 
#   s.t. t >= x^T Sigma x <=> (0.5, t, L^T x) in Q_r^(n+2), where Sigma = L L^T 
#        sum(x) = 1 
#        x >= 0 (optional)

def mv_port(mu, Sigma, risk_aversion):
    """Compute the classical mean-variance portfolio.
    
    Input:
        mu: expected return vector
        Sigma: covariance matrix of asset returns
        risk_aversion: risk-aversion parameter

    Output:
        x_optimal: optimal portfolio weights"""
   
    with mf.Model('mv') as m:

        n = np.size(mu)

        # Cholesky factorization: Sigma = L L^T
        L = np.linalg.cholesky(Sigma)
        L_T =  L.transpose()

        # Define portfolio weights and auxiliary variable
        x = m.variable('x', n, mf.Domain.greaterThan(0.0)) # mf.Domain.unbounded() or mf.Domain.greaterThan(0.0)
        t = m.variable()
        
        # t >= x^T Sigma x 
        # (0.5, t, L^T x) belongs to the rotated quadratic cone
        LTx = mf.Expr.mul(L_T, x)
        elem_1 = 0.5
        elem_2 = t
        elem_3 = LTx
        z = mf.Expr.vstack(elem_1, elem_2, elem_3)

        # Define constraints and objetive funcion
        m.constraint('quad_constr', z, mf.Domain.inRotatedQCone(n+2))
        m.constraint('sum_constr', mf.Expr.sum(x), mf.Domain.equalsTo(1.0))
        m.objective(mf.ObjectiveSense.Minimize, mf.Expr.add( mf.Expr.dot(-mu,x), mf.Expr.mul(risk_aversion,t)))

        # Optimize the problem
        try:
            m.solve()
            m.acceptedSolutionStatus(mf.AccSolutionStatus.Optimal)
            x_optimal = m.getVariable('x').level()

        except mf.OptimizeError as e:
            print("Optimization failed. Error: {0}".format(e))
        except mf.SolutionError as e:
            print("Requested solution was not available.")
            prosta = m.getProblemStatus()
            if prosta == mf.ProblemStatus.DualInfeasible:
                print("Dual infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.PrimalInfeasible:
                print("Primal infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.Unknown:
                print("The solution status is unknown.")
                symname, desc = mf.Env.getcodedesc(mf.rescode(int(m.getSolverIntInfo("optimizeResponse"))))
                print(" Termination code: {0} {1}".format(symname, desc))
            else:
                print("Another unexpected problem status {0} is obtained.".format(prosta))
        except Exception as e:
            print("Unexpected error: {0}".format(e))
    
    return x_optimal


# Robust mean-variance portfolio with a box uncertainty set for mu:
# 
# Original formulation: 
#   min. -x^T mu + delta^T |x| + lambda x^T Sigma x 
#   s.t. sum(x) = 1 
#        x >= 0 (optional)
#
# Conic reformulation: 
#   min. -x^T mu + delta^T fi + lambda t 
#   s.t. t >= x^T Sigma x <=> (0.5, t, L^T x) in Q_r^(n+2), where Sigma = L L^T 
#        fi >= x 
#        fi >= -x 
#        sum(x) = 1 
#        x >= 0 (optional)

def robust_mu_box_port(mu, Sigma, risk_aversion, delta):
    """Compute the robust portfolio using a box uncertainty set for mu.
    
    Input:
        mu: expected return vector
        Sigma: covariance matrix of asset returns
        risk_aversion: risk-aversion parameter
        delta: uncertainty-set parameter

    Output:
        x_optimal: optimal portfolio weights"""
   
    with mf.Model('robust_mu_box') as m:

        n = np.size(mu)

        # Cholesky factorization: Sigma = L L^T
        L = np.linalg.cholesky(Sigma)
        L_T =  L.transpose()

        # Define portfolio weights and auxiliary variables
        x = m.variable('x', n,  mf.Domain.greaterThan(0.0)) # mf.Domain.unbounded() / mf.Domain.greaterThan(0.0), mf.Domain.inRange(0,1)
        fi = m.variable('fi', n, mf.Domain.unbounded())
        t = m.variable()

        # t >= x^T Sigma x 
        # (0.5, t, L^T x) belongs to the rotated quadratic cone
        elem_1 = 0.5
        elem_2 = t
        elem_3 = mf.Expr.mul(L_T, x)
        z = mf.Expr.vstack(elem_1, elem_2, elem_3)
        
        # Define constraints and objetive funcion
        m.constraint('quad_constr', z, mf.Domain.inRotatedQCone(n+2))
        m.constraint('sum_constr', mf.Expr.sum(x), mf.Domain.equalsTo(1.0))
        m.constraint('ineq1', mf.Expr.sub(fi,x), mf.Domain.greaterThan(0.0))
        m.constraint('ineq2', mf.Expr.add(fi,x), mf.Domain.greaterThan(0.0))
        m.objective(mf.ObjectiveSense.Minimize, mf.Expr.add(mf.Expr.add( mf.Expr.dot(-mu,x), mf.Expr.mul(risk_aversion,t)),mf.Expr.dot(delta,fi))) 

        # Optimize the problem
        try:
            m.solve()
            m.acceptedSolutionStatus(mf.AccSolutionStatus.Optimal)
            x_optimal = m.getVariable('x').level()

        except mf.OptimizeError as e:
            print("Optimization failed. Error: {0}".format(e))
        except mf.SolutionError as e:
            print("Requested solution was not available.")
            prosta = m.getProblemStatus()
            if prosta == mf.ProblemStatus.DualInfeasible:
                print("Dual infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.PrimalInfeasible:
                print("Primal infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.Unknown:
                print("The solution status is unknown.")
                symname, desc = mf.Env.getcodedesc(mf.rescode(int(m.getSolverIntInfo("optimizeResponse"))))
                print(" Termination code: {0} {1}".format(symname, desc))
            else:
                print("Another unexpected problem status {0} is obtained.".format(prosta))
        except Exception as e:
            print("Unexpected error: {0}".format(e))
    
    return x_optimal


# Robust mean-variance portfolio with an ellipsoidal uncertainty set for mu: 
# 
# Original formulation: 
#   min. -x^T mu + lambda x^T Sigma x + delta sqrt(x^T Sigma_mu x) 
#   s.t. sum(x) = 1 
#        x >= 0 (optional)
# 
# Conic reformulation: 
#   min. -x^T mu + lambda t1 + delta t2 
#   s.t. t1 >= x^T Sigma x <=> (0.5, t1, L1^T x) in Q_r^(n+2), where Sigma = L1 L1^T 
#        t2 >= sqrt(x^T Sigma_mu x) <=> (t2, L2^T x) in Q^(n+1), where Sigma_mu = L2 L2^T 
#        sum(x) = 1 
#        x >= 0 (optional)

def robust_mu_ellips_port(mu, Sigma, risk_aversion, alpha, T):
    """Compute the robust portfolio using an ellipsoidal uncertainty set for mu.
    
    Input:
        mu: expected return vector
        Sigma: covariance matrix of asset returns
        risk_aversion: risk-aversion parameter
        alpha: confidence level for the ellipsoidal uncertainty set
        T: sample size

    Output:
        x_optimal: optimal portfolio weights"""

    with mf.Model('robust_mu_ellips') as m:

        n = np.size(mu)
        # Determine the uncertainty-set parameter
        delta = stats.chi2.ppf(alpha, n)
        Sigma_mu = Sigma / T

        # Cholesky factorizations
        L1 = np.linalg.cholesky(Sigma)
        L1_T =  L1.transpose()

        L2 = np.linalg.cholesky(Sigma_mu)
        L2_T =  L2.transpose()

        # Define portfolio weights and auxiliary variables
        x = m.variable('x', n, mf.Domain.greaterThan(0.0)) #mf.Domain.greaterThan(0.0) ,  mf.Domain.unbounded(), mf.Domain.inRange(0,1)
        t1 = m.variable()
        t2 = m.variable()

        # t1 >= x^T Sigma x
        # (0.5, t1, L1^T x) belongs to the rotated quadratic cone
        elem_1 = 0.5
        elem_2 = t1
        elem_3 = mf.Expr.mul(L1_T, x)
        z1 = mf.Expr.vstack(elem_1, elem_2, elem_3)

        # t2 >= sqrt(x^T Sigma_mu x)
        # (t2, L2^T x) belongs to the quadratic cone
        elem_1 = t2
        elem_2 = mf.Expr.mul(L2_T, x)
        z2 = mf.Expr.vstack(elem_1, elem_2)

        # Define constraints and objective funcion
        m.constraint('quad_constr1', z1, mf.Domain.inRotatedQCone(n+2))
        m.constraint('quad_constr2', z2, mf.Domain.inQCone(n+1))
        m.constraint('sum_constr', mf.Expr.sum(x), mf.Domain.equalsTo(1.0))
        m.objective(mf.ObjectiveSense.Minimize, mf.Expr.add(mf.Expr.add( mf.Expr.dot(-mu,x), mf.Expr.mul(risk_aversion,t1)),mf.Expr.mul(delta,t2)))

        # Optimize the problem
        try:
            m.solve()
            m.acceptedSolutionStatus(mf.AccSolutionStatus.Optimal)
            x_optimal = m.getVariable('x').level()

        except mf.OptimizeError as e:
            print("Optimization failed. Error: {0}".format(e))
        except mf.SolutionError as e:
            print("Requested solution was not available.")
            prosta = m.getProblemStatus()
            if prosta == mf.ProblemStatus.DualInfeasible:
                print("Dual infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.PrimalInfeasible:
                print("Primal infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.Unknown:
                print("The solution status is unknown.")
                symname, desc = mf.Env.getcodedesc(mf.rescode(int(m.getSolverIntInfo("optimizeResponse"))))
                print(" Termination code: {0} {1}".format(symname, desc))
            else:
                print("Another unexpected problem status {0} is obtained.".format(prosta))
        except Exception as e:
            print("Unexpected error: {0}".format(e))
    
    return x_optimal


# Robust mean-variance portfolio with a zero-net-adjustment uncertainty set for mu: 
# 
# Original formulation: 
#   min. -x^T mu + lambda x^T Sigma x + delta ||Y^(1/2) x||_2 
#   s.t. sum(x) = 1 
#        x >= 0 (optional)
# 
# Conic reformulation: 
#   min. -x^T mu + lambda t1 + delta t2 
#   s.t. t1 >= x^T Sigma x <=> (0.5, t1, L1^T x) in Q_r^(n+2), where Sigma = L1 L1^T 
#        t2 >= sqrt(x^T Y x) <=> (t2, L2^T x) in Q^(n+1), where Y = L2^(1/2) L2^(1/2)
#        sum(x) = 1 
#        x >= 0 (optional
#
# where Y = Sigma_mu - [1 / (1^T D Sigma_mu D^T 1)] * (Sigma_mu D^T 1 1^T D Sigma_mu), 
# and D = I. 

def robust_mu_netalpha_port(mu, Sigma, risk_aversion, alpha, T):
    """Compute the robust portfolio using the zero-net-adjustment uncertainty set.
    
    Input:
        mu: expected return vector
        Sigma: covariance matrix of asset returns
        risk_aversion: risk-aversion parameter
        alpha: confidence level for the ellipsoidal uncertainty set
        T: sample size

    Output:
        x_optimal: optimal portfolio weights"""

    with mf.Model('robust_mu_netalpha') as m:

        n = np.size(mu)
        # Determine the uncertainty-set parameter
        delta = stats.chi2.ppf(alpha, n)

        Sigma_mu = Sigma / T
        ones = np.ones((n,1))
        I = np.identity(n)

        # Matrix defining the zero-net-adjustment uncertainty set
        Y = Sigma_mu - (1/(np.transpose(ones) @ I @Sigma_mu@ np.transpose(I) @ ones)) * (Sigma_mu @ np.transpose(I) @ ones @ np.transpose(ones) @ I @ Sigma_mu)

        # Cholesky factorization of Sigma
        L1 = np.linalg.cholesky(Sigma)
        L1_T =  L1.transpose()

        eigenvalues, eigenvectors = np.linalg.eigh(Y)
        eigenvalues[eigenvalues < 0] = 0 # Ensure all eigenvalues are non-negative

        # Construct square root of eigenvalues as a diagonal matrix
        sqrt_eigenvalues = np.diag(np.sqrt(eigenvalues))

        # Compute the square root of Y as the product of eigenvectors and sqrt_eigenvalues
        # Y = L2_sqrt L2_sqrt <=> Y = L2^(1/2) L2^(1/2)
        L2_sqrt = np.dot(eigenvectors, np.dot(sqrt_eigenvalues, eigenvectors.T))
    
        # Define portfolio weights and auxiliary variables
        x = m.variable('x', n, mf.Domain.greaterThan(0.0)) #mf.Domain.unbounded() or mf.Domain.greaterThan(0.0)
        t1 = m.variable()
        t2 = m.variable()

        # t1 >= x^T Sigma x 
        # (0.5, t1, L1^T x) belongs to the rotated quadratic cone
        elem_1 = 0.5
        elem_2 = t1
        elem_3 = mf.Expr.mul(L1_T, x)
        z1 = mf.Expr.vstack(elem_1, elem_2, elem_3)

        # t2 >= sqrt(x^T Y x) 
        # (t2, L2_sqrt x) belongs to the quadratic cone
        elem_1 = t2
        elem_2 = mf.Expr.mul(L2_sqrt, x)
        z2 = mf.Expr.vstack(elem_1, elem_2)

        # Define constraints and objective function
        m.constraint('quad_constr1', z1, mf.Domain.inRotatedQCone(n+2))
        m.constraint('quad_constr2', z2, mf.Domain.inQCone(n+1))
        m.constraint('sum_constr', mf.Expr.sum(x), mf.Domain.equalsTo(1.0))
        m.objective(mf.ObjectiveSense.Minimize, mf.Expr.add(mf.Expr.add( mf.Expr.dot(-mu,x), mf.Expr.mul(risk_aversion,t1)),mf.Expr.mul(delta,t2)))

        # Optimize the problem
        try:
            m.solve()
            m.acceptedSolutionStatus(mf.AccSolutionStatus.Optimal)
            x_optimal = m.getVariable('x').level()

        except mf.OptimizeError as e:
            print("Optimization failed. Error: {0}".format(e))
        except mf.SolutionError as e:
            print("Requested solution was not available.")
            prosta = m.getProblemStatus()
            if prosta == mf.ProblemStatus.DualInfeasible:
                print("Dual infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.PrimalInfeasible:
                print("Primal infeasibility certificate found.")
            elif prosta == mf.ProblemStatus.Unknown:
                print("The solution status is unknown.")
                symname, desc = mf.Env.getcodedesc(mf.rescode(int(m.getSolverIntInfo("optimizeResponse"))))
                print(" Termination code: {0} {1}".format(symname, desc))
            else:
                print("Another unexpected problem status {0} is obtained.".format(prosta))
        except Exception as e:
            print("Unexpected error: {0}".format(e))
   
    return x_optimal