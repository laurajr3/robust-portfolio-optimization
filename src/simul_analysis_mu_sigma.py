""" Functions for simulation analysis of portfolio performance under uncertainty in both the expected return vector and covariance matrix. """

import numpy as np
from biopt_algorithms import *

def port_value(data, x, W0):
    """Compute the accumulated portfolio wealth from asset returns. 
    The function applies the portfolio returns sequentially to the initial wealth to obtain the wealth trajectory over time. 
    
    Input: 
        data: matrix of asset returns 
        x: portfolio weights 
        W0: initial wealth 
        
    Output: 
        y: accumulated portfolio wealth over time 
    """
    
    T = data.shape[0]
    rend_port = np.dot(data, x)
    y = np.zeros(T)
    y[0] = W0
    for i in range(1, T):
        y[i] = y[i-1] * (1 + rend_port[i])

    return y


# Simulation analysis with bilevel robust optimization under box uncertainty for mu and Sigma
def simul_analysis_box_box(data, index, risk_aversion, W0, obs_in, delta, Sigma_lower, Sigma_upper, x0, tolerance, max_iterations):
    """Compute the out-of-sample performance of a robust portfolio with box uncertainty for mu and Sigma. 
    
    Input: 
        data: matrix of asset returns 
        index: indices of the selected assets 
        risk_aversion: risk-aversion parameter 
        W0: initial wealth 
        obs_in: number of in-sample observations 
        delta: uncertainty-set parameter for the expected return vector 
        Sigma_lower: lower bounds for the covariance matrix 
        Sigma_upper: upper bounds for the covariance matrix 
        x0: initial portfolio weights for the bilevel optimization 
        tolerance: convergence tolerance 
        max_iterations: maximum number of bilevel optimization iterations 
        
    Output: 
        W_out_net: out-of-sample accumulated portfolio wealth after transaction costs 
        rend_out_net: out-of-sample net portfolio returns 
        turnovers: portfolio turnover at each rebalancing period 
    """
    
    T = len(data)
    mu_in = np.mean(data[:obs_in, index], axis=0) 
    delta = np.array([delta[i] for i in index])
    x0 = np.array([x0[i] for i in index])
    Sigma_lower = Sigma_lower[np.ix_(index, index)]
    Sigma_upper = Sigma_upper[np.ix_(index, index)]

    port = biopt_box_box(mu_in, risk_aversion, delta, Sigma_lower, Sigma_upper, x0, tolerance, max_iterations)
    rend_port = np.dot(port.T,data[obs_in, index])

    W = W0
    W = W*(1+rend_port)

    rend_out_net = []
    turnovers = []
    prev_alloc = port.copy() # previous allocation

    # Calculate the initial transaction cost
    turnover_initial = np.sum(np.abs(port)) 
    transaction_cost_initial = turnover_initial * 0.005 
    W0_net = W0 - transaction_cost_initial  
    W_out_net = [W0_net] 

    for i in range(obs_in+1, T):
        mu_in = np.mean(data[i-obs_in:i+1, index], axis=0)
        port = biopt_box_box(mu_in, risk_aversion, delta, Sigma_lower, Sigma_upper, x0, tolerance, max_iterations)
        rend_port = np.dot(port.T, data[i, index])
        W = W*(1 + rend_port)
        
        # Calculate turnover based on the previous realized allocation
        asset_returns = data[i - 1, index]
        realized_alloc = prev_alloc * (1 + asset_returns)
        realized_alloc /= np.sum(realized_alloc) 
        turnover = np.sum(np.abs(port - realized_alloc))
        turnovers.append(turnover)
        prev_alloc = port.copy()

        # Calculate transaction costs based on turnover
        transaction_costs = turnover * 0.005

        # Calculate net portfolio return
        rend_net = rend_port - transaction_costs
        rend_out_net.append(rend_net)

        # Calculate net portfolio wealth
        W_net = W - transaction_costs
        W_out_net.append(W_net)

    return np.array(W_out_net), np.array(rend_out_net), np.array(turnovers)


# Simulation analysis with bilevel robust optimization under box uncertainty for mu and ellipsoidal uncertainty for Sigma
def simul_analysis_box_ellips(data, index, risk_aversion, W0, obs_in, delta, alpha, x0, tolerance, max_iterations):
    """Compute the out-of-sample performance of a robust portfolio with box uncertainty for mu and ellipsoidal uncertainty for Sigma. 
    
    Input: 
        data: matrix of asset returns 
        index: indices of the selected assets  
        risk_aversion: risk-aversion parameter 
        W0: initial wealth 
        obs_in: number of in-sample observations 
        delta: uncertainty-set parameter for the expected return vector 
        alpha: confidence level for the ellipsoidal uncertainty set for the covariance matrix
        x0: initial portfolio weights for the bilevel optimization 
        tolerance: convergence tolerance 
        max_iterations: maximum number of bilevel optimization iterations 
        
    Output: 
        W_out_net: out-of-sample accumulated portfolio wealth after transaction costs 
        rend_out_net: out-of-sample net portfolio returns 
        turnovers: portfolio turnover at each rebalancing period 
    """
    
    T = len(data)
    mu_in = np.mean(data[:obs_in, index], axis=0) 
    Sigma_in = np.cov(data[:obs_in, index], rowvar=False)
    delta = np.array([delta[i] for i in index])
    x0 = np.array([x0[i] for i in index])
    port = biopt_box_ellips(obs_in, mu_in, Sigma_in, risk_aversion, delta, alpha, x0, tolerance, max_iterations)
    rend_port = np.dot(port.T,data[obs_in, index])

    W = W0
    W = W*(1+rend_port)
    rend_out_net = []
    turnovers = []
    prev_alloc = port.copy() # previous allocation

    # Calculate the initial transaction cost
    turnover_initial = np.sum(np.abs(port))
    transaction_cost_initial = turnover_initial * 0.005 
    W0_net = W0 - transaction_cost_initial  
    W_out_net = [W0_net] 

    for i in range(obs_in+1, T):
        mu_in = np.mean(data[i-obs_in:i+1, index], axis=0)
        Sigma_in = np.cov(data[i-obs_in:i+1, index], rowvar=False)
        port = biopt_box_ellips(obs_in, mu_in, Sigma_in, risk_aversion, delta, alpha, x0, tolerance, max_iterations)
        rend_port = np.dot(port.T, data[i, index])
        W = W*(1 + rend_port)
        
        # Calculate turnover based on the previous realized allocation
        asset_returns = data[i - 1, index]
        realized_alloc = prev_alloc * (1 + asset_returns)
        realized_alloc /= np.sum(realized_alloc) 
        turnover = np.sum(np.abs(port - realized_alloc))
        turnovers.append(turnover)
        prev_alloc = port.copy()

        # Calculate transaction costs based on turnover
        transaction_costs = turnover * 0.005

        # Calculate net portfolio return
        rend_net = rend_port - transaction_costs
        rend_out_net.append(rend_net)

        # Calculate net portfolio wealth
        W_net = W - transaction_costs
        W_out_net.append(W_net)

    return np.array(W_out_net), np.array(rend_out_net), np.array(turnovers)


# Simulation analysis with bilevel robust optimization under box uncertainty for mu and vectorization-based uncertainty for Sigma
def simul_analysis_box_vec(data, index, risk_aversion, W0, obs_in, delta, alpha, n_bootstrap, bootstrap, x0, tolerance, max_iterations):
    """Compute the out-of-sample performance of a robust portfolio with box uncertainty for mu and vectorization-based uncertainty for Sigma. 
    
    Input: 
        data: matrix of asset returns 
        index: indices of the selected assets 
        risk_aversion: risk-aversion parameter 
        W0: initial wealth 
        obs_in: number of in-sample observations 
        delta: uncertainty-set parameter for the expected return vector 
        alpha: confidence level for the ellipsoidal uncertainty set for the covariance matrix
        n_bootstrap: number of bootstrap samples 
        bootstrap: if True: S_Sigma is calculated by bootstrapping; else (bootstrap = False): S_Sigma is calculated analytically
        x0: initial portfolio weights for the bilevel optimization 
        tolerance: convergence tolerance 
        max_iterations: maximum number of bilevel optimization iterations 
        
    Output: 
        W_out_net: out-of-sample accumulated portfolio wealth after transaction costs 
        rend_out_net: out-of-sample net portfolio returns 
        turnovers: portfolio turnover at each rebalancing period 
    """
    
    T = len(data)
    mu_in = np.mean(data[:obs_in, index], axis=0) 
    Sigma_in = np.cov(data[:obs_in, index], rowvar=False)
    delta = np.array([delta[i] for i in index])
    x0 = np.array([x0[i] for i in index])

    port = biopt_box_vec(data[:obs_in, index], mu_in, Sigma_in, risk_aversion, delta, alpha, n_bootstrap, bootstrap, x0, tolerance, max_iterations)
    rend_port = np.dot(port.T,data[obs_in, index])

    W = W0
    W = W*(1+rend_port)
    rend_out_net = []
    turnovers = []
    prev_alloc = port.copy() # previous allocation

    # Calculate the initial transaction cost
    turnover_initial = np.sum(np.abs(port)) 
    transaction_cost_initial = turnover_initial * 0.005  
    W0_net = W0 - transaction_cost_initial  
    W_out_net = [W0_net] 
    
    for i in range(obs_in+1, T):
        mu_in = np.mean(data[i-obs_in:i+1, index], axis=0)
        Sigma_in = np.cov(data[i-obs_in:i+1, index], rowvar=False)
        port = biopt_box_vec(data[:obs_in, index], mu_in, Sigma_in,  risk_aversion, delta, alpha, n_bootstrap, bootstrap, x0, tolerance, max_iterations)
        rend_port = np.dot(port.T, data[i, index])
        W = W*(1 + rend_port)
        
        # Calculate turnover based on the previous realized allocation
        asset_returns = data[i - 1, index]
        realized_alloc = prev_alloc * (1 + asset_returns)
        realized_alloc /= np.sum(realized_alloc)
        turnover = np.sum(np.abs(port - realized_alloc))
        turnovers.append(turnover)
        prev_alloc = port.copy()

        # Calculate transaction costs based on turnover
        transaction_costs = turnover * 0.005

        # Calculate net portfolio return
        rend_net = rend_port - transaction_costs
        rend_out_net.append(rend_net)

        # Calculate net portfolio wealth
        W_net = W - transaction_costs
        W_out_net.append(W_net)

    return np.array(W_out_net), np.array(rend_out_net), np.array(turnovers)


# Simulation analysis with bilevel robust optimization under ellipsoidal uncertainty for mu and box uncertainty for Sigma
def simul_analysis_ellips_box(data, index, risk_aversion, W0, obs_in, alpha, Sigma_lower, Sigma_upper, x0, tolerance, max_iterations):
    """Compute the out-of-sample performance of a robust portfolio with ellipsoidal uncertainty for mu and box uncertainty for Sigma. 
    
    Input: 
        data: matrix of asset returns 
        index: indices of the selected assets 
        risk_aversion: risk-aversion parameter 
        W0: initial wealth 
        obs_in: number of in-sample observations 
        alpha: confidence level for the ellipsoidal uncertainty set for the expected return vector
        Sigma_lower: lower bounds for the covariance matrix 
        Sigma_upper: upper bounds for the covariance matrix 
        x0: initial portfolio weights for the bilevel optimization 
        tolerance: convergence tolerance 
        max_iterations: maximum number of bilevel optimization iterations 
        
    Output: 
        W_out_net: out-of-sample accumulated portfolio wealth after transaction costs 
        rend_out_net: out-of-sample net portfolio returns 
        turnovers: portfolio turnover at each rebalancing period 
    """
    
    T = len(data)
    mu_in = np.mean(data[:obs_in, index], axis=0) 
    Sigma_in = np.cov(data[:obs_in, index], rowvar=False)
    x0 = np.array([x0[i] for i in index])
    Sigma_lower = Sigma_lower[np.ix_(index, index)]
    Sigma_upper = Sigma_upper[np.ix_(index, index)]
    port = biopt_ellips_box(obs_in, mu_in, Sigma_in,  risk_aversion, alpha, Sigma_lower, Sigma_upper, x0, tolerance, max_iterations)
    rend_port = np.dot(port.T,data[obs_in, index])
    
    W = W0
    W = W*(1+rend_port)
    rend_out_net = []
    turnovers = []
    prev_alloc = port.copy() # previous allocation

    # Calculate the initial transaction cost
    turnover_initial = np.sum(np.abs(port)) 
    transaction_cost_initial = turnover_initial * 0.005  
    W0_net = W0 - transaction_cost_initial  
    W_out_net = [W0_net] 

    for i in range(obs_in+1, T):
        mu_in = np.mean(data[i-obs_in:i+1, index], axis=0)
        Sigma_in = np.cov(data[i-obs_in:i+1, index], rowvar=False)
        port = biopt_ellips_box(obs_in, mu_in, Sigma_in,  risk_aversion, alpha, Sigma_lower, Sigma_upper, x0, tolerance, max_iterations)
        rend_port = np.dot(port.T, data[i, index])
        W = W*(1 + rend_port)
        
        # Calculate turnover based on the previous realized allocation
        asset_returns = data[i - 1, index]
        realized_alloc = prev_alloc * (1 + asset_returns)
        realized_alloc /= np.sum(realized_alloc) 
        turnover = np.sum(np.abs(port - realized_alloc))
        turnovers.append(turnover)
        prev_alloc = port.copy()

        # Calculate transaction costs based on turnover
        transaction_costs = turnover * 0.005

        # Calculate net portfolio return
        rend_net = rend_port - transaction_costs
        rend_out_net.append(rend_net)

        # Calculate net portfolio wealth
        W_net = W - transaction_costs
        W_out_net.append(W_net)

    return np.array(W_out_net), np.array(rend_out_net), np.array(turnovers)


# Simulation analysis with bilevel robust optimization under ellipsoidal uncertainty for mu and Sigma
def simul_analysis_ellips_ellips(data, index, risk_aversion, W0, obs_in, alpha, x0, tolerance, max_iterations):
    """Compute the out-of-sample performance of a robust portfolio with ellipsoidal uncertainty for mu and Sigma. 
    
    Input: 
        data: matrix of asset returns 
        index: indices of the selected assets 
        risk_aversion: risk-aversion parameter 
        W0: initial wealth 
        obs_in: number of in-sample observations 
        alpha: confidence level for the ellipsoidal uncertainty set for mu and Sigma
        x0: initial portfolio weights for the bilevel optimization 
        tolerance: convergence tolerance 
        max_iterations: maximum number of bilevel optimization iterations 
        
    Output: 
        W_out_net: out-of-sample accumulated portfolio wealth after transaction costs 
        rend_out_net: out-of-sample net portfolio returns 
        turnovers: portfolio turnover at each rebalancing period 
    """
    
    T = len(data)
    mu_in = np.mean(data[:obs_in, index], axis=0) 
    Sigma_in = np.cov(data[:obs_in, index], rowvar=False)
    x0 = np.array([x0[i] for i in index])
    port = biopt_ellips_ellips(obs_in, mu_in, Sigma_in,  risk_aversion, alpha, x0, tolerance, max_iterations)
    rend_port = np.dot(port.T,data[obs_in, index])
    
    W = W0
    W = W*(1+rend_port)
    rend_out_net = []
    turnovers = []
    prev_alloc = port.copy() # previous allocation

    # Calculate the initial transaction cost
    turnover_initial = np.sum(np.abs(port)) 
    transaction_cost_initial = turnover_initial * 0.005 
    W0_net = W0 - transaction_cost_initial  
    W_out_net = [W0_net] 

    for i in range(obs_in+1, T):
        mu_in = np.mean(data[i-obs_in:i+1, index], axis=0)
        Sigma_in = np.cov(data[i-obs_in:i+1, index], rowvar=False)
        port = biopt_ellips_ellips(obs_in, mu_in, Sigma_in,  risk_aversion, alpha, x0, tolerance, max_iterations)
        rend_port = np.dot(port.T, data[i, index])
        W = W*(1 + rend_port)
        
        # Calculate turnover based on the previous realized allocation
        asset_returns = data[i - 1, index]
        realized_alloc = prev_alloc * (1 + asset_returns)
        realized_alloc /= np.sum(realized_alloc)
        turnover = np.sum(np.abs(port - realized_alloc))
        turnovers.append(turnover)
        prev_alloc = port.copy()

        # Calculate transaction costs based on turnover
        transaction_costs = turnover * 0.005

        # Calculate net portfolio return
        rend_net = rend_port - transaction_costs
        rend_out_net.append(rend_net)

        # Calculate net portfolio wealth
        W_net = W - transaction_costs
        W_out_net.append(W_net)

    return np.array(W_out_net), np.array(rend_out_net), np.array(turnovers)


# Simulation analysis with bilevel robust optimization under ellipsoidal uncertainty for mu and vectorization-based uncertainty for Sigma
def simul_analysis_ellips_vec(data, index, risk_aversion, W0, obs_in, alpha, n_bootstrap, bootstrap, x0, tolerance, max_iterations):
    """Compute the out-of-sample performance of a robust portfolio with ellipsoidal uncertainty for mu and vectorization-based uncertainty for Sigma. 
    
    Input: 
        data: matrix of asset returns 
        index: indices of the selected assets 
        risk_aversion: risk-aversion parameter 
        W0: initial wealth o<
        bs_in: number of in-sample observations 
        alpha: confidence level for the ellipsoidal uncertainty set for mu and Sigma
        n_bootstrap: number of bootstrap samples 
        bootstrap: if True: S_Sigma is calculated by bootstrapping; else (bootstrap = False): S_Sigma is calculated analytically
        x0: initial portfolio weights for the bilevel optimization 
        tolerance: convergence tolerance 
        max_iterations: maximum number of bilevel optimization iterations 
        
    Output: 
        W_out_net: out-of-sample accumulated portfolio wealth after transaction costs 4
        rend_out_net: out-of-sample net portfolio returns 
        turnovers: portfolio turnover at each rebalancing period 
    """
    
    T = len(data)
    mu_in = np.mean(data[:obs_in, index], axis=0) 
    Sigma_in = np.cov(data[:obs_in, index], rowvar=False)
    x0 = np.array([x0[i] for i in index])
    port = biopt_ellips_vec(data[:obs_in, index], mu_in, Sigma_in,  risk_aversion, alpha, n_bootstrap, bootstrap, x0, tolerance, max_iterations)
    rend_port = np.dot(port.T,data[obs_in, index])
    
    W = W0
    W = W*(1+rend_port)
    rend_out_net = []
    turnovers = []
    prev_alloc = port.copy() # previous allocation

    # # Calculate the initial transaction cost
    turnover_initial = np.sum(np.abs(port)) 
    transaction_cost_initial = turnover_initial * 0.005 
    W0_net = W0 - transaction_cost_initial  
    W_out_net = [W0_net] 

    for i in range(obs_in+1, T):
        mu_in = np.mean(data[i-obs_in:i+1, index], axis=0)
        Sigma_in = np.cov(data[i-obs_in:i+1, index], rowvar=False)
        port = biopt_ellips_vec(data[:obs_in, index], mu_in, Sigma_in,  risk_aversion, alpha, n_bootstrap, bootstrap, x0, tolerance, max_iterations)
        rend_port = np.dot(port.T, data[i, index])
        W = W*(1 + rend_port)
        
        # Calculate turnover based on the previous realized allocation
        asset_returns = data[i - 1, index]
        realized_alloc = prev_alloc * (1 + asset_returns)
        realized_alloc /= np.sum(realized_alloc) 
        turnover = np.sum(np.abs(port - realized_alloc))
        turnovers.append(turnover)
        prev_alloc = port.copy()

        # Calculate transaction costs based on turnover
        transaction_costs = turnover * 0.005

        # Calculate net portfolio return
        rend_net = rend_port - transaction_costs
        rend_out_net.append(rend_net)

        # Calculate net portfolio wealth
        W_net = W - transaction_costs
        W_out_net.append(W_net)

    return np.array(W_out_net), np.array(rend_out_net), np.array(turnovers)