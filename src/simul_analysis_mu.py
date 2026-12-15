"""
Functions for simulation analysis of portfolio performance under
uncertainty in the expected return vector.
"""

import numpy as np
from opt_mu import *

def port_value(data, x, W0):
    """Compute accumulated portfolio wealth over time from asset returns.
    The function applies the portfolio returns sequentially to the initial wealth to obtain the wealth trajectory over time.

    Input:
        data: matrix of asset returns
        x: portfolio weights
        W0: initial investment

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


# Simulation analysis with an equal-weight portfolio
def simul_analysis_equal_weight(data, index, T, W0, obs_in):
    """Compute the out-of-sample performance of an equal-weight portfolio.

    Input:
        data: matrix of asset returns
        index: indices of the selected assets
        T: total number of observations
        W0: initial investment
        obs_in: number of in-sample observations

    Output:
        W_out_net: out-of-sample accumulated portfolio wealth after transaction costs
        rend_out_net: out-of-sample net portfolio returns
        turnovers: portfolio turnover at each rebalancing period
    """
    
    n = len(index)
    port = (1/n)*np.ones(n)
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

        # Calculate net portfolio value
        W_net = W - transaction_costs
        W_out_net.append(W_net)

    return np.array(W_out_net), np.array(rend_out_net), np.array(turnovers)


# Simulation analysis with a minimum-variance portfolio
def simul_analysis_min_mv(data, index, T, W0, obs_in):
    """Compute the out-of-sample performance of a minimum-variance portfolio.

    Input:
        data: matrix of asset returns
        index: indices of the selected assets
        T: total number of observations
        W0: initial investment
        obs_in: number of in-sample observations

    Output:
        W_out_net: out-of-sample accumulated portfolio wealth after transaction costs
        rend_out_net: out-of-sample net portfolio returns
        turnovers: portfolio turnover at each rebalancing period
    """
    
    Sigma_in = np.cov(data[:obs_in, index], rowvar=False)
    port = minmv_port(Sigma_in)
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
        Sigma_in = np.cov(data[i-obs_in:i+1, index], rowvar=False)
        port = minmv_port(Sigma_in)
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

        # Calculate net portfolio value
        W_net = W - transaction_costs
        W_out_net.append(W_net)
        
    return np.array(W_out_net), np.array(rend_out_net), np.array(turnovers)

# Simulation analysis with a classical mean-variance portfolio
def simul_analysis_mv(data, index, risk_aversion, T, W0, obs_in):
    """Compute the out-of-sample performance of a classical mean-variance portfolio.

    Input:
        data: matrix of asset returns
        index: indices of the selected assets
        risk_aversion: risk-aversion parameter
        T: total number of observations
        W0: initial investment
        obs_in: number of in-sample observations

    Output:
        W_out_net: out-of-sample accumulated portfolio wealth after transaction costs
        rend_out_net: out-of-sample net portfolio returns
        turnovers: portfolio turnover at each rebalancing period
    """

    mu_in = np.mean(data[:obs_in, index], axis=0) 
    Sigma_in = np.cov(data[:obs_in, index], rowvar=False)
    port = mv_port(mu_in, Sigma_in, risk_aversion)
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
        port = mv_port(mu_in, Sigma_in, risk_aversion)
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

        # Calculate net portfolio value
        W_net = W - transaction_costs
        W_out_net.append(W_net)

    return np.array(W_out_net), np.array(rend_out_net), np.array(turnovers)


# Simulation analysis with robust mean-variance optimization under a box uncertainty set
def simul_analysis_robust_mu_box(data, index, risk_aversion, delta, T, W0, obs_in):
    """Compute the out-of-sample performance of a robust portfolio under a box uncertainty set. 
    
    Input: 
        data: matrix of asset returns 
        index: indices of the selected assets 
        risk_aversion: risk-aversion parameter 
        delta: uncertainty-set parameter for mu
        T: total number of observations 
        W0: initial wealth 
        obs_in: number of in-sample observations 
    
    Output: 
        W_out_net: out-of-sample accumulated portfolio wealth after transaction costs 
        rend_out_net: out-of-sample net portfolio returns 
        turnovers: portfolio turnover at each rebalancing period 
    """
    
    mu_in = np.mean(data[:obs_in, index], axis=0) 
    Sigma_in = np.cov(data[:obs_in, index], rowvar=False)
    new_delta = [delta[i] for i in index]
    port = robust_mu_box_port(mu_in, Sigma_in, risk_aversion, new_delta)              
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
        port = robust_mu_box_port(mu_in, Sigma_in, risk_aversion, new_delta)          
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


# Simulation analysis with robust mean-variance optimization under an ellipsoidal uncertainty set
def simul_analysis_robust_mu_ellips(data, index, risk_aversion, alpha, T, W0, obs_in):
    """Compute the out-of-sample performance of a robust portfolio under an ellipsoidal uncertainty set. 
    
    Input: 
        data: matrix of asset returns 
        index: indices of the selected assets 
        risk_aversion: risk-aversion parameter 
        alpha: confidence level for the uncertainty set for mu
        T: total number of observations 
        W0: initial wealth 
        obs_in: number of in-sample observations 
        
    Output: 
        W_out_net: out-of-sample accumulated portfolio wealth after transaction costs 
        rend_out_net: out-of-sample net portfolio returns 
        turnovers: portfolio turnover at each rebalancing period 
    """
    
    mu_in = np.mean(data[:obs_in, index], axis=0) 
    Sigma_in = np.cov(data[:obs_in, index], rowvar=False)
    port = robust_mu_ellips_port(mu_in, Sigma_in, risk_aversion, alpha, obs_in)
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
        port = robust_mu_ellips_port(mu_in, Sigma_in, risk_aversion, alpha, obs_in)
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


# Simulation analysis with robust mean-variance optimization under a zero-net-adjustment uncertainty set
def simul_analysis_robust_mu_netalpha(data, index, risk_aversion, alpha, T, W0, obs_in):
    """Compute the out-of-sample performance of a robust portfolio under a zero-net-adjustment uncertainty set. 
    
    Input: 
        data: matrix of asset returns 
        index: indices of the selected assets 
        risk_aversion: risk-aversion parameter 
        alpha: confidence level for the uncertainty set for mu
        T: total number of observations 
        W0: initial wealth 
        obs_in: number of in-sample observations 
        
    Output: 
        W_out_net: out-of-sample accumulated portfolio wealth after transaction costs 
        rend_out_net: out-of-sample net portfolio returns 
        turnovers: portfolio turnover at each rebalancing period 
    """
    
    mu_in = np.mean(data[:obs_in, index], axis=0) 
    Sigma_in = np.cov(data[:obs_in, index], rowvar=False)
    port = robust_mu_netalpha_port(mu_in, Sigma_in, risk_aversion, alpha, obs_in)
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
        port = robust_mu_netalpha_port(mu_in, Sigma_in, risk_aversion, alpha, obs_in)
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