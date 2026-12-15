""" 
Out-of-sample performance simulation for robust portfolio optimization under uncertainty 
in both the expected return vector and covariance matrix. 

The simulation evaluates the Box uncertainty set for the expected return vector and 
the Box uncertainty set for the covariance matrix over multiplerandomly selected asset subsets. 

Portfolio performance is compared with the Dow Jones Industrial Average index.

Note: The portfolio weight domain (x >= 0 or x unbounded) is defined in opt_mu_sigma.py 
and affects the outer optimization problem.
"""

import numpy as np
import datetime
import time
import matplotlib 
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
from scipy.io import loadmat

from getData import *
from bootstrapping import *
from simul_analysis_mu_sigma import *

# PORTFOLIO DEFINITIONS
ticker_symbols = ["AAPL", "AMGN", "AXP", "BA", "CAT", "CSCO", "CVX", "DIS", "GS", "HD", "HON", "IBM", "INTC", "JNJ", "JPM", "KO", "MCD", "MMM", "MRK", "MSFT", "NKE", "PG", "TRV", "UNH", "VZ", "WBA", "WMT"]
n = len(ticker_symbols)

start_date = datetime.datetime(2000,1,1) 
end_date = datetime.datetime(2024,12,31) 
interval = '1wk' #data per week

risk_aversion = 0.25

# Uncertainty-set parameter for the box uncertanty sets
delta = [0.05] * n 

# Bootstrap parameters
n_bootstrap = 1000 # Number of bootstrap samples
alpha_lower = 0.05  # For confidence intervals (replace 0.05 and 0.95 with desired percentiles)
alpha_upper = 0.95


# BILEVEL OPTIMIZATION PARAMETERS
x0 = np.ones(n) / n # initial portfolio used by the iterative bilevel algorithms
tolerance = 1e-6 # for stopping criterion
max_iterations = 100  # maximum number of iterations for the bilevel optimization algorithms

# SIMULATION DEFINITIONS
n_iter = 100 # Number of iterations for the simulation
W0 = 100 # initial investment
nstocks = 10 # number of assets to be selected from index

# Define the number of in-sample observations
diff = datetime.datetime(2019,12,31) - start_date
nr_days = diff.days # number of days
nr_weeks = nr_days // 7 # number of weeks
obs_in = nr_weeks # number of in-sample observations 

# Get weekly log returns for the selected assets
tableRend = get_log_returns_matrix(ticker_symbols, start_date, end_date, interval)
T = len(tableRend)
Sigma_sample = np.cov(tableRend, rowvar=False) # rowvar=False so each column represent a variable
mu_sample = np.mean(tableRend, axis=0)

# Construct the covariance matrix uncertainty bounds using bootstrap resampling
Sigma_lower, Sigma_upper = bootstrapping_Sigma(tableRend, n_bootstrap, alpha_lower, alpha_upper)

# Index data - the Dow Jones is used as a benchmark for the out-of-sample performance
tableRendIndex = get_log_returns_matrix(["^DJI"], start_date, end_date, interval)
y1 = port_value(tableRendIndex[0:obs_in],1,W0) # index value in-sample
y = port_value(tableRendIndex[obs_in:T],1,W0) # index value out-of-sample

# Load the predefined random asset selections used in the simulations from randomIndexMatrix
random_index_data = loadmat("randomIndexFile.mat")
random_index_matrix = random_index_data["randomIndexMatrix"]
first_100_vectors = random_index_matrix[:100, :] # Select first 100 vectors

print("Data finished")

# SIMULATION 
WW1 =[]
volatility_list1 = []
turnover_list1 = []
sharpe_list1 = []

for i in range(n_iter):
    start_it_time = time.time()

    # Select the assets used in the current simulation
    index = first_100_vectors[i, :]

    # Simulation with box uncertainty for mu and Box uncertainty for Sigma
    W_net1, rend_net1, turnovers1 = simul_analysis_box_box(tableRend, index, risk_aversion, W0, obs_in, delta, Sigma_lower, Sigma_upper, x0, tolerance, max_iterations)
    # Store the out-of-sample wealth trajectory
    WW1.append(W_net1)

    # Compute the out-of-sample volatility
    V1 = np.std(rend_net1)
    volatility_list1.append(V1)  

    # Compute the mean portfolio turnover  
    T1 = np.mean(turnovers1)
    turnover_list1.append(T1) 

    # Compute the Sharpe ratio
    sharpe1 = np.mean(rend_net1) / np.std(rend_net1)
    sharpe_list1.append(sharpe1)

    end_it_time = time.time()
    total_it_time = end_it_time - start_it_time 
    
    print(f"Iteration {i+1} completed in {total_it_time:.4f} seconds.")

# Average volatility across the simulation iterations
volatility_mean1 = np.mean(volatility_list1)

print("\n")
print("Average Volatility (out-of-sample)")
print(f"BoxBox: {volatility_mean1}")

# Average turnover across the simulation iterations
turnover_mean1 = np.mean(turnover_list1)

print("\n")
print("Average Turnover (out-of-sample)")
print(f"BoxBox: {turnover_mean1}")

# Average Sharpe ratio across the simulation iterations
sharpe_mean1 = np.mean(sharpe_list1)

print("\n")
print("Average Sharpe Ratio (net of transaction costs)")
print(f"BoxBox: {sharpe_mean1}")

# Plot average out-of-sample wealth
plt.plot(y, color='black', label='Index')
plt.plot(np.mean(WW1, axis=0), color='red', label='BoxBox')

plt.xlabel('Time (weeks)') 
plt.ylabel('Wealth (w)')
plt.title("Out-of-sample performance", fontsize=18)
plt.legend()
plt.savefig('musig_boxbox_xgeq0_lambda0.25.png')
plt.close() 

# Save simulation results in a document .txt
with open("results_BoxBox_xgeq0_lambda0.25.txt", "w") as f:
    # Index results
    f.write("=== index (y) ===")
    f.write(np.array2string(y, separator=', ') + "\n")
    f.write("\n")

    # BoxBox portfolio results
    f.write("=== BoxBox ===\n")
    f.write("W net:\n")
    f.write(np.array2string(np.mean(WW1, axis=0), separator=', ') + "\n")
    f.write("rend net:\n")
    f.write(np.array2string(rend_net1, separator=', ') + "\n")
    f.write("turnovers:\n")
    f.write(np.array2string(turnovers1, separator=', ') + "\n\n")
    f.write("Average Volatility (out-of-sample):\n")
    f.write(f" {volatility_mean1}\n")
    f.write("Average Turnover (out-of-sample):\n")
    f.write(f" {turnover_mean1}\n")
    f.write("Average Sharpe Ratio (net of transaction costs):\n")
    f.write(f" {sharpe_mean1}\n")