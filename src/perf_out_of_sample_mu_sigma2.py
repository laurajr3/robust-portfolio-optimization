"""
Out-of-sample performance simulation for robust portfolio optimization under uncertainty
in both the expected return vector and covariance matrix.

The simulation evaluates the Box uncertainty set for the expected return vector and
the ellipsoidal uncertainty set for the covariance matrix over multiple randomly
selected asset subsets.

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
interval = '1wk' # data per week

risk_aversion = 0.25

# Confidence level for the ellipsoidal uncertainty sets
alpha = 0.95 

# Uncertainty-set parameter for the box uncertanty sets
delta = [0.05] * n

# Bootstrap parameters
n_bootstrap = 1000 # Number of bootstrap samples

# BILEVEL OPTIMIZATION PARAMETERS
x0 = np.ones(n) / n # initial portfolio used by the iterative bilevel algorithms
tolerance = 1e-6 # for stopping criterion
max_iterations = 100  # maximum number of iterations for the bilevel optimization algorithms

# SIMULATION DEFINITIONS
n_iter = 100 # number of iterations for the simulation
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

# Index data - the Dow Jones is used as a benchmark for the out-of-sample performance
tableRendIndex = get_log_returns_matrix(["^DJI"], start_date, end_date, interval)
y1 = port_value(tableRendIndex[0:obs_in],1,W0) #index value in-sample
y = port_value(tableRendIndex[obs_in:T],1,W0) #index value out-of-sample

# Load the predefined random asset selections used in the simulations from randomIndexMatrix
random_index_data = loadmat("randomIndexFile.mat")
random_index_matrix = random_index_data["randomIndexMatrix"]
first_100_vectors = random_index_matrix[:100, :] # Select first 100 vectors

print("Data finished")

# SIMULATION 
WW2 =[]
volatility_list2 = []
turnover_list2 = []
sharpe_list2 = []

for i in range(n_iter):
    start_it_time = time.time()

    # Select the assets used in the current simulation
    index = first_100_vectors[i, :]

    # Simulation with box uncertainty for mu and ellipsoidal uncertainty for Sigma
    W_net2, rend_net2, turnovers2 = simul_analysis_box_ellips(tableRend, index, risk_aversion, W0, obs_in, delta, alpha, x0, tolerance, max_iterations)
    # Store the out-of-sample wealth trajectory
    WW2.append(W_net2)

    # Compute the out-of-sample volatility
    V2 = np.std(rend_net2) 
    volatility_list2.append(V2) 

    # Compute the mean portfolio turnover 
    T2 = np.mean(turnovers2)
    turnover_list2.append(T2) 

    # Compute the Sharpe ratio
    sharpe2 = np.mean(rend_net2) / np.std(rend_net2)
    sharpe_list2.append(sharpe2)

    end_it_time = time.time()
    total_it_time = end_it_time - start_it_time 

    print(f"Iteration {i+1} completed in {total_it_time:.4f} seconds.")


# Average volatility across the simulation iterations
volatility_mean2 = np.mean(volatility_list2)

print("\n")
print("Average Volatility (out-of-sample)")
print(f"BoxEllips: {volatility_mean2}")

# Average turnover across the simulation iterations
turnover_mean2 = np.mean(turnover_list2)

print("\n")
print("Average Turnover (out-of-sample)")
print(f"BoxEllips: {turnover_mean2}")

# Average Sharpe ratio across the simulation iterations
sharpe_mean2 = np.mean(sharpe_list2)

print("\n")
print("Average Sharpe Ratio (net of transaction costs)")
print(f"BoxEllips: {sharpe_mean2}")

# Plot average out-of-sample wealth
plt.plot(y, color='black', label='Index')
plt.plot(np.mean(WW2, axis=0), color='green', label='BoxEllips')

plt.xlabel('Time (weeks)') 
plt.ylabel('Wealth (w)')
plt.title("Out-of-sample performance", fontsize=18)
plt.legend() 
#plt.show() 
plt.savefig('musig_boxellips_xgeq0_lambda0.25.png')
plt.close() 

# Save simulation results in a document .txt
with open("results_BoxEllips_xgeq0_lambda0.25.txt", "w") as f:
    # Index results
    f.write("=== index (y) ===")
    f.write(np.array2string(y, separator=', ') + "\n")
    f.write("\n")
    
    # BoxEllips portfolio results
    f.write("=== BoxEllips ===\n")
    f.write("W net:\n")
    f.write(np.array2string(np.mean(WW2, axis=0), separator=', ') + "\n")
    f.write("rend net:\n")
    f.write(np.array2string(rend_net2, separator=', ') + "\n")
    f.write("turnovers:\n")
    f.write(np.array2string(turnovers2, separator=', ') + "\n\n")
    f.write("Average Volatility (out-of-sample):\n")
    f.write(f" {volatility_mean2}\n")
    f.write("Average Turnover (out-of-sample):\n")
    f.write(f" {turnover_mean2}\n")
    f.write("Average Sharpe Ratio (net of transaction costs):\n")
    f.write(f" {sharpe_mean2}\n")