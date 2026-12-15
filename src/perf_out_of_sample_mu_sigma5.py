"""
Out-of-sample performance simulation for robust portfolio optimization under uncertainty
in both the expected return vector and covariance matrix.

The simulation evaluates the ellipsoidal uncertainty set for the expected return vector
and the ellipsoidal uncertainty set for the covariance matrix over multiple randomly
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

# Bootstrap parameters
n_bootstrap = 1000 # Number of bootstrap samples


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
WW5 =[]
volatility_list5 = []
turnover_list5 = []
sharpe_list5 = []

for i in range(n_iter):
    start_it_time = time.time()

    # Select the assets used in the current simulation
    index = first_100_vectors[i, :]

    # Simulation with ellipsoidal uncertainty for mu and ellipsoidal uncertainty for Sigma
    W_net5, rend_net5, turnovers5 = simul_analysis_ellips_ellips(tableRend, index, risk_aversion, W0, obs_in, alpha, x0, tolerance, max_iterations)
    # Store the out-of-sample wealth trajectory
    WW5.append(W_net5)

    # Compute the out-of-sample volatility
    V5 = np.std(rend_net5)
    volatility_list5.append(V5)

    # Compute the mean portfolio turnover 
    T5 = np.mean(turnovers5)
    turnover_list5.append(T5)

    # Compute the Sharpe ratio
    sharpe5 = np.mean(rend_net5) / np.std(rend_net5)
    sharpe_list5.append(sharpe5)

    end_it_time = time.time()
    total_it_time = end_it_time - start_it_time 

    print(f"Iteration {i+1} completed in {total_it_time:.4f} seconds.")

# Average volatility across the simulation iterations
volatility_mean5 = np.mean(volatility_list5)

print("\n")
print("Average Volatility (out-of-sample)")
print(f"EllipsEllips: {volatility_mean5}")

# Average turnover across the simulation iterations
turnover_mean5 = np.mean(turnover_list5)

print("\n")
print("Average Turnover (out-of-sample)")
print(f"EllipsEllips: {turnover_mean5}")

# Average Sharpe ratio across the simulation iterations
sharpe_mean5 = np.mean(sharpe_list5)

print("\n")
print("Average Sharpe Ratio (net of transaction costs)")
print(f"EllipsEllips: {sharpe_mean5}")

# Plot average out-of-sample wealth
plt.plot(y, color='black', label='Index')
plt.plot(np.mean(WW5, axis=0), color='magenta', label='EllipsEllips')

plt.xlabel('Time (weeks)') 
plt.ylabel('Wealth (w)')
plt.title("Out-of-sample performance", fontsize=18)
plt.legend()
plt.savefig('musig_ellipsellips_xgeq0_lambda0.25.png')
plt.close() 

# Save simulation results in a document .txt
with open("results_EllipsEllips_xgeq0_lambda0.25.txt", "w") as f:
    # Index results
    f.write("=== index (y) ===")
    f.write(np.array2string(y, separator=', ') + "\n")
    f.write("\n")
    
    # EllipsEllips portfolio results
    f.write("=== EllipsEllips ===\n")
    f.write("W net:\n")
    f.write(np.array2string(np.mean(WW5, axis=0), separator=', ') + "\n")
    f.write("rend net:\n")
    f.write(np.array2string(rend_net5, separator=', ') + "\n")
    f.write("turnovers:\n")
    f.write(np.array2string(turnovers5, separator=', ') + "\n\n")
    f.write("Average Volatility (out-of-sample):\n")
    f.write(f" {volatility_mean5}\n")
    f.write("Average Turnover (out-of-sample):\n")
    f.write(f" {turnover_mean5}\n")
    f.write("Average Sharpe Ratio (net of transaction costs):\n")
    f.write(f" {sharpe_mean5}\n")