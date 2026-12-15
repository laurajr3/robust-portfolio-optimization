"""
Simulation of out-of-sample performance under uncertainty in the expected
return vector.

The simulation compares the Dow Jones index, equal-weight, minimum-variance,
classical mean-variance, and three robust mean-variance portfolios based on
box, ellipsoidal, and zero-net-adjustment uncertainty sets.

Note: The portfolio weight domain (x >= 0 or x unbounded) is defined in opt_mu.py and affects the optimization problems.
"""

import numpy as np
import datetime
import time
import matplotlib 
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
from scipy.io import loadmat

from getData import *
from simul_analysis_mu import *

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
delta_box = [0.05] * n # for box set
delta_scalar = 0.05

# SIMULATION PARAMETERS
n_iter = 500 # number of iterations for the simulation
W0 = 100 # initial investment
nstocks = 10 # number of assets to be selected from index

# Define the number of in-sample observations
diff = datetime.datetime(2019,12,31) - start_date 
nr_days = diff.days # number of days
nr_weeks = nr_days // 7 #number of weeks
obs_in = nr_weeks # number of in-sample observations 

# Get weekly log returns for the selected assets
tableRend = get_log_returns_matrix(ticker_symbols, start_date, end_date, interval)
T = len(tableRend)
Sigma_sample = np.cov(tableRend, rowvar=False) # rowvar=False so each column represents a variable
mu_sample = np.mean(tableRend, axis=0)

# Index data - the Dow Jones is used as a benchmark for the out-of-sample performance
tableRendIndex = get_log_returns_matrix(["^DJI"], start_date, end_date, interval)
y1 = port_value(tableRendIndex[0:obs_in],1,W0) # index value in-sample
y = port_value(tableRendIndex[obs_in:T],1,W0) # index value out-of-sample

print("Data Finished")
print("Shape de data:", np.shape(tableRend))
print("obs_in:", obs_in)
print("T:", T)

# SIMULATION
# Store out-of-sample wealth trajectories for each portfolio
WW0 =[]
WW1 = []
WW2 = []
WW3 = []
WW4 = []
WW5 = []
# Store the out-of-sample volatility for each simulation
volatility_list0 = []
volatility_list1 = []
volatility_list2 = []
volatility_list3 = []
volatility_list4 = []
volatility_list5 = []
# Store the mean portfolio turnover for each simulation
turnover_list0 = []
turnover_list1 = []
turnover_list2 = []
turnover_list3 = []
turnover_list4 = []
turnover_list5 = []
# Store the Sharpe ratio for each simulation
sharpe_list0 = []
sharpe_list1 = []
sharpe_list2 = []
sharpe_list3 = []
sharpe_list4 = []
sharpe_list5 = []

# Load the predefined random asset selections used in the simulations from randomIndexMatrix
random_index_data = loadmat("randomIndexFile.mat")
random_index_matrix = random_index_data["randomIndexMatrix"]

# Run the out-of-sample simulations
for i in range(n_iter):
    # Select the assets used in the current simulation
    index = random_index_matrix[i, :]

    # Equal-weight portfolio (1/n)
    start_it_time0 = time.time()
    W_net0, rend_net0, turnovers0 = simul_analysis_equal_weight(tableRend, index, T, W0, obs_in)
    end_it_time0 = time.time()
    total_it_time0 = end_it_time0 - start_it_time0 
    print(f"Iteration {i+1} completed in {total_it_time0:.4f} seconds.  1/n")

    # Minimum-variance portfolio
    start_it_time1 = time.time()
    W_net1, rend_net1, turnovers1 = simul_analysis_min_mv(tableRend, index, T, W0, obs_in)
    end_it_time1 = time.time()
    total_it_time1 = end_it_time1 - start_it_time1 
    print(f"Iteration {i+1} completed in {total_it_time1:.4f} seconds.  Minv")

    # Classical mean-variance portfolio
    start_it_time2 = time.time()
    W_net2, rend_net2, turnovers2 = simul_analysis_mv(tableRend, index, risk_aversion, T, W0, obs_in)
    end_it_time2 = time.time()
    total_it_time2 = end_it_time2 - start_it_time2 
    print(f"Iteration {i+1} completed in {total_it_time2:.4f} seconds.  MV")

    # Robust mean-variance portfolio with box uncertainty for mu
    start_it_time3 = time.time()
    W_net3, rend_net3, turnovers3  = simul_analysis_robust_mu_box(tableRend, index, risk_aversion, delta_box, T, W0, obs_in)
    end_it_time3 = time.time()
    total_it_time3 = end_it_time3 - start_it_time3 
    print(f"Iteration {i+1} completed in {total_it_time3:.4f} seconds.  RO Box")

    # Robust mean-variance portfolio with ellipsoidal uncertainty for mu
    start_it_time4 = time.time()
    W_net4, rend_net4, turnovers4 = simul_analysis_robust_mu_ellips(tableRend, index, risk_aversion, alpha, T, W0, obs_in)
    end_it_time4 = time.time()
    total_it_time4 = end_it_time4 - start_it_time4
    print(f"Iteration {i+1} completed in {total_it_time4:.4f} seconds.  RO Ellips")

    # Robust mean-variance portfolio with zero-net-adjustment uncertainty for mu
    start_it_time5 = time.time()
    W_net5, rend_net5, turnovers5 = simul_analysis_robust_mu_netalpha(tableRend, index, risk_aversion, alpha, T, W0, obs_in)
    end_it_time5 = time.time()
    total_it_time5 = end_it_time5 - start_it_time2 
    print(f"Iteration {i+1} completed in {total_it_time5:.4f} seconds.  RO NetAlpha")

    # Store the out-of-sample wealth trajectories
    WW0.append(W_net0)
    WW1.append(W_net1)
    WW2.append(W_net2)
    WW3.append(W_net3)
    WW4.append(W_net4)
    WW5.append(W_net5)

    # Compute the out-of-sample volatility
    V0 = np.std(rend_net0)
    V1 = np.std(rend_net1)
    V2 = np.std(rend_net2)
    V3 = np.std(rend_net3)
    V4 = np.std(rend_net4)
    V5 = np.std(rend_net5)

    volatility_list0.append(V0) 
    volatility_list1.append(V1)  
    volatility_list2.append(V2) 
    volatility_list3.append(V3) 
    volatility_list4.append(V4) 
    volatility_list5.append(V5) 
    
    # Compute the mean portfolio turnover 
    T0 = np.mean(turnovers0)
    T1 = np.mean(turnovers1)
    T2 = np.mean(turnovers2)
    T3 = np.mean(turnovers3)
    T4 = np.mean(turnovers4)
    T5 = np.mean(turnovers5)

    turnover_list0.append(T0)
    turnover_list1.append(T1) 
    turnover_list2.append(T2) 
    turnover_list3.append(T3) 
    turnover_list4.append(T4) 
    turnover_list5.append(T5) 
    
    # Compute the Sharpe ratio
    sharpe0 = np.mean(rend_net0) / np.std(rend_net0)
    sharpe1 = np.mean(rend_net1) / np.std(rend_net1)
    sharpe2 = np.mean(rend_net2) / np.std(rend_net2)
    sharpe3 = np.mean(rend_net3) / np.std(rend_net3)
    sharpe4 = np.mean(rend_net4) / np.std(rend_net4)
    sharpe5 = np.mean(rend_net5) / np.std(rend_net5)

    sharpe_list0.append(sharpe0) 
    sharpe_list1.append(sharpe1)
    sharpe_list2.append(sharpe2)
    sharpe_list3.append(sharpe3)
    sharpe_list4.append(sharpe4)
    sharpe_list5.append(sharpe5)

    print(f"Iteration {i+1} completed.")

# Average volatility over the 500 iterations
volatility_mean0 = np.mean(volatility_list0)
volatility_mean1 = np.mean(volatility_list1)
volatility_mean2 = np.mean(volatility_list2)
volatility_mean3 = np.mean(volatility_list3)
volatility_mean4 = np.mean(volatility_list4)
volatility_mean5 = np.mean(volatility_list5)

print("\n")
print("Average Volatility (out-of-sample)")
print(f"1/n: {volatility_mean0}")
print(f"MinV: {volatility_mean1}")
print(f"MV: {volatility_mean2}")
print(f"RO Box: {volatility_mean3}")
print(f"RO Ellios: {volatility_mean4}")
print(f"RO NetAplha: {volatility_mean5}")

# Average turnover over the 500 iterations
turnover_mean0 = np.mean(turnover_list0)
turnover_mean1 = np.mean(turnover_list1)
turnover_mean2 = np.mean(turnover_list2)
turnover_mean3 = np.mean(turnover_list3)
turnover_mean4 = np.mean(turnover_list4)
turnover_mean5 = np.mean(turnover_list5)

print("\n")
print("Average Turnover (out-of-sample)")
print(f"1/n: {turnover_mean0}")
print(f"MinV: {turnover_mean1}")
print(f"MV: {turnover_mean2}")
print(f"RO Box: {turnover_mean3}")
print(f"RO Ellios: {turnover_mean4}")
print(f"RO NetAplha: {turnover_mean5}")

# Average Sharpe ratio over the 500 simulations
sharpe_mean0 = np.mean(sharpe_list0)
sharpe_mean1 = np.mean(sharpe_list1)
sharpe_mean2 = np.mean(sharpe_list2)
sharpe_mean3 = np.mean(sharpe_list3)
sharpe_mean4 = np.mean(sharpe_list4)
sharpe_mean5 = np.mean(sharpe_list5)

print("\n")
print("Average Sharpe Ratio (net of transaction costs)")
print(f"1/n: {sharpe_mean0}")
print(f"MinV: {sharpe_mean1}")
print(f"MV: {sharpe_mean2}")
print(f"RO Box: {sharpe_mean3}")
print(f"RO Ellios: {sharpe_mean4}")
print(f"RO NetAplha: {sharpe_mean5}")

# Plot average out-of-sample wealth
plt.plot(y, color='black', label='Index')
plt.plot(np.mean(WW1, axis=0), color='red', label='MinV')
plt.plot(np.mean(WW2, axis=0), color='green', label='MV')
plt.plot(np.mean(WW3, axis=0), color='blue', label='RO Box')
plt.plot(np.mean(WW4, axis=0), color='gold', label='RO Ellips') 
plt.plot(np.mean(WW5, axis=0), color='magenta', label='RO NetAlpha')
plt.plot(np.mean(WW0, axis=0), color='dimgrey', label='1/n')

plt.xlabel('Time (weeks)') 
plt.ylabel('Wealth (w)')
plt.title("Out-of-sample performance", fontsize=18)
plt.legend()

plt.savefig('mu_graph_xgeq0_lambda0.25.png')
plt.close() 

# Save simulation results in a document .txt
with open("mu_results_xgeq0_lambda025.txt", "w") as f:

    # Index results
    f.write("=== index (y) ===")
    f.write(np.array2string(y, separator=', ') + "\n")

    # Equal-weight portfolio results
    f.write("=== 1/n ===\n")
    f.write("W net:\n")
    f.write(np.array2string(np.mean(WW0, axis=0), separator=', ') + "\n")
    f.write("rend net:\n")
    f.write(np.array2string(rend_net0, separator=', ') + "\n")
    f.write("turnovers:\n")
    f.write(np.array2string(turnovers0, separator=', ') + "\n\n")
    f.write("Average Volatility (out-of-sample):\n")
    f.write(f" {volatility_mean0}\n")
    f.write("Average Turnover (out-of-sample):\n")
    f.write(f" {turnover_mean0}\n")
    f.write("Average Sharpe Ratio (net of transaction costs):\n")
    f.write(f" {sharpe_mean0}\n")

    # Minimum-variance portfolio results
    f.write("=== MinV ===\n")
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

    # Classical mean-variance portfolio results
    f.write("=== MV ===\n")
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

    # Robust box uncertainty results
    f.write("=== RO Box ===\n")
    f.write("W net:\n")
    f.write(np.array2string(np.mean(WW3, axis=0), separator=', ') + "\n")
    f.write("rend net:\n")
    f.write(np.array2string(rend_net3, separator=', ') + "\n")
    f.write("turnovers:\n")
    f.write(np.array2string(turnovers3, separator=', ') + "\n\n")
    f.write("Average Volatility (out-of-sample):\n")
    f.write(f" {volatility_mean3}\n")
    f.write("Average Turnover (out-of-sample):\n")
    f.write(f" {turnover_mean3}\n")
    f.write("Average Sharpe Ratio (net of transaction costs):\n")
    f.write(f" {sharpe_mean3}\n")

    # Robust ellipsoidal uncertainty results
    f.write("=== RO Ellips ===\n")
    f.write("W net:\n")
    f.write(np.array2string(np.mean(WW4, axis=0), separator=', ') + "\n")
    f.write("rend net:\n")
    f.write(np.array2string(rend_net4, separator=', ') + "\n")
    f.write("turnovers:\n")
    f.write(np.array2string(turnovers4, separator=', ') + "\n\n")
    f.write("Average Volatility (out-of-sample):\n")
    f.write(f" {volatility_mean4}\n")
    f.write("Average Turnover (out-of-sample):\n")
    f.write(f" {turnover_mean4}\n")
    f.write("Average Sharpe Ratio (net of transaction costs):\n")
    f.write(f" {sharpe_mean4}\n")

    # Robust zero-net-adjustment uncertainty results
    f.write("=== RO NetAlpha ===\n")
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