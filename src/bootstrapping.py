""" 
Bootstrap procedures for estimating uncertainty in the mean vector and covariance matrix of asset returns. 
The bootstrap estimates are used to construct uncertainty sets for the robust portfolio optimization models. 
"""

import numpy as np
from sklearn.utils import resample

def bootstrapping_mu(data, n_bootstrap, alpha_lower, alpha_upper):
  """ Estimate confidence intervals for the mean return vector using bootstrap resampling. """

  n = data.shape[1]
  T = data.shape[0]

  mu_bootstraps = np.empty((n_bootstrap, n))
  
  # Resample observations with replacement
  for i in range(n_bootstrap):
    idx = np.random.choice(T, size=T, replace=True)
    bootstrap_sample = data[idx]
    # Estimate the mean vector for each bootstrap sample
    mu_bootstraps[i] = np.mean(bootstrap_sample, axis=0)

  # Compute the lower and upper percentile bounds
  mu_lower = np.percentile(mu_bootstraps, alpha_lower * 100, axis=0)
  mu_upper = np.percentile(mu_bootstraps, alpha_upper * 100, axis=0)
  
  return mu_lower, mu_upper

def bootstrapping_Sigma(data, n_bootstrap, alpha_lower, alpha_upper):
  """ Estimate confidence intervals for the covariance matrix using bootstrap resampling. """

  n = data.shape[1]
  T = data.shape[0]
  
  Sigma_bootstraps = np.empty((n_bootstrap, n, n))
  # Resample observations with replacement
  for i in range(n_bootstrap):
    idx = np.random.choice(T, size=T, replace=True)
    bootstrap_sample = data[idx]
    # Estimate the covariance matrix for each bootstrap sample
    Sigma_bootstraps[i] = np.cov(bootstrap_sample, rowvar=False)

  # Compute the lower and upper percentile bounds
  Sigma_lower = np.percentile(Sigma_bootstraps, alpha_lower * 100, axis=0)
  Sigma_upper = np.percentile(Sigma_bootstraps, alpha_upper * 100, axis=0)

  return Sigma_lower, Sigma_upper


def bootstrapping_S_Sigma(data, n_bootstrap):
  """ Estimate the covariance matrix of the bootstrap covariance matrix estimates. """
  
  n, T = data.shape 
  bootstrap_samples = np.zeros((n_bootstrap, T, T))

  # Generate covariance estimates from bootstrap samples  
  for i in range(n_bootstrap):
    sample = resample(data)
    # Calculate the covariance matrix for each bootstrap sample
    bootstrap_samples[i] = np.cov(sample, rowvar=False)
    
  # Vectorize the covariance estimates before computing their covariance matrix
  vec_bootstrap_samples = bootstrap_samples.reshape(n_bootstrap, -1)
  S_Sigma = np.cov(vec_bootstrap_samples, rowvar=False)
  
  return S_Sigma