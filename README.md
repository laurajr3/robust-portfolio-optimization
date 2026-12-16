# Mean-Variance Portfolio Optimization with Robust Optimization: A Conic Approach

## 1. Project Overview

This project investigates robust portfolio optimization within the classical mean-variance framework, focusing on the impact of parameter uncertainty on portfolio allocation and out-of-sample performance.

Two sources of uncertainty are considered: (i) uncertainty in expected returns ($\mu$) and (ii) simultaneous uncertainty in expected returns ($\mu$) and the covariance matrix ($\Sigma$). Different uncertainty sets are explored to formulate robust optimization models.

The proposed strategies are compared against classical benchmarks, including the Dow Jones Industrial Average (DJIA), equal-weighted, minimum-variance, and mean-variance portfolios. The analysis considers both long-only and short-selling settings, as well as different levels of risk aversion ($\lambda$).

The resulting optimization problems are reformulated using conic optimization techniques, namely Second-Order Cone Programming (SOCP) and Semidefinite Programming (SDP), and implemented in Python.

Finally, historical financial data and out-of-sample simulations are used to evaluate portfolio performance based on cumulative wealth, Sharpe ratio, volatility, and portfolio turnover. Transaction costs are incorporated into the cumulative wealth calculations.

## 2. Research Objectives

The main objectives of this research are:

- To investigate the impact of parameter estimation uncertainty on mean-variance portfolio optimization.
- To assess whether accounting for uncertainty in both expected returns and the covariance matrix leads to improved portfolio performance compared to considering uncertainty in expected returns alone.
- To evaluate whether the potential performance gains justify the additional modelling and computational complexity associated with uncertainty in both parameters.
- To derive tractable conic reformulations of the robust optimization problems and implement them in Python.
- To compare the out-of-sample performance of robust strategies against classical portfolio allocation methods.

## 3. Methodology

### 3.1 Classical Portfolio Optimization

The methodology begins with three classical portfolio allocation strategies:

- **Equal-weighted portfolio:** allocates the same weight to each asset.
- **Minimum-variance portfolio:** minimizes portfolio variance without explicitly targeting a return level.
- **Mean-variance portfolio:** balances expected return and portfolio risk according to a specified risk aversion level.

These strategies serve as benchmarks against which the proposed robust optimization models are evaluated, while the DJIA provides a market reference for comparison.

### 3.2 Robust Optimization under Uncertainty in Expected Returns

Robust optimization follows a worst-case approach, in which portfolio decisions are made considering the most adverse realization of the uncertain parameters within the specified uncertainty sets. This provides a conservative framework for portfolio allocation, with the degree of conservatism depending on the size and structure of the uncertainty sets.

The first group of robust optimization models accounts for uncertainty in the expected return vector ($\mu$).

Three types of uncertainty sets are considered:

- **Box uncertainty set**
- **Ellipsoidal uncertainty set**
- **Zero-net alpha-adjustment uncertainty set**

These models are used to assess how different representations of uncertainty in expected returns affect portfolio allocation and out-of-sample performance.

### 3.3 Robust Optimization under Uncertainty in Expected Returns and Covariance Matrix

The second group of robust optimization models accounts for simultaneous uncertainty in expected returns ($\mu$) and the covariance matrix ($\Sigma$).

Two uncertainty sets are considered for expected returns, while three alternative uncertainty sets are considered for the covariance matrix, resulting in six model configurations:

| Expected Returns ($\mu$) | Covariance Matrix ($\Sigma$) |
|:---:|:---:|
| Box | Box |
| Box | Ellipsoidal |
| Box | Vectorization-based |
| Ellipsoidal | Box |
| Ellipsoidal | Ellipsoidal |
| Ellipsoidal | Vectorization-based |

These configurations allow for the comparison of different uncertainty set specifications and their impact on portfolio allocation and out-of-sample performance.

### 3.4 Conic Optimization Formulations

The robust optimization models are reformulated into tractable conic optimization problems, using:

- **Second-Order Cone Programming (SOCP)**
- **Semidefinite Programming (SDP)**

The appropriate formulation depends on the structure of the uncertainty sets. The resulting optimization problems are implemented in Python and solved using numerical optimization algorithms through the MOSEK Fusion framework.
The full mathematical formulations and conic reformulations of the optimization models are provided in the research paper (see Section 9).

## 4. Empirical Analysis

### 4.1 Data

The empirical analysis uses weekly logarithmic returns computed from the adjusted closing prices of 27 Dow Jones stocks and the Dow Jones Industrial Average (DJIA) index, retrieved from Yahoo Finance.

- **Full sample period:** January 2000 – December 2024 (1304 observations).
- **Estimation period:** January 2000 – December 2019 (1043 observations).
- **Data frequency:** Weekly.
- **Return measure:** Logarithmic returns.
- **Data source:** Yahoo Finance.

Three stocks (Salesforce, Dow Inc., and Visa) were excluded due to incomplete historical data over the sample period.

### 4.2 Portfolio Strategies and Experimental Settings

The first set of experiments considers uncertainty in expected returns ($\mu$) only. The following strategies are compared:

- **Market benchmark:** Dow Jones Industrial Average (DJIA).
- **Classical benchmarks:** Equal-weighted ($1/n$), minimum-variance (MinV), and mean-variance (MV) portfolios.
- **Robust strategies:** Box uncertainty (RO Box), ellipsoidal uncertainty (RO Ellips), and the zero-net alpha-adjustment approach (RO NetAlpha).

Both long-only and short-selling settings are considered, with different levels of risk aversion. The analysis focuses primarily on $\lambda=0.25$, while the outcomes for alternative risk aversion levels are reported in the appendix of the research paper, available [here](docs/research_paper.pdf).

To reflect portfolio selection by investors with different asset preferences, 10 assets are randomly selected from the 27 available stocks in each simulation. This also reflects the practical considerations involved in managing a portfolio with a smaller number of assets. Each experiment is repeated 500 times, with portfolios rebalanced weekly. 

The second set of experiments considers uncertainty in expected returns ($\mu$) and the covariance matrix ($\Sigma$), using the six model configurations described in Section 3.3. These configurations are referred to as BoxBox, BoxEllips, BoxVec, EllipsBox, EllipsEllips, and EllipsVec, respectively.

These experiments follow the same general simulation framework, with a risk aversion parameter of $\lambda=0.25$. Due to the greater computational complexity of these models, the simulations are repeated 100 times instead of 500.

### 4.3 Out-of-Sample Performance Evaluation

Portfolio performance is evaluated through out-of-sample simulations. At each rebalancing date, portfolio weights are determined using the estimation data, and the subsequent period's returns are used to update portfolio wealth.

Transaction costs are incorporated by subtracting 0.5% of portfolio turnover from gross portfolio returns. Each simulation starts with an initial investment of 100 monetary units, and net wealth is accumulated over the out-of-sample period.

The strategies are compared using four performance measures:

- **Cumulative portfolio wealth:** Net accumulated wealth at the end of the simulation period.
- **Sharpe ratio:** Mean net portfolio return divided by its standard deviation, assuming a zero risk-free rate.
- **Portfolio volatility:** Standard deviation of out-of-sample net returns.
- **Portfolio turnover:** Average absolute change in portfolio weights across rebalancing periods, accounting for asset returns.

For each strategy, the performance measures are averaged across the simulation iterations. The results are used to assess portfolio performance, diversification, and stability, with particular emphasis on whether incorporating covariance uncertainty provides sufficient benefits to justify the additional modelling and computational complexity. Detailed results and individual model plots are provided in the appendix of the research paper, available [here](docs/research_paper.pdf).

## 5. Results and Discussion

### 5.1. Uncertainty in Expected Returns ($\mu$)
Figure 1 compares the out-of-sample cumulative wealth of the portfolio strategies under long-only constraints, while Figure 2 presents the results when short-selling is allowed. Table 1 summarizes the corresponding out-of-sample performance metrics, including the Sharpe ratio, volatility, turnover, and final accumulated wealth.

<p align="center">
  <img src="results/figures/graph_mu_long_only.png"
       alt="Out-of-sample performance under long-only constraints"
       width="400">
</p>

<p align="center">
  <em>Figure 1 – Out-of-sample performance comparison under uncertainty in expected returns (μ), with long-only constraints, for λ = 0.25.</em>
</p>

<p align="center">
  <img src="results/figures/graph_mu_short_selling.png"
       alt="Out-of-sample performance under short-selling constraints"
       width="400">
</p>

<p align="center">
  <em>Figure 2 – Out-of-sample performance comparison under uncertainty in expected returns (μ), with short-selling allowed, for λ = 0.25.</em>
</p>

<p align="center">
  <img src="results/figures/graph_mu_short_selling_zoom.png"
       alt="Zoomed out-of-sample performance under uncertainty in expected returns, with short-selling allowed"
       width="400">
</p>

<p align="center">
  <em>Figure 2 (zoomed) – Out-of-sample performance comparison under uncertainty in expected returns (μ), with short-selling allowed, for λ = 0.25.</em>
</p>


<p align="center">
  <img src="results/tables/table_mu.png"
       alt="Average out-of-sample Sharpe ratio, volatility, portfolio turnover, and final accumulated wealth"
       width="1000">
</p>

<p align="center">
  <em>Table 1 – Average out-of-sample Sharpe ratio (SR), volatility (V), portfolio turnover (T), and final accumulated wealth (AW), under uncertainty in expected returns (μ), with and without short-selling constraints, for λ = 0.25.</em>
</p>

**Long-only portfolios:** The MV and RO Box strategies achieve the highest performance, with nearly identical results. Both reach a Sharpe ratio of approximately 0.083 and final accumulated wealth of 214.3, outperforming the other strategies, with portfolio volatility of 0.038 and turnover of 0.051. The RO Ellips strategy provides a more conservative alternative, achieving a final accumulated wealth of 138.3 and a Sharpe ratio of 0.058, with lower volatility (0.024) and turnover (0.023). The MinV, equally weighted, and RO NetAlpha strategies deliver more modest results, with final accumulated wealth around 125, with RO NetAlpha performing almost identically to the equally weighted portfolio.
The DJIA benchmark reaches a final accumulated wealth of 132.45, outperforming MinV, the equally weighted portfolio, and RO NetAlpha, but remaining below RO Ellips, RO Box, and MV.

**Portfolios allowing short-selling:** The MV strategy achieves substantially higher final accumulated wealth (10893.2), but this comes at the expense of considerably higher volatility (0.238) and turnover (3.688), indicating a much less stable investment strategy. Apart from MV, the remaining strategies display broadly similar performance across both constraint settings.

Overall, the results highlight the sensitivity of the classical MV strategy to short-selling and the risk-aversion parameter. While it can achieve substantially higher accumulated wealth when short-selling is allowed, this comes at the expense of considerably greater volatility and portfolio turnover. RO Box, on the other hand, delivers comparatively stable performance across both constraint settings, with similar final accumulated wealth, Sharpe ratios, volatility, and portfolio turnover.

### 5.2. Uncertainty in Expected Returns and Covariance Matrix ($\mu$ and $\Sigma$)

Figures 3 and 4 compare the out-of-sample cumulative wealth of the six robust portfolio strategies under long-only constraints and when short-selling is allowed, respectively. Table 2 summarizes their corresponding performance metrics.

<p align="center">
  <img src="results/figures/graph_mu_sigma_long_only.png"
       alt="Out-of-sample performance under uncertainty in expected returns and the covariance matrix, with long-only constraints"
       width="400">
</p>

<p align="center">
  <em>Figure 3 – Out-of-sample performance comparison under uncertainty in expected returns (μ) and the covariance matrix (Σ), with long-only constraints, for λ = 0.25.</em>
</p>

<p align="center">
  <img src="results/figures/graph_mu_sigma_short_selling.png"
       alt="Out-of-sample performance under uncertainty in expected returns and the covariance matrix, with short-selling allowed"
       width="400">
</p>

<p align="center">
  <em>Figure 4 – Out-of-sample performance comparison under uncertainty in expected returns (μ) and the covariance matrix (Σ), with short-selling allowed, for λ = 0.25.</em>
</p>

<p align="center">
  <img src="results/figures/graph_mu_sigma_short_selling_zoom.png"
       alt="Zoomed out-of-sample performance under uncertainty in expected returns and the covariance matrix, with short-selling allowed"
       width="400">
</p>

<p align="center">
  <em>Figure 4 (zoomed) – Out-of-sample performance comparison under uncertainty in expected returns (μ) and the covariance matrix (Σ), with short-selling allowed, for λ = 0.25.</em>
</p>

<p align="center">
  <img src="results/tables/table_mu_sigma.png"
       alt="Average out-of-sample Sharpe ratio, volatility, portfolio turnover, and final accumulated wealth"
       width="1000">
</p>

<p align="center">
  <em>Table 2 – Average out-of-sample Sharpe ratio (SR), volatility (V), portfolio turnover (T), and final accumulated wealth (AW), under uncertainty in expected returns (μ) and the covariance matrix (Σ), with and without short-selling constraints, for λ = 0.25.</em>
</p>

**Long-only portfolios:** The BoxBox, BoxEllips, and BoxVec strategies achieve the highest performance, clearly outperforming the remaining strategies. BoxBox performs slightly better, reaching a Sharpe ratio of 0.085 and final accumulated wealth of 216.7. BoxEllips and BoxVec produce nearly identical results, with final accumulated wealth around 211. EllipsEllips delivers intermediate performance, while EllipsBox and EllipsVec provide more conservative results, with lower volatility and turnover. Overall, the models using a Box uncertainty set for $\mu$ perform similarly to the MV and RO Box strategies from the previous section.

**Portfolios allowing short-selling:** The results differ substantially depending on the uncertainty set used for $\mu$. The three models using a Box uncertainty set for $\mu$ (BoxBox, BoxEllips, and BoxVec) achieve considerably higher final accumulated wealth, around 12700. Among them, BoxBox provides the best balance between risk and return, achieving the highest Sharpe ratio (0.098), as well as lower volatility (0.154) and turnover (1.775) compared to BoxEllips and BoxVec.
In contrast, the models based on ellipsoidal uncertainty in $\mu$ exhibit substantial instability, with negative Sharpe ratios, high volatility and turnover, and negative final accumulated wealth.

Overall, the results highlight the importance of the uncertainty set used for expected returns when short-selling is allowed. The models using a Box uncertainty set for $\mu$ provide more consistent performance across both portfolio settings, whereas those using an Ellipsoidal uncertainty set for $\mu$ become highly unstable when short-selling is permitted. Among the six configurations, BoxBox achieves the best overall performance while relying on a simpler uncertainty structure.

### 5.3. Portfolio Diversification

Portfolio diversification is assessed by examining the allocation of weights across the selected assets for $\lambda=0.25$.

**Uncertainty in expected returns ($\mu$):** The results show substantial differences in portfolio concentration across strategies. The MV and RO Box portfolios are the least diversified under long-only constraints, often allocating most of the capital to a single asset. When short-selling is allowed, MV becomes more diversified but relies on large positive and negative positions. RO Box, in contrast, maintains non-negative weights even when short-selling is permitted. MinV and RO Ellips provide more diversified and stable allocations, typically concentrating their investments in approximately four assets, while RO NetAlpha produces an equally weighted portfolio.

**Uncertainty in expected returns and covariance matrix ($\mu$ and $\Sigma$):** Under long-only constraints, all six models exhibit very limited diversification, generally allocating all capital to a single asset. When short-selling is allowed, portfolio weights become more distributed but also considerably more extreme. The BoxBox, BoxEllips, and BoxVec models display relatively more controlled allocations, with BoxEllips and BoxVec producing nearly identical weights. In contrast, EllipsBox exhibits the most extreme positions, with particularly large positive and negative weights.

Overall, allowing short-selling increases the number of assets represented in portfolios but can also lead to highly concentrated long and short positions. The results highlight that greater diversification in terms of the number of assets does not necessarily imply more balanced portfolio allocations.

### 5.4. Main Findings

The empirical results show that the performance and stability of robust portfolio strategies depend strongly on the choice of uncertainty sets and portfolio constraints. When considering uncertainty only in expected returns, RO Box provides a consistent and relatively simple alternative to the classical MV model. When uncertainty in both expected returns and the covariance matrix is considered, BoxBox achieves the best performance among the six configurations.

Comparing RO Box and BoxBox highlights the impact of incorporating covariance uncertainty. Under long-only constraints, both models deliver very similar results. When short-selling is allowed, BoxBox achieves substantially higher accumulated wealth and a higher Sharpe ratio, but also entails higher volatility and turnover than RO Box, although both remain below the levels observed for the classical MV model. Overall, incorporating additional uncertainty can improve performance in certain settings, but does not guarantee better results, highlighting the importance of balancing performance, risk, stability, and computational complexity.


## 6. Repository Structure

```text
robust-portfolio-optimization/
│
├── README.md
├── requirements.txt
│
├── docs/
│   └── research_paper.pdf
│
├── data/
│   └── randomIndexFile.mat
│
├── src/
│   ├── getData.py
│   ├── bootstrapping.py
│   ├── opt_mu.py
│   ├── opt_mu_sigma.py
│   ├── biopt_algorithms.py
│   ├── simul_analysis_mu.py
│   ├── simul_analysis_mu_sigma.py
│   ├── perf_out_of_sample_mu.py
│   ├── perf_out_of_sample_mu_sigma1.py
│   ├── perf_out_of_sample_mu_sigma2.py
│   ├── perf_out_of_sample_mu_sigma3.py
│   ├── perf_out_of_sample_mu_sigma4.py
│   ├── perf_out_of_sample_mu_sigma5.py
│   └── perf_out_of_sample_mu_sigma6.py
│
└── results/
    ├── figures/
    │   ├── graph_mu_long_only.png
    │   ├── graph_mu_short_selling.png
    │   ├── graph_mu_short_selling_zoom.png
    │   ├── graph_mu_sigma_long_only.png
    │   ├── graph_mu_sigma_short_selling.png
    │   └── graph_mu_sigma_short_selling_zoom.png
    │
    └── tables/
        ├── table_mu.png
        └── table_mu_sigma.png
```

## 7. Technologies and Tools

The project is implemented in Python and uses the following libraries and tools:

- **Python** – Main programming language.
- **NumPy** – Numerical computations and matrix operations.
- **SciPy** – Statistical functions, linear algebra operations, and MATLAB file loading.
- **MOSEK Fusion** – Mathematical optimization and conic programming.
- **scikit-learn** – Bootstrap resampling.
- **yfinance** – Historical financial data retrieval.
- **Matplotlib** – Data visualization and empirical results.

The required Python dependencies are listed in `requirements.txt` and can be installed using:

```bash
pip install -r requirements.txt
```

**Note:** MOSEK requires a valid license to run the optimization models. Further information is available on the [MOSEK Licensing page](https://www.mosek.com/products/academic-licenses/).

## 8. Future Research

Further research could extend the empirical analysis to different datasets and time periods to assess the robustness of the findings across different market conditions. Additional experiments could also investigate the impact of different risk aversion levels on portfolio performance under uncertainty in expected returns and the covariance matrix.

## 9. Research Document

The full research paper presents the theoretical foundations, mathematical formulations, conic reformulations, and detailed empirical analysis of the project.

[Read the full research paper](docs/research_paper.pdf)

**Research title:** *Mean-Variance Criterion with Robust Optimization in Financial Decision: A Conic Approach*

## 10. Author

This project originated from a Master's thesis developed over one semester and was subsequently extended through approximately 1.5 years of further research in robust portfolio optimization, mathematical optimization, and quantitative financial analysis.
