# IFRS 9 PD Models Framework via Empirical Migration Matrix and Credit Cycle Index Approach 

![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python&style=for-the-badge)
![Pandas](https://img.shields.io/badge/pandas-Data%20Analysis-purple?logo=pandas&style=for-the-badge)
![NumPy](https://img.shields.io/badge/NumPy-Numerical-green?logo=numpy&style=for-the-badge)
![SciPy](https://img.shields.io/badge/SciPy-Scientific%20Computing-blue?logo=scipy&style=for-the-badge)
![statsmodels](https://img.shields.io/badge/statsmodels-Statistical%20Modeling-red?style=for-the-badge)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-blueviolet?style=for-the-badge&logo=Plotly&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-Visualization-3775a9?style=for-the-badge&logo=plotly&logoColor=white)
![MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

This repository implements a **migration matrix-based Probability of Default (PD)** model aligned with IFRS 9 Expected Credit Loss (ECL) requirements. The model estimates an **Empirical Migration Matrix (EMM)** from historical loan-level data and applies a **Credit Cycle Index (CCI)** derived from the Vasicek (1987) single factor framework to condition the Through-the-Cycle (TTC) matrix into a Point-in-Time (PiT) matrix using forecast macroeconomic variables. The resulting **PD term structures** are suitable for Stage 1, Stage 2, and lifetime ECL calculation.

<p align="center">
<img width="1536" height="1024" alt="การพัฒนาแบบจำลอง IFRS 9 PD Model ด้วย transition matrix แบบ credit cycle index ตั้งแต่ต้นจนจบ" src="images/overview.png" />
</p>

## Overview
This project implements an **EMM CCI PD Model** designed to support IFRS 9 ECL calculation. The model estimates a TTC migration matrix from observed loan grade transitions, extracts a time series of Credit Cycle Index (Z-Score, Z-Index) that summarises the systematic credit environment at each period, and links it to macroeconomic variables to generate the forward-looking PiT migration matrices and cumulative PD Term structures.

The implementation emphasises:
- Transparent, auditable migration matrix construction suitable for model governance
- Optimisation-based joint estimation of the CCI and asset correlation ($\rho$)
- Vectorised numerical computation for efficiency and scalability
- Forward-looking conditioning of the TTC matrix through a macroeconomic regression model of the CCI

The resulting PD Term structures can be directly used in Stage 1 and Stage 2 ECL Calculation. The project is intended to serve as a practical reference implementation for credit risk practitioners, model developers, and validators. All calculations are made explicit, facilitating validation, backtesting, and model explainability.

## Project Structure
```
pd_emm_cci_model/
├── .devcontainer/
│   └── devcontainer.json                         #Codespaces / Dev Container setup
├── model/                                        #Trained model and parameters (pkl.)
│   ├── rho.pkl
│   ├── fwl_model.pkl
│   └── lifetime_pd_term_structure.pkl
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_credit_cycle_index.ipynb
│   ├── 03_fwl_model.ipynb
│   └── 04_markov_lifetime.ipynb
├── src/
│   ├── data_io.py                                #R2 connection, load_data() and save_data()
│   ├── data_prep.py
│   ├── migration_matrix_cci.py
│   ├── regression_model.py
│   ├── lifetime_model.py
│   ├── stats_testing.py
│   └── plot_function.py
├── data/
│   ├── processed/
│   │   ├── migration_count.parquet
│   │   ├── average_matrix.parquet
│   │   ├── monthly_cci.parquet
│   │   ├── mev_transformed.parquet
│   │   └── mev_sign_transformed.parquet
│   └── raw/
│       └── mev_data.csv
├── images/                                        #Figures exported from notebooks
│   ├── overview.png
│   ├── ttc_overview.png
│   ├── average_matrix.png
│   ├── cci_overview.png
│   ├── historical_cci.png
│   ├── fwl_backtest.png
│   ├── lifetime_overview.png
│   └── lifetime_pd_term_structure.png
├── CLAUDE.md                                      #Data storage guidelines
├── LICENSE
├── requirements.txt
└── README.md
```

## Data Storage
Row-level datasets are not stored in this repository. They are kept in the Cloudflare R2 bucket `ds-data` and read and written only through `src/data_io.py` (`get_connection()`, `load_data()` and `save_data()`). Credentials are provided as Codespaces secrets (`R2_ACCOUNT_ID`, `R2_KEY_ID`, `R2_SECRET`).

<div align="center">

| R2 dataset | Description | Written by | Read by |
|---|---|:---:|:---:|
| `processed/behaviour_score` | Monthly loan-level transactions with delinquency bucket (`del`) | Shared dataset (outside this repo) | `01_data_preparation` |

</div>

Small aggregated outputs (e.g. `migration_count.parquet`, `average_matrix.parquet`, `monthly_cci.parquet`) are saved under `data/processed/` and tracked by git.

## Project Details
### 0. Model Segmentation
### 1. Unbiased Model

#### 1.1 Empirical Migration Matrix (TTC)
<p align="center">
<img width="1536" height="1024" alt="การพัฒนาแบบจำลอง IFRS 9 PD Model ด้วย transition matrix แบบ credit cycle index ตั้งแต่ต้นจนจบ" src="images/ttc_overview.png" />
</p>

**Empirical Migration Matrix:** A Through-the-Cycle (TTC) Migration matrix is estimated from historical loan level data by tracking grade transitions over a defined observation window. The number of transitions from grade $i$ at the observation month to grade $j$ (the worst grade over the next 12 months) is counted and pooled across all observation months, then normalised by the total population starting in grade $i$. This pooled (count-weighted) long-run matrix forms the TTC matrix $\mathbf{P}_{\text{TTC}}$, with the final column representing the observed default rate per grade.

<p align="center">
<img width="838" height="585" alt="การพัฒนาแบบจำลอง IFRS 9 PD Model ด้วย transition matrix แบบ credit cycle index ตั้งแต่ต้นจนจบ" src="images/average_matrix.png" />
</p>

#### 1.2 Credit Cycle Index
<p align="center">
<img width="1536" height="1024" alt="การพัฒนาแบบจำลอง IFRS 9 PD Model ด้วย transition matrix แบบ credit cycle index ตั้งแต่ต้นจนจบ" src="images/cci_overview.png" />
</p>

**CCI Model:** The Credit Cycle Index is estimated by fitting a time-varying Z-Score to each period's observed migration matrix. Based on the Vasicek (1987) single-factor model:

$$ P_t(ij) = \Phi\left(\frac{x_{i+1}^{\,j} - \sqrt{\rho}\, z_t}{\sqrt{1 - \rho}}\right) - \Phi\left(\frac{x_i^{\,j} - \sqrt{\rho}\, z_t}{\sqrt{1 - \rho}}\right) $$

$$
\min_{z_t} \sum_j \sum_i n_{t,G} \frac{\left[P_t(i,j) - \Delta\left(x_{i+1}^j, x_i^j, z_t\right)\right]^2}{\Delta\left(x_{i+1}^j, x_i^j, z_t\right)\left[1 - \Delta\left(x_{i+1}^j, x_i^j, z_t\right)\right]}
$$

The transition probabilities are expressed as threshold crossings of a standard normal distribution (Belkin, Suchower & Forest, 1998). The monthly CCI series ($Z_t$) and a single asset correlation ($\rho$) for all periods are jointly estimated by minimising the weighted squared error between the observed monthly migration matrices and the model implied migration probabilities, where the weight $n_{t,G}$ is the number of accounts starting in each grade, subject to the constraint $\text{std}(\{Z_t\}) = 1$. A higher CCI indicates better credit conditions (lower migration to default), therefore the expected signs of the MEV(s) in the forward-looking model are reversed relative to an ODR model.

<p align="center">
<img width="989" height="593" alt="การพัฒนาแบบจำลอง IFRS 9 PD Model ด้วย transition matrix แบบ credit cycle index ตั้งแต่ต้นจนจบ" src="images/historical_cci.png" />
</p>

### 2. Forward-looking Model
The forward-looking model finds the relationship between the Credit Cycle Index (CCI, Z-Index) and macroeconomic variables (MEV). It is implemented in `03_fwl_model`: MEV transformation, univariate analysis, variable clustering, all possible combinations of up to 3 MEV(s), and multiple linear regression with model assumption testing. The process is similar to an ODR model, with the dependent variable changed from ODR to CCI. Refer to [this repository](https://github.com/naenumtou/pd_cohort_model/blob/main/README.md#2-forward-looking-model) for the details of the forward-looking model consideration.

Residual stationarity is tested with the Engle-Granger cointegration test (ADF statistic on the residuals with MacKinnon p-value, p-value <= 0.1). The candidate models must pass the in-sample back-testing (exceed rate <= 25%) and the out-of-sample back-testing (breach rate <= 40%). The out-of-sample test uses a rolling window: the training window is fixed at half of the data and rolls forward by 1 month, and each round tests the next 12 months.

#### 2.1 Model Back-testing
The model back-testing of actual CCI and predicted CCI from the regression model have been displayed in the following section. The visualisation of model back-testing in the following:

<p align="center">
<img width="1000" height="600" alt="การพัฒนาแบบจำลอง IFRS 9 PD Model ด้วย transition matrix แบบ credit cycle index ตั้งแต่ต้นจนจบ" src="images/fwl_backtest.png" />
</p>

> Note: MODEL_768 is selected from the candidate models as the model with the highest R-Square. No expert input in this model.

### 3. Lifetime Model
**Conditional PIT Matrix:** For each forecast year $h$, the TTC matrix is shifted using the forecast $\hat{Z}_{t+h}$ (the average of the predicted monthly CCI in that year) to produce a period-specific PiT migration matrix by the formula below:

$$ P_t(i,j) = \Phi\left(\frac{x_{i+1}^j - \sqrt{\rho}\, \hat{z_t}}{\sqrt{1 - \rho}}\right) - \Phi\left(\frac{x_i^j - \sqrt{\rho}\, \hat{z_t}}{\sqrt{1 - \rho}}\right) $$

<p align="center">
<img width="1536" height="1024" alt="การพัฒนาแบบจำลอง IFRS 9 PD Model ด้วย transition matrix แบบ credit cycle index ตั้งแต่ต้นจนจบ" src="images/lifetime_overview.png" />
</p>

The cumulative multi-periods of PD Term structures are derived by chaining:

$$\mathbf{P}(h) = \prod_{t=1}^{h} \mathbf{P}_t^{\text{PiT}}$$

Years beyond the forecast horizon (3 years) use the PiT matrix of the last forecast year.

The last column of $\mathbf{P}(h)$ gives the cumulative PD per grade at horizon $h$, directly applicable to IFRS 9 Stage 1 (12-month) and Stage 2 (lifetime) ECL Calculation.

<p align="center">
<img width="990" height="593" alt="การพัฒนาแบบจำลอง IFRS 9 PD Model ด้วย transition matrix แบบ credit cycle index ตั้งแต่ต้นจนจบ" src="images/lifetime_pd_term_structure.png" />
</p>

## License
MIT · Built for learning purposes
