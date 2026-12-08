# Customer Churn Analysis

Exploratory analysis and baseline modelling of customer churn for an internet service provider.

## Project structure

├── data/

│   └── raw/

│       └── Customer-Churn.csv

├── notebooks/

│   ├── 01_eda.py

│   ├── 02_baseline.py

│   └── 03_resampling.py

├── reports/

│   └── figures/          # created automatically by 01_eda.py

├── .venv/

├── requirements.txt

└── README.md 


## Setup

| Script | Purpose |
| --- | --- |
| 01_eda.py | Load data, clean TotalCharges, explore distributions, correlations, class imbalance |
| 02_baseline.py | Logistic regression baseline + simple over/undersampling experiments |
| 03_resampling.py | Compare baseline vs upsampling, downsampling and SMOTE (metrics + confusion matrices) |

## Data
Source file: data/raw/Customer-Churn.csv
7,043 customers, 16 columns
Target: Churn (Yes / No) — ~26.5% positive class

## Key findings (EDA)
7,043 customers and 16 columns. 26.5% churned: a moderate imbalance.

TotalCharges had 11 blanks, all new customers, filled with 0.

Contract separates churners strongly: 43% month-to-month, 11% one year, 3% two year.

Churn is also high for senior citizens and for internet customers without online security or tech support (about 42% each).

tenure and TotalCharges are highly correlated (0.83), so logistic regression coefficients should be interpreted with care.

Next step: baseline model on tenure, SeniorCitizen, MonthlyCharges and TotalCharges.

```powershell
# Create / activate virtual environment (if not already done)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt 

.\.venv\Scripts\Activate.ps1

Run from the project root: 

python notebooks\01_eda.py
python notebooks\02_baseline.py
python notebooks\03_resampling.py 
