# Airbnb Pricing Dynamics — MSc Business Analytics Dissertation

## Overview  
This repository contains the Python code for my MSc Business Analytics dissertation (University of Warwick). The study investigates determinants of Airbnb prices across five cities (London, New York, Paris, Sydney, Toronto) and discusses competitive implications for the hotel industry.

## Key contributions
- Cross-city analysis with consistent preprocessing and trimming of extreme prices.  
- Triangulated methods: Random Forest (non-linear patterns), OLS (interpretable global effects), and MGWR (spatial heterogeneity).  
- Practical takeaways for pricing, policy, and market monitoring without making causal claims about hotels.

## Methods
| Method | Purpose |
|---|---|
| Random Forest Regression (RFR) | Captures non-linearities and interactions; ranks feature importance. |
| Ordinary Least Squares (OLS) | Interpretable coefficients and uncertainty; baseline for comparison. |
| Multiscale Geographically Weighted Regression (MGWR) | Allows coefficients to vary by location; reveals neighborhood-level patterns. |

## Repository structure
## Repository structure
Airbnb-Pricing-Dissertation/
├── data/ # Place city CSVs here (not tracked)
│ ├── london_listings.csv
│ ├── newyork_listings.csv
│ ├── paris_listings.csv
│ ├── sydney_listings.csv
│ └── toronto_listings.csv
├── outputs/
│ └── figs/ # Script writes figures/tables here
├── DISSERTATION_5666191_Python_code.py
├── README.md
└── requirements.txt


## Data
- Source: Inside Airbnb (city snapshots).  
- Datasets are **not** included and are **not** fetched automatically.  
- Download each city CSV from Inside Airbnb and place the files in `data/` using the filenames above.

## Quick start
Python 3.8–3.12 supported.

## Install dependencies:
pip install -r requirements.txt

## Run the Analysis 
python DISSERTATION_5666191_Python_code.py
Outputs (figures and tables) are written to outputs/figs/.

## Results at a glance
Global (OLS) estimates highlight room type and micro-location as dominant drivers.
RF confirms non-linearities and interactions in availability and review dynamics.
MGWR shows effects vary by neighborhood; some coefficients change in magnitude and even sign across space.

## Reproducibility
Install from requirements.txt in a clean virtual environment.
MGWR may require system geospatial libraries (PROJ/GEOS). If installation errors occur, try a fresh environment (e.g., python -m venv .venv && source .venv/bin/activate) and reinstall.
Trimming threshold: the script trims the right tail at the 99th percentile to reduce undue influence of extreme prices.

## Ethics and data governance
Inside Airbnb data are typically licensed under CC BY 4.0.
No scraping or PII processing was performed.
This is non–human-subjects research and generally exempt from ethics review.

## Requirements
Minimal working set: pip install pandas numpy matplotlib seaborn statsmodels mgwr scikit-learn
(Using pip install -r requirements.txt is recommended.)

## Limitations
City snapshots represent particular dates; results may shift with different snapshots.
No integrated hotel micro-data; findings are framed as implications, not causal impacts.
MGWR results depend on sampling and projection choices; sensitivity checks are advisable.

## How to cite
Pothireddy Gnyana, D. (2025). Airbnb Pricing Dynamics — MSc Business Analytics Dissertation (Code). University of Warwick. GitHub repository.

## Contact 
 Name : Deepika Reddy Pothireddy Gnyana
Email:deepika-reddy.pothireddy-gnyana@warwick.ac.uk
Study cities (5): London, New York, Paris, Sydney, Toronto
