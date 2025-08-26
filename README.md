Airbnb Pricing Dynamics – MSc Business Analytics Dissertation
Overview : This repository contains the Python code developed for my MSc Business Analytics dissertation at the University of Warwick.
The study investigates the determinants of Airbnb pricing across five major cities (London, New York, Paris, Sydney, Toronto) and explores their competitive impact on the traditional hotel industry.

## Objectives
Identify structural, locational, and host-related factors that influence Airbnb listing prices.
Distinguish global versus local drivers of pricing using econometric and machine learning methods.
Assess the competitive implications of Airbnb pricing strategies for hotels.

## Methodology
The analysis combines three complementary approaches:
Method	Purpose 
Random Forest Regression (RFR)	Captures non-linear relationships and complex interactions; provides feature importance rankings.
Ordinary Least Squares (OLS)	Produces interpretable coefficient estimates for global effects; benchmarks predictive models.
Multiscale Geographically Weighted Regression (MGWR)	Models spatial heterogeneity, allowing coefficients to vary across neighborhoods; reveals local pricing patterns.
This combination ensures robust, interpretable, and spatially sensitive insights.

## Repository Structure
Airbnb-Pricing-Dissertation/
│
├── data/                     # Manually downloaded datasets (not included)
│   ├── london_listings.csv
│   ├── newyork_listings.csv
│   ├── paris_listings.csv
│   ├── sydney_listings.csv
│   └── toronto_listings.csv
│
├── DISSERTATION_5666191_Python_code.py   # Main analysis script
├── README.md
└── requirements.txt


## Datasets
Not included due to licensing restrictions. Download manually from Inside Airbnb for each city,
The code cannot fetch datasets automatically; they must be downloaded manually.
Place CSV files in /data as shown above.

# Loading Data in Python

The script automatically reads all CSVs in /data:

from pathlib import Path
import pandas as pd

DATA_DIR = Path("data")
csv_files = list(DATA_DIR.glob("*.csv"))

dfs = []
for f in csv_files:
    city_name = f.stem.split()[0].capitalize()
    df = pd.read_csv(f)
    df['city'] = city_name
    dfs.append(df)

airbnb = pd.concat(dfs, ignore_index=True)


This makes the code portable and user-friendly.

## Requirements : 
Python version: 3.8 or higher (tested up to 3.12)

## IDE recommended: Spyder (Anaconda) or Jupyter Notebook

## Libraries
pip install pandas numpy matplotlib seaborn statsmodels mgwr scikit-learn causalml

## Usage
Clone the repository:
git clone https://github.com/yourusername/Airbnb-Pricing-Dissertation.git
Download datasets for each city and place them in /data.
Run DISSERTATION_5666191_Python_code.py to preprocess data, fit models, and generate results.

# Outputs : Figures and tables are saved in the outputs/figs folder.

Visualizations include annotated bar plots, spatial pricing maps, and regression results.

# License: For educational and research purposes only. Datasets are from Inside Airbnb
 and must be downloaded manually. Redistribution is not permitted.

Contact : Deepika Reddy Pothireddy Gnyana
Email : deepika-reddy.pothireddy-gnyana@warwick.ac.uk 
