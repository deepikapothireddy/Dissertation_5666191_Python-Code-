# -*- coding: utf-8 -*-
"""
Created on Mon Aug 25 17:47:08 2025

@author: deepi
"""

# -*- coding: utf-8 -*-
"""
Created on Thu Aug 14 10:00:02 2025

@author: deepi
"""

# ============================================
# Airbnb Multi-City Analysis (USD end-to-end)
# EDA → RF → OLS (global & city) → MGWR hook → Forecast
# Figures are annotated, fonts large, zero bars skipped
# ============================================

import os
from pathlib import Path
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import dmatrices
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
import matplotlib.dates as mdates

# ---------- CONFIG ----------
CITY_PATHS = {
    "London":  r"C:/Users/deepi/Downloads/london listings.csv",
    "New York":r"C:/Users/deepi/Downloads/Newyork Listings.csv",
    "Toronto": r"C:/Users/deepi/Downloads/Toronto Listings.csv",
    "Sydney":  r"C:/Users/deepi/Downloads/sydney listings.csv",
    "Paris":   r"C:/Users/deepi/Downloads/Paris Listings.csv",
}
FX_TO_USD = {"London":1.28, "New York":1.00, "Toronto":0.73, "Sydney":0.66, "Paris":1.09}

SAVE_DIR = Path("outputs")
FIG_DIR  = SAVE_DIR/"figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 600,
    "font.size": 13,
    "axes.titlesize": 18,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
})

# ---------- helpers ----------
def savefig_tight(name: str):
    p_png = FIG_DIR / f"{name}.png"
    p_pdf = FIG_DIR / f"{name}.pdf"
    plt.savefig(p_png, bbox_inches="tight")
    plt.savefig(p_pdf, bbox_inches="tight")
    print(f"Saved: {p_png} | {p_pdf}")

def annotate_bars(ax, fmt="${:.0f}", min_height=1e-6, pad=0.015, **kw):
    ymax = ax.get_ylim()[1]
    for p in ax.patches:
        h = p.get_height()
        if (h is None) or np.isnan(h) or h < min_height:
            continue
        x = p.get_x() + p.get_width()/2
        ax.text(x, h + pad*ymax, fmt.format(h), ha="center", va="bottom", **kw)

def annotate_hbars(ax, fmt="{:.2f}", min_width=1e-6, pad=0.01, **kw):
    xmax = ax.get_xlim()[1]
    for p in ax.patches:
        w = p.get_width()
        if (w is None) or np.isnan(w) or abs(w) < min_width:
            continue
        y = p.get_y() + p.get_height()/2
        ax.text(w + pad*xmax*np.sign(w), y, fmt.format(w),
                ha="left" if w>=0 else "right", va="center", **kw)

# ---------- 1) Load & Clean (USD first!)
def load_and_clean(city, path):
    df = pd.read_csv(path)
    df["city"] = city
    # price -> numeric then USD
    if df["price"].dtype == object:
        df["price"] = df["price"].replace(r"[\$,£€]", "", regex=True)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["price", "latitude", "longitude"])
    df = df[df["price"] > 0].copy()
    df["price_usd"] = df["price"] * FX_TO_USD[city]
    # trim outliers for stability
    cap = df["price_usd"].quantile(0.99)
    df = df[df["price_usd"] <= cap].copy()
    # log price
    df["log_price"] = np.log(df["price_usd"])
    # host pro
    if "calculated_host_listings_count" in df.columns:
        df["host_professional"] = (pd.to_numeric(
            df["calculated_host_listings_count"], errors="coerce") > 1).astype(int)
    else:
        df["host_professional"] = 0
    return df

dfs = [load_and_clean(c, p) for c,p in CITY_PATHS.items()]
airbnb = pd.concat(dfs, ignore_index=True)

# room_type dummies (drop_first=True so "Entire home/apt" is baseline)
if "room_type" in airbnb.columns:
    airbnb = pd.concat(
        [airbnb, pd.get_dummies(airbnb["room_type"], prefix="room_type", drop_first=True)],
        axis=1
    )

# ---------- 2) Summary tables ----------
summ = (airbnb
        .groupby("city")
        .agg(
            n=("price_usd","count"),
            mean_price=("price_usd","mean"),
            median_price=("price_usd","median"),
            std_price=("price_usd","std"),
            min_price=("price_usd","min"),
            max_price=("price_usd","max"),
            mean_log=("log_price","mean")
        )
        .round(2))
print("\nSummary by city (USD):\n", summ)

# ---------- 3) EDA FIGURES ----------
# 3.1 Boxplot (log scale)
plt.figure(figsize=(11,6.5))
sns.boxplot(data=airbnb, x="city", y="price_usd", color="#4C78A8")
plt.yscale("log")
plt.title("Figure 1. Price Distribution by City (USD, log scale)")
plt.xlabel("City"); plt.ylabel("Price (USD)")
savefig_tight("eda_01_price_box_city_log"); plt.show()

# 3.2 Average price by room type & city (annotated; skip zero)
avg = (airbnb.groupby(["room_type","city"])["price_usd"].mean().reset_index())
plt.figure(figsize=(13,7))
ax = sns.barplot(data=avg, x="room_type", y="price_usd", hue="city")
ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
plt.title("Figure 2. Average Price by Room Type & City (USD)")
plt.xlabel("Room Type"); plt.ylabel("Average Price (USD)")
annotate_bars(ax, fmt="${:.0f}", fontsize=11, fontweight="bold")
plt.legend(title="City", ncols=2, bbox_to_anchor=(1,1))
savefig_tight("eda_02_avg_price_room_city"); plt.show()

# 3.3 Price histogram (log) + top axis in USD
plt.figure(figsize=(11,6))
ax = sns.histplot(airbnb["log_price"], bins=60, kde=True, color="#4C78A8")
plt.axvline(airbnb["log_price"].mean(), ls="--", color="crimson", label="Mean(log price)")
sec = ax.secondary_xaxis("top", functions=(np.exp, np.log))
sec.set_xlabel("Price (USD)")
sec.xaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0,), numticks=7))
sec.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v,pos: f"${int(v):,}"))
plt.title("Figure 3. Histogram of log(price USD) with USD scale on top")
plt.xlabel("log(Price USD)"); plt.ylabel("Count")
plt.legend(); savefig_tight("eda_03_hist_logprice"); plt.show()

# 3.4 Room-type share (%) per city 
#     Robust via crosstab; no reset_index collision.
share_wide = pd.crosstab(airbnb["city"], airbnb["room_type"], normalize="index") * 100
# Make sure consistent column order across datasets
room_order = ["Entire home/apt","Hotel room","Private room","Shared room"]
share_wide = share_wide.reindex(columns=[c for c in room_order if c in share_wide.columns]).fillna(0)

plt.figure(figsize=(12,6.2))
bottom = np.zeros(len(share_wide))
for rt in share_wide.columns:
    vals = share_wide[rt].values
    bars = plt.bar(share_wide.index, vals, bottom=bottom, label=rt)
    # annotate >= 4%
    for b, v in zip(bars, vals):
        if v >= 4:
            plt.text(b.get_x()+b.get_width()/2, b.get_y()+b.get_height()/2,
                     f"{v:.0f}%", ha="center", va="center", color="white",
                     fontsize=10, fontweight="bold")
    bottom += vals

plt.title("Figure 4. Room-Type Composition by City (%)")
plt.ylabel("Share (%)"); plt.xlabel("")
plt.legend(title="Room Type", bbox_to_anchor=(1,1))
savefig_tight("eda_04_roomtype_share_city"); plt.show()

# 3.5 Correlation heatmap (selected)
num_cols = ["price_usd","log_price","minimum_nights","availability_365",
            "number_of_reviews","reviews_per_month",
            "calculated_host_listings_count","host_professional"]
num_cols = [c for c in num_cols if c in airbnb.columns]
corr = airbnb[num_cols].corr()
plt.figure(figsize=(9.8,8.2))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", square=True, cbar_kws={"shrink":0.8})
plt.title("Figure 5. Correlation Matrix (key variables)")
plt.xticks(rotation=45, ha="right")
savefig_tight("eda_05_corr"); plt.show()

# ---------- 4) Price vs features (LOWESS overlay, per city color) ----------
def scatter_lowess(feature, xmax=None):
    data = airbnb[(airbnb["price_usd"]>0) & (~airbnb[feature].isna())]
    plt.figure(figsize=(12,6))
    sns.scatterplot(data=data, x=feature, y="price_usd", hue="city", alpha=0.25, s=20)
    # LOWESS on raw (not log) for clarity per city
    for c in data["city"].unique():
        d = data[data["city"]==c].sort_values(feature)
        if len(d)>=25:
            low = sm.nonparametric.lowess(d["price_usd"], d[feature], frac=0.2)
            plt.plot(low[:,0], low[:,1], lw=2.5, label=f"{c} (smooth)")
    if xmax: plt.xlim(0,xmax)
    plt.yscale("log")
    plt.title(f"Figure 6. Price vs {feature.replace('_',' ').title()} (log-price axis)")
    plt.ylabel("Price (USD)"); plt.xlabel(feature.replace("_"," ").title())
    plt.legend(ncol=2, bbox_to_anchor=(1,1))
    savefig_tight(f"eda_06_price_vs_{feature}"); plt.show()

for f, xm in [("availability_365", 365), ("number_of_reviews", None), ("minimum_nights", 30)]:
    if f in airbnb.columns: scatter_lowess(f, xm)

# =========================
# PRICE vs OTHER VARIABLES
# =========================

# Use whichever combined DF you have
df = airbnb if 'airbnb' in globals() else airbnb_clean
assert {'city','price'}.issubset(df.columns), "Make sure prices are already converted to USD!"

# Clean helper: keep sane ranges for plotting (clip extreme tails for visibility)
def _clip_for_plot(s, lo=0.005, hi=0.995):
    s = pd.to_numeric(s, errors='coerce')
    return s.clip(lower=s.quantile(lo), upper=s.quantile(hi))

# LOWESS smoother (x,y -> yhat), with automatic fraction by sample size
def _lowess(x, y):
    x = pd.to_numeric(x, errors='coerce')
    y = pd.to_numeric(y, errors='coerce')
    ok = x.notna() & y.notna()
    x, y = x[ok], y[ok]
    if len(x) < 50:
        return x, y, None
    frac = 0.25 if len(x) > 5000 else 0.35
    smth = sm.nonparametric.lowess(y, x, frac=frac, return_sorted=True)
    return x, y, smth

# Choose features to compare with price (only those present)
cand = [
    'minimum_nights',
    'availability_365',
    'number_of_reviews',
    'reviews_per_month',
    'calculated_host_listings_count'
]
features_to_plot = [c for c in cand if c in df.columns]

# A) GLOBAL scatter + LOWESS (y on log scale for clarity)
Path("outputs/figs").mkdir(parents=True, exist_ok=True)
n = len(features_to_plot)
cols = 2
rows = int(np.ceil(n/cols))

plt.figure(figsize=(12, 5.2*rows))
for i, col in enumerate(features_to_plot, 1):
    ax = plt.subplot(rows, cols, i)

    # subsample for overplotting speed but keep structure
    tmp = df[[col, 'price']].dropna().copy()
    if len(tmp) > 60000:
        tmp = tmp.sample(60000, random_state=42)

    # clip extremes for visibility
    x = _clip_for_plot(tmp[col])
    y = _clip_for_plot(tmp['price'])

    # scatter
    sns.scatterplot(x=x, y=y, s=10, alpha=0.25, color="#4C78A8", ax=ax, edgecolor=None)

    # LOWESS on log(y) vs log/linear x depending on spread
    use_logx = (x.max() > 0) and ((x.max() / max(x.min(), 1e-8)) > 100)
    x_for_smooth = np.log(x) if use_logx else x
    y_for_smooth = np.log(y)

    _, _, smth = _lowess(x_for_smooth, y_for_smooth)
    if smth is not None:
        xs = smth[:,0]; ys = smth[:,1]
        if use_logx: xs = np.exp(xs)
        ax.plot(xs, np.exp(ys), color="#1F77B4", linewidth=2.5, label="LOWESS")

    # axes styles
    if use_logx:
        ax.set_xscale('log')
        ax.set_xlabel(col.replace('_',' ').title() + " (log scale)")
    else:
        ax.set_xlabel(col.replace('_',' ').title())

    ax.set_yscale('log')
    ax.set_ylabel("Price (USD, log scale)")
    ax.set_title(f"Price vs {col.replace('_',' ').title()} — Global", fontsize=12, weight="bold")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="best")

plt.tight_layout()
plt.savefig("outputs/figs/eda_price_vs_features_global.png", dpi=300, bbox_inches="tight")
plt.show()

# B) BY-CITY panels: one fig per feature (scatter + per-city LOWESS)
palette = sns.color_palette("Set2", n_colors=df['city'].nunique() if 'city' in df.columns else 6)
for col in features_to_plot:
    plt.figure(figsize=(12,7))

    # draw light scatter points colored by city
    tmp = df[['city', col, 'price']].dropna().copy()
    if len(tmp) > 80000:
        tmp = tmp.sample(80000, random_state=42)

    use_logx = (tmp[col].max() > 0) and ((tmp[col].max() / max(tmp[col].min(), 1e-8)) > 100)

    sns.scatterplot(
        data=tmp, x=col, y='price', hue='city', palette=palette,
        alpha=0.18, s=18, edgecolor=None
    )

    # overlay LOWESS curve per city
    for j, city in enumerate(sorted(tmp['city'].unique())):
        sub = tmp[tmp['city'] == city]
        x = pd.to_numeric(sub[col], errors='coerce')
        y = pd.to_numeric(sub['price'], errors='coerce')
        ok = x.notna() & y.notna()
        x, y = x[ok], y[ok]
        if len(x) < 80:
            continue
        x_clip = _clip_for_plot(x)
        y_clip = _clip_for_plot(y)

        x_sm = np.log(x_clip) if use_logx else x_clip
        y_sm = np.log(y_clip)
        _, _, smth = _lowess(x_sm, y_sm)
        if smth is not None:
            xs = smth[:,0]; ys = smth[:,1]
            if use_logx: xs = np.exp(xs)
            plt.plot(xs, np.exp(ys), linewidth=2.3, label=f"{city} (LOWESS)", color=palette[j])

    if use_logx:
        plt.xscale('log')
        plt.xlabel(col.replace('_',' ').title() + " (log scale)")
    else:
        plt.xlabel(col.replace('_',' ').title())

    plt.yscale('log')
    plt.ylabel("Price (USD, log scale)")
    plt.title(f"Price vs {col.replace('_',' ').title()} — by City", fontsize=14, weight="bold")
    plt.grid(True, ls="--", alpha=0.35)
    plt.legend(title="City", ncols=2, frameon=True)
    plt.tight_layout()
    plt.savefig(f"outputs/figs/eda_price_vs_{col}_by_city.png", dpi=300, bbox_inches="tight")
    plt.show()

# C) Room type vs price (box+swarm), per city
if 'room_type' in df.columns:
    plt.figure(figsize=(12,7))
    sns.boxplot(data=df, x='room_type', y='price', hue='city',
                showfliers=False, palette="Set2")
    sns.stripplot(data=df.sample(min(8000, len(df))), x='room_type', y='price',
                  hue='city', dodge=True, alpha=0.12, color='k', marker='.', size=3)
    plt.yscale('log')
    plt.ylabel("Price (USD, log scale)")
    plt.xlabel("Room Type")
    plt.title("Price by Room Type and City", fontsize=14, weight="bold")
    plt.legend(title="City", bbox_to_anchor=(1.02,1), loc="upper left")
    plt.tight_layout()
    plt.savefig("outputs/figs/eda_price_by_room_type_city.png", dpi=300, bbox_inches="tight")
    plt.show()

# ---------- 5) Random Forest (global + city-wise) ----------
rf_features = ["minimum_nights","availability_365","number_of_reviews",
               "reviews_per_month","calculated_host_listings_count"]
rf_features += [c for c in airbnb.columns if c.startswith("room_type_")]
rf_features = [c for c in rf_features if c in airbnb.columns]

def rf_block(df, tag):
    X = df[rf_features].fillna(0).astype(float)
    y = df["log_price"].astype(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)
    rf.fit(Xtr, ytr)
    yp = rf.predict(Xte)
    r2 = r2_score(yte, yp); rmse = mean_squared_error(yte, yp, squared=False)
    print(f"[RF {tag}] R^2={r2:.3f} | RMSE={rmse:.3f}")
    # Feature importance
    imp = pd.Series(rf.feature_importances_, index=rf_features).sort_values()
    plt.figure(figsize=(9.8,6.5))
    ax = sns.barplot(x=imp.values*100, y=imp.index, color="#4C78A8")
    plt.xlabel("Importance (%)"); plt.title(f"Figure RF-1. Feature Importance — {tag}")
    annotate_hbars(ax, fmt="{:.1f}%", fontsize=11, fontweight="bold")
    savefig_tight(f"rf_{tag}_importance"); plt.show()
    # Residuals
    resid = yte - yp
    plt.figure(figsize=(11,5.8))
    plt.subplot(1,2,1)
    sns.scatterplot(x=yp, y=resid, s=15, alpha=0.5)
    plt.axhline(0, ls="--", color="grey"); plt.xlabel("Fitted (RF)"); plt.ylabel("Residual")
    plt.title(f"RF Residuals vs Fitted — {tag}")
    plt.subplot(1,2,2)
    sns.histplot(resid, bins=50, kde=True)
    plt.title("Residual distribution"); plt.xlabel("Residual")
    savefig_tight(f"rf_{tag}_residuals"); plt.show()
    return r2, rmse

# Global
rf_block(airbnb.dropna(subset=["log_price"]), "Global")
# City-wise
rf_scores = {}
for c in sorted(airbnb["city"].unique()):
    r2, rmse = rf_block(airbnb[airbnb["city"]==c].dropna(subset=["log_price"]), c)
    rf_scores[c] = r2
plt.figure(figsize=(9,5))
ax = sns.barplot(x=list(rf_scores.keys()), y=list(rf_scores.values()), color="#72B7B2")
plt.ylim(0,1); plt.title("Figure RF-2. R² by City (Random Forest)")
annotate_bars(ax, fmt="{:.2f}", fontsize=11, fontweight="bold")
savefig_tight("rf_r2_by_city"); plt.show()

# ---------- 6) OLS (global + city), diagnostics, coef & standardized coef ----------
ols_feats = ["availability_365","number_of_reviews","minimum_nights",
             "reviews_per_month","calculated_host_listings_count",
             "room_type_Hotel room","room_type_Private room","room_type_Shared room"]
ols_feats = [f for f in ols_feats if f in airbnb.columns]

def ols_fit_plot(df, tag):
    d = df.dropna(subset=ols_feats+["log_price"]).copy()
    for c in ols_feats:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    X = sm.add_constant(d[ols_feats].astype(float))
    y = d["log_price"].astype(float)
    m = sm.OLS(y, X).fit()
    print(f"\n[OLS {tag}] R^2={m.rsquared:.3f} | Adj R^2={m.rsquared_adj:.3f} | N={len(d):,}")
    # Coef with CI
    cd = pd.DataFrame({"coef":m.params, "lo":m.conf_int()[0], "hi":m.conf_int()[1]})
    cd = cd.drop(index="const").sort_values("coef")
    plt.figure(figsize=(10,6.8))
    ax = plt.barh(cd.index, cd["coef"], xerr=[cd["coef"]-cd["lo"], cd["hi"]-cd["coef"]],
                  color="#4C78A8", capsize=4)
    plt.axvline(0, ls="--", color="grey")
    plt.title(f"Figure OLS-1. Coefficients (95% CI) — {tag}")
    savefig_tight(f"ols_{tag}_coef_ci"); plt.show()
    # Standardized importance: β * std(X)
    X_std = (d[ols_feats]-d[ols_feats].mean())/d[ols_feats].std(ddof=0)
    std_imp = (m.params[ols_feats] * X_std.std(ddof=0)).sort_values()
    plt.figure(figsize=(10,6.5))
    ax = sns.barplot(x=std_imp.values, y=std_imp.index, color="#72B7B2")
    plt.axvline(0, ls="--", color="grey")
    plt.title(f"Figure OLS-2. Standardized Coefficients — {tag}")
    annotate_hbars(ax, fmt="{:+.2f}", fontsize=11, fontweight="bold")
    savefig_tight(f"ols_{tag}_std_importance"); plt.show()
    # Residual diagnostics
    fitted = m.fittedvalues; resid = m.resid
    plt.figure(figsize=(11.5,6))
    plt.subplot(1,2,1)
    sns.scatterplot(x=fitted, y=resid, s=15, alpha=0.5)
    plt.axhline(0, ls="--", color="grey"); plt.xlabel("Fitted"); plt.ylabel("Residual")
    plt.title(f"OLS Residuals vs Fitted — {tag}")
    plt.subplot(1,2,2)
    sm.qqplot(resid, line="45", fit=True, ax=plt.gca())
    plt.title("Normal Q–Q")
    savefig_tight(f"ols_{tag}_diagnostics"); plt.show()
    return m

# Global OLS
m_global = ols_fit_plot(airbnb, "Global")

# City-wise OLS + compare R²
ols_r2 = {}
for c in sorted(airbnb["city"].unique()):
    m = ols_fit_plot(airbnb[airbnb["city"]==c], c)
    ols_r2[c] = m.rsquared

plt.figure(figsize=(9,5))
ax = sns.barplot(x=list(ols_r2.keys()), y=list(ols_r2.values()), color="#E45756")
plt.ylim(0,1); plt.title("Figure OLS-3. R² by City (OLS)")
annotate_bars(ax, fmt="{:.2f}", fontsize=11, fontweight="bold")
savefig_tight("ols_r2_by_city"); plt.show()

# Multicollinearity (global)
y_vif, X_vif = dmatrices("log_price ~ " + " + ".join(ols_feats), data=airbnb, return_type="dataframe")
vif_tab = pd.DataFrame({
    "Feature": X_vif.columns,
    "VIF": [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])]
})
print("\nVIF (global OLS):\n", vif_tab.round(2))

# ---------- 7) MGWR HOOK  ----------
# ===================== GLOBAL MGWR (FAST) =====================
# pip install mgwr pyproj

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from mgwr.sel_bw import Sel_BW
from mgwr.gwr import MGWR
from pyproj import Transformer

# ---------- CONFIG (tweak these for speed vs. quality) ----------
ROWS_PER_CITY   = 500      # ↑ for better accuracy, ↓ for more speed (e.g., 300–800)
KERNEL          = "bisquare"
PREDICTORS      = ["availability_365", "number_of_reviews", "minimum_nights"]  # keep 2–4 to stay fast
USE_ROOM_DUMMY  = True     # include one room_type dummy if available & not degenerate

CITIES = {
    "London":   r"C:/Users/deepi/Downloads/london listings.csv",
    "New York": r"C:/Users/deepi/Downloads/Newyork Listings.csv",
    "Toronto":  r"C:/Users/deepi/Downloads/Toronto Listings.csv",
    "Sydney":   r"C:/Users/deepi/Downloads/sydney listings.csv",
    "Paris":    r"C:/Users/deepi/Downloads/Paris Listings.csv",
}
USD_RATE = {"London":1.28, "New York":1.00, "Toronto":0.73, "Sydney":0.66, "Paris":1.09}

OUT_DIR = Path("mgwr_output/Global_FAST_MGWR")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Helpers ----------
def load_city_usd(city, path):
    df = pd.read_csv(path)
    df["city"] = city
    # price → numeric
    if not np.issubdtype(df["price"].dtype, np.number):
        df["price"] = pd.to_numeric(df["price"].astype(str).str.replace(r"[\$,£€]", "", regex=True),
                                    errors="coerce")
    df = df.dropna(subset=["price","latitude","longitude"]).copy()
    df = df[df["price"] > 0].copy()
    # convert → USD, clip 99th pct, log
    df["price"] = df["price"] * USD_RATE[city]
    df = df[df["price"] <= df["price"].quantile(0.99)].copy()
    df["log_price"] = np.log(df["price"])
    return df

def add_one_room_dummy(df):
    if "room_type" not in df.columns:
        return df, None
    d = pd.get_dummies(df["room_type"], prefix="room_type", drop_first=True)
    if d.empty:
        return df, None
    df = pd.concat([df, d], axis=1)
    # prefer Private or Hotel; otherwise first non-degenerate
    candidates = [c for c in d.columns if "Private" in c] or [c for c in d.columns if "Hotel" in c] or list(d.columns)
    for c in candidates:
        s = pd.to_numeric(df[c], errors="coerce").fillna(0)
        if 0.05 < s.mean() < 0.95:  # not all-0 / all-1
            return df, c
    return df, None

def project_city_to_utm(sub):
    """Project lon/lat for ONE city subset to UTM meters; return coords Nx2."""
    lon_m, lat_m = sub["longitude"].mean(), sub["latitude"].mean()
    zone = int(np.floor((lon_m + 180)/6) + 1)
    epsg_utm = (32700 if lat_m < 0 else 32600) + zone
    tr = Transformer.from_crs("epsg:4326", f"epsg:{epsg_utm}", always_xy=True)
    x, y = tr.transform(sub["longitude"].values, sub["latitude"].values)
    return np.column_stack([x, y])

# ---------- 1) Load all cities → USD, sample for speed ----------
frames = []
for city, path in CITIES.items():
    dfc = load_city_usd(city, path)
    if len(dfc) > ROWS_PER_CITY:
        dfc = dfc.sample(ROWS_PER_CITY, random_state=42).copy()
    frames.append(dfc)
data = pd.concat(frames, ignore_index=True)

# ---------- 2) Assemble predictors (limit count to keep MGWR fast) ----------
keep_cols = ["city", "latitude", "longitude", "log_price"]
num_cols = [c for c in PREDICTORS if c in data.columns]
if USE_ROOM_DUMMY:
    data, room_dummy = add_one_room_dummy(data)
else:
    room_dummy = None
if room_dummy:
    keep_cols += num_cols + [room_dummy]
else:
    keep_cols += num_cols

df = data[keep_cols].dropna().copy()

# ---------- 3) Build X (standardize numeric) ----------
scaler = StandardScaler()
X_num = scaler.fit_transform(df[num_cols].astype(float).values)
X_parts = [X_num]; names = num_cols[:]
if room_dummy:
    v = (pd.to_numeric(df[room_dummy], errors="coerce").fillna(0).values > 0).astype(float).reshape(-1,1)
    # ensure not degenerate in stacked sample
    if 0 < v.sum() < len(v):
        X_parts.append(v); names.append(room_dummy)
X = np.hstack(X_parts)
y = df["log_price"].values.reshape(-1,1)

# ---------- 4) GLOBAL coordinates with big offsets (prevents cross-city kernels) ----------
# Project per city to its local UTM, then offset x by a huge constant per city.
BIG_OFFSET = 5e7  # ~50,000 km
coords_list = []
for i, city in enumerate(CITIES.keys()):
    sub = df[df["city"] == city]
    if sub.empty: 
        continue
    cxy = project_city_to_utm(sub)
    cxy[:,0] += i * BIG_OFFSET
    coords_list.append(cxy)
coords = np.vstack(coords_list)

# ---------- 5) MGWR bandwidth selection (fast-safe settings) ----------
k = X.shape[1]
# enforce a healthy min neighbor count to avoid singular locals and speed search up
min_nei = max(60, 3*(k+1))
selector = Sel_BW(coords, y, X, multi=True, spherical=False)
selector.search(multi_bw_min=[min_nei])  # ← strong floor reduces the search space/time

# ---------- 6) Fit MGWR (multi-bandwidth) ----------
mgwr = MGWR(coords=coords, y=y, X=X,
            selector=selector, fixed=False, kernel=KERNEL, constant=True)
res = mgwr.fit()

# ---------- 7) Save summary & light outputs ----------
summary_txt = getattr(res, "summary", lambda: str(res))()
(OUT_DIR/"global_mgwr_summary.txt").write_text(str(summary_txt), encoding="utf-8")

def _get(attr, default=np.nan):
    return float(getattr(res, attr)) if hasattr(res, attr) else default

pd.DataFrame([{
    "N": len(df), "K": k,
    "R2": _get("R2"), "Adj_R2": _get("adj_R2"),
    "AIC": _get("AIC"), "BIC": _get("BIC"),
}]).to_csv(OUT_DIR/"global_mgwr_metrics.csv", index=False)

# also save local parameters (so you can plot later without re-fitting)
betas = pd.DataFrame(res.params, columns=["Intercept"] + names)
betas["city"] = df["city"].to_numpy()
betas.to_csv(OUT_DIR/"global_mgwr_local_betas.csv", index=False)

print("\n=== GLOBAL MGWR (FAST) DONE ===")
print("Rows per city (sampled):", ROWS_PER_CITY)
print("Predictors:", names)
print("Saved:", (OUT_DIR/"global_mgwr_summary.txt").resolve())
print("Saved:", (OUT_DIR/"global_mgwr_metrics.csv").resolve())
print("Saved:", (OUT_DIR/"global_mgwr_local_betas.csv").resolve())

# ========================= LONDON — MGWR (FAST, CLEAN) =========================

# --------------- CONFIG ----------------
LONDON_PATH = r"C:/Users/deepi/Downloads/london listings.csv"
GBP_TO_USD  = 1.28            # convert BEFORE any modeling
MAX_N       = 2000            # sample for speed (raise if you want)
KERNEL      = "bisquare"      # "bisquare" | "gaussian"
NUM_PREDICTORS = ["availability_365","number_of_reviews","reviews_per_month","minimum_nights"]
USE_ROOM_DUMMY  = True

OUT_DIR = Path("mgwr_output/London")
FIG_DIR = OUT_DIR / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 500,
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})

# --------------- HELPERS ----------------
def load_london_usd(path):
    df = pd.read_csv(path)
    # price -> numeric
    if not np.issubdtype(df["price"].dtype, np.number):
        df["price"] = pd.to_numeric(df["price"].astype(str).str.replace(r"[\$,£€]", "", regex=True),
                                    errors="coerce")
    df = df.dropna(subset=["price","latitude","longitude"]).copy()
    df = df[df["price"] > 0].copy()
    # GBP -> USD
    df["price"] = df["price"] * GBP_TO_USD
    # tame outliers (99th)
    df = df[df["price"] <= df["price"].quantile(0.99)].copy()
    df["log_price"] = np.log(df["price"])

    # room dummies
    if "room_type" in df.columns:
        d = pd.get_dummies(df["room_type"], prefix="room_type", drop_first=True)
        df = pd.concat([df, d], axis=1)

    return df

def choose_one_room_dummy(df):
    if not USE_ROOM_DUMMY: return None
    candidates = [c for c in df.columns if c.lower().startswith("room_type_")]
    if not candidates: return None
    # Prefer Private / Hotel, else first with 5–95% prevalence
    pref = [c for c in candidates if "Private" in c] or [c for c in candidates if "Hotel" in c] or candidates
    for c in pref:
        s = pd.to_numeric(df[c], errors="coerce").fillna(0)
        p = s.mean()
        if 0.05 < p < 0.95:
            return c
    return None

def project_to_utm(df):
    """Project lon/lat to local UTM meters for London."""
    lon_m, lat_m = df["longitude"].mean(), df["latitude"].mean()
    zone = int(np.floor((lon_m + 180)/6) + 1)
    epsg_utm = (32700 if lat_m < 0 else 32600) + zone
    tr = Transformer.from_crs("epsg:4326", f"epsg:{epsg_utm}", always_xy=True)
    x, y = tr.transform(df["longitude"].values, df["latitude"].values)
    return np.column_stack([x, y]), tr

def savefig(fig, name):
    p = FIG_DIR / f"{name}.png"
    fig.savefig(p, bbox_inches="tight")
    print("Saved figure:", p)

# --------------- LOAD & PREP ----------------
df = load_london_usd(LONDON_PATH)

# keep only rows with all required numeric predictors present
num_cols = [c for c in NUM_PREDICTORS if c in df.columns]
for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

room_dummy = choose_one_room_dummy(df)
keep = ["log_price","latitude","longitude"] + num_cols + ([room_dummy] if room_dummy else [])
df = df.dropna(subset=keep).copy()

# sample for speed
if len(df) > MAX_N:
    df = df.sample(MAX_N, random_state=42).copy()

# jitter exact dup coords to avoid singular locals
dups = df.duplicated(subset=["longitude","latitude"])
if dups.any():
    idx = df.index[dups]
    df.loc[idx,"longitude"] += np.random.normal(0, 1e-4, len(idx))
    df.loc[idx,"latitude"]  += np.random.normal(0, 1e-4, len(idx))

# --------------- DESIGN MATRIX ----------------
y = df["log_price"].values.reshape(-1,1)

scaler = StandardScaler()
X_num = scaler.fit_transform(df[num_cols].astype(float).values) if num_cols else np.empty((len(df),0))
names = num_cols[:]
parts = [X_num]

if room_dummy:
    v = (pd.to_numeric(df[room_dummy], errors="coerce").fillna(0).values > 0).astype(float).reshape(-1,1)
    if 0 < v.sum() < len(v):
        parts.append(v); names.append(room_dummy)

X = np.hstack(parts)
k = X.shape[1]
if k == 0:
    raise ValueError("No predictors available after cleaning.")

coords, transformer = project_to_utm(df)

# --------------- BANDWIDTH & FIT (FAST/SAFE) ----------------
min_nei = max(60, 3*(k+1))   # safer floor; also speeds up search
selector = Sel_BW(coords, y, X, multi=True, spherical=False)
selector.search(multi_bw_min=[min_nei])     # reduce search space/time

mgwr = MGWR(coords=coords, y=y, X=X,
            selector=selector, fixed=False, kernel=KERNEL, constant=True)
res = mgwr.fit()

# --------------- SAVE SUMMARY & METRICS ----------------
summary_txt = getattr(res, "summary", lambda: str(res))()
(OUT_DIR / "london_mgwr_summary.txt").write_text(str(summary_txt), encoding="utf-8")

def _flt(a, d=np.nan):
    try:
        return float(a)
    except Exception:
        return d

pd.DataFrame([{
    "City": "London",
    "N": len(df),
    "K": k,
    "R2": _flt(getattr(res, "R2", np.nan)),
    "Adj_R2": _flt(getattr(res, "adj_R2", np.nan)),
    "AIC": _flt(getattr(res, "AIC", np.nan)),
    "BIC": _flt(getattr(res, "BIC", np.nan))
}]).to_csv(OUT_DIR / "london_mgwr_metrics.csv", index=False)

# --------------- LOCAL COEFFICIENTS TABLE ----------------
betas = pd.DataFrame(res.params, columns=["Intercept"] + names)
# back-transform to lon/lat for mapping
lon_back, lat_back = transformer.transform(coords[:,0], coords[:,1], direction="INVERSE")
betas["longitude"] = lon_back
betas["latitude"]  = lat_back
betas.to_csv(OUT_DIR / "london_mgwr_local_betas.csv", index=False)

print("\n=== LONDON MGWR DONE ===")
print("Predictors used:", names)
print("Rows used:", len(df))
print("Outputs saved in:", OUT_DIR.resolve())

# ===================== PLOTS (NUMBERED, HI-DPI, CLEAR) =======================
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm

# Figure MGWR-LON-1: Observed vs Fitted
fig1, ax1 = plt.subplots(figsize=(6.8, 6.0))
obs = y.ravel()
fit = res.predy.ravel()
sns.scatterplot(x=obs, y=fit, s=20, alpha=0.5, edgecolor=None, ax=ax1)
lims = [min(obs.min(), fit.min()), max(obs.max(), fit.max())]
ax1.plot(lims, lims, ls="--")
ax1.set_xlim(lims); ax1.set_ylim(lims)
ax1.set_xlabel("Observed log(Price USD)")
ax1.set_ylabel("Fitted log(Price USD)")
ax1.set_title("Figure MGWR-LON-1: Observed vs Fitted (London)")
ax1.grid(alpha=0.2, linestyle="--")
savefig(fig1, "MGWR-LON-1_obs_vs_fitted")
plt.show()

# Figure MGWR-LON-2: Residual Histogram
resid = (obs - fit)
fig2, ax2 = plt.subplots(figsize=(6.8, 5.0))
sns.histplot(resid, bins=50, kde=True, ax=ax2)
ax2.set_xlabel("Residual (log price)")
ax2.set_ylabel("Count")
ax2.set_title("Figure MGWR-LON-2: Residual Distribution (London)")
ax2.grid(alpha=0.2, linestyle="--")
savefig(fig2, "MGWR-LON-2_residual_hist")
plt.show()

# Figure MGWR-LON-3/4: Local coefficient maps (first two predictors if available)
def diverging_limits(vals, pct=1.0):
    lo = np.nanpercentile(vals, pct)
    hi = np.nanpercentile(vals, 100-pct)
    m = max(abs(lo), abs(hi))
    return (-m if m>0 else -0.01, m if m>0 else 0.01)

for i, var in enumerate(names[:2], start=3):
    vals = betas[var].values
    vmin, vmax = diverging_limits(vals, pct=1.0)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=vmin, vmax=vmax)
    fig, ax = plt.subplots(figsize=(9.0, 7.6))
    sc = ax.scatter(betas["longitude"], betas["latitude"], c=vals, s=18,
                    cmap="coolwarm", norm=norm, alpha=0.95, linewidths=0)
    cb = plt.colorbar(sc, ax=ax); cb.set_label(f"Local coefficient: {var}")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title(f"Figure MGWR-LON-{i}: Local Coefficient Map — {var}")
    ax.grid(alpha=0.15, linestyle="--")
    savefig(fig, f"MGWR-LON-{i}_coef_map_{var.replace(' ', '_')}")
    plt.show()

# Figure MGWR-LON-5: Standardized Residual Map
resid_std = (resid - resid.mean())/(resid.std(ddof=1)+1e-12)
q = np.nanpercentile(np.abs(resid_std), 99)
vmax = max(2.5, q)
norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
fig5, ax5 = plt.subplots(figsize=(9.0, 7.6))
sc = ax5.scatter(betas["longitude"], betas["latitude"], c=resid_std, s=18,
                 cmap="coolwarm", norm=norm, alpha=0.95, linewidths=0)
plt.colorbar(sc, ax=ax5, label="Standardized residual")
ax5.set_xlabel("Longitude"); ax5.set_ylabel("Latitude")
ax5.set_title("Figure MGWR-LON-5: Standardized Residuals Map")
ax5.grid(alpha=0.15, linestyle="--")
savefig(fig5, "MGWR-LON-5_residual_map")
plt.show()

# Figure MGWR-LON-6: Distribution of Local Coefficients (box + jitter)
melt = betas[names].melt(var_name="Variable", value_name="Local coefficient")
fig6, ax6 = plt.subplots(figsize=(8.8, 5.4))
sns.boxplot(data=melt, x="Variable", y="Local coefficient", whis=(5,95), ax=ax6)
sns.stripplot(data=melt, x="Variable", y="Local coefficient", size=2.0, alpha=0.25, color="gray", ax=ax6)
ax6.set_title("Figure MGWR-LON-6: Distribution of Local Coefficients")
ax6.set_xlabel(""); ax6.tick_params(axis='x', rotation=20)
ax6.grid(axis="y", alpha=0.2, linestyle="--")
savefig(fig6, "MGWR-LON-6_coef_distributions")
plt.show()

# Figure MGWR-LON-7: Bandwidths bar chart (annotated)
# Try to fetch per-variable bandwidths; fall back to res.scale if available
bws = getattr(res, "scale", None)
if bws is not None:
    bws = np.array(bws).ravel()  # includes Intercept first
    labels = ["Intercept"] + names
    if len(bws) == len(labels):
        fig7, ax7 = plt.subplots(figsize=(9.2, 4.6))
        idx = np.arange(len(labels))
        bars = ax7.bar(idx, bws)
        ax7.set_xticks(idx); ax7.set_xticklabels(labels, rotation=20, ha="right")
        ax7.set_ylabel("Adaptive bandwidth (neighbours)\n(smaller ⇒ more local)")
        ax7.set_title("Figure MGWR-LON-7: Variable Bandwidths")
        # annotate with numbers
        for r, b in zip(idx, bars):
            ax7.text(r, b.get_height()+1, f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=10)
        ax7.margins(y=0.15)
        ax7.grid(axis="y", alpha=0.2, linestyle="--")
        savefig(fig7, "MGWR-LON-7_bandwidths")
        plt.show()
    else:
        print("[Note] Bandwidth vector length did not match variables; skipping bandwidth plot.")
else:
    print("[Note] No 'scale' (bandwidths) attribute on result; skipping bandwidth plot.")

# ========================= NEW YORK — MGWR (FAST, CLEAN) ======================

# --------------- CONFIG ----------------
NY_PATH     = r"C:/Users/deepi/Downloads/Newyork Listings.csv"  # EXACT path
USD_RATE    = 1.00           # already USD; keep here for consistency
MAX_N       = 2000           # sample for speed (raise if your PC allows)
KERNEL      = "bisquare"     # "bisquare" | "gaussian"
NUM_PREDICTORS = ["availability_365","number_of_reviews","reviews_per_month","minimum_nights"]
USE_ROOM_DUMMY  = True

OUT_DIR = Path("mgwr_output/New_York")
FIG_DIR = OUT_DIR / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 500,
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})

# --------------- HELPERS ----------------
def savefig(fig, name):
    p = FIG_DIR / f"{name}.png"
    fig.savefig(p, bbox_inches="tight")
    print("Saved figure:", p)

def load_ny_usd(path):
    df = pd.read_csv(path)
    # price -> numeric
    if not np.issubdtype(df["price"].dtype, np.number):
        df["price"] = pd.to_numeric(df["price"].astype(str).str.replace(r"[\$,£€]", "", regex=True),
                                    errors="coerce")
    df = df.dropna(subset=["price","latitude","longitude"]).copy()
    df = df[df["price"] > 0].copy()
    # USD (kept for symmetry)
    df["price"] = df["price"] * USD_RATE
    # tame outliers (99th)
    df = df[df["price"] <= df["price"].quantile(0.99)].copy()
    df["log_price"] = np.log(df["price"])

    # room dummies
    if "room_type" in df.columns:
        d = pd.get_dummies(df["room_type"], prefix="room_type", drop_first=True)
        df = pd.concat([df, d], axis=1)
    return df

def choose_one_room_dummy(df):
    if not USE_ROOM_DUMMY: return None
    candidates = [c for c in df.columns if c.lower().startswith("room_type_")]
    if not candidates: return None
    # Prefer Private / Hotel, else first with 5–95% prevalence
    pref = [c for c in candidates if "Private" in c] or [c for c in candidates if "Hotel" in c] or candidates
    for c in pref:
        s = pd.to_numeric(df[c], errors="coerce").fillna(0)
        p = s.mean()
        if 0.05 < p < 0.95:
            return c
    return None

def project_to_utm(df):
    """Project lon/lat to local UTM meters for New York area."""
    lon_m, lat_m = df["longitude"].mean(), df["latitude"].mean()
    zone = int(np.floor((lon_m + 180)/6) + 1)
    epsg_utm = (32700 if lat_m < 0 else 32600) + zone
    tr = Transformer.from_crs("epsg:4326", f"epsg:{epsg_utm}", always_xy=True)
    x, y = tr.transform(df["longitude"].values, df["latitude"].values)
    return np.column_stack([x, y]), tr

def diverging_limits(vals, pct=1.0):
    lo = np.nanpercentile(vals, pct)
    hi = np.nanpercentile(vals, 100-pct)
    m = max(abs(lo), abs(hi))
    return (-m if m>0 else -0.01, m if m>0 else 0.01)

# --------------- LOAD & PREP ----------------
df = load_ny_usd(NY_PATH)

# keep only rows with all required numeric predictors present
num_cols = [c for c in NUM_PREDICTORS if c in df.columns]
for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

room_dummy = choose_one_room_dummy(df)
keep = ["log_price","latitude","longitude"] + num_cols + ([room_dummy] if room_dummy else [])
df = df.dropna(subset=keep).copy()

# sample for speed
if len(df) > MAX_N:
    df = df.sample(MAX_N, random_state=42).copy()

# jitter exact dup coords
dups = df.duplicated(subset=["longitude","latitude"])
if dups.any():
    idx = df.index[dups]
    df.loc[idx,"longitude"] += np.random.normal(0, 1e-4, len(idx))
    df.loc[idx,"latitude"]  += np.random.normal(0, 1e-4, len(idx))

# --------------- DESIGN MATRIX ----------------
y = df["log_price"].values.reshape(-1,1)

scaler = StandardScaler()
X_num = scaler.fit_transform(df[num_cols].astype(float).values) if num_cols else np.empty((len(df),0))
names = num_cols[:]
parts = [X_num]

if room_dummy:
    v = (pd.to_numeric(df[room_dummy], errors="coerce").fillna(0).values > 0).astype(float).reshape(-1,1)
    if 0 < v.sum() < len(v):
        parts.append(v); names.append(room_dummy)

X = np.hstack(parts)
k = X.shape[1]
if k == 0:
    raise ValueError("No predictors available after cleaning.")

coords, transformer = project_to_utm(df)

# --------------- BANDWIDTH & FIT (FAST/SAFE) ----------------
min_nei = max(60, 3*(k+1))   # safe floor; also speeds search
selector = Sel_BW(coords, y, X, multi=True, spherical=False)
selector.search(multi_bw_min=[min_nei])

mgwr = MGWR(coords=coords, y=y, X=X,
            selector=selector, fixed=False, kernel=KERNEL, constant=True)
res = mgwr.fit()

# --------------- SAVE SUMMARY & METRICS ----------------
summary_txt = getattr(res, "summary", lambda: str(res))()
(OUT_DIR / "ny_mgwr_summary.txt").write_text(str(summary_txt), encoding="utf-8")

def _flt(a, d=np.nan):
    try:
        return float(a)
    except Exception:
        return d

pd.DataFrame([{
    "City": "New York",
    "N": len(df),
    "K": k,
    "R2": _flt(getattr(res, "R2", np.nan)),
    "Adj_R2": _flt(getattr(res, "adj_R2", np.nan)),
    "AIC": _flt(getattr(res, "AIC", np.nan)),
    "BIC": _flt(getattr(res, "BIC", np.nan))
}]).to_csv(OUT_DIR / "ny_mgwr_metrics.csv", index=False)

# --------------- LOCAL COEFFICIENTS TABLE ----------------
betas = pd.DataFrame(res.params, columns=["Intercept"] + names)
# back-transform to lon/lat for mapping
lon_back, lat_back = transformer.transform(coords[:,0], coords[:,1], direction="INVERSE")
betas["longitude"] = lon_back
betas["latitude"]  = lat_back
betas.to_csv(OUT_DIR / "ny_mgwr_local_betas.csv", index=False)

print("\n=== NEW YORK MGWR DONE ===")
print("Predictors used:", names)
print("Rows used:", len(df))
print("Outputs saved in:", OUT_DIR.resolve())

# ===================== PLOTS (NUMBERED, HI-DPI, CLEAR) =======================
# Figure MGWR-NY-1: Observed vs Fitted
fig1, ax1 = plt.subplots(figsize=(6.8, 6.0))
obs = y.ravel()
fit = res.predy.ravel()
sns.scatterplot(x=obs, y=fit, s=20, alpha=0.5, edgecolor=None, ax=ax1)
lims = [min(obs.min(), fit.min()), max(obs.max(), fit.max())]
ax1.plot(lims, lims, ls="--")
ax1.set_xlim(lims); ax1.set_ylim(lims)
ax1.set_xlabel("Observed log(Price USD)")
ax1.set_ylabel("Fitted log(Price USD)")
ax1.set_title("Figure MGWR-NY-1: Observed vs Fitted (New York)")
ax1.grid(alpha=0.2, linestyle="--")
savefig(fig1, "MGWR-NY-1_obs_vs_fitted")
plt.show()

# Figure MGWR-NY-2: Residual Histogram
resid = (obs - fit)
fig2, ax2 = plt.subplots(figsize=(6.8, 5.0))
sns.histplot(resid, bins=50, kde=True, ax=ax2)
ax2.set_xlabel("Residual (log price)")
ax2.set_ylabel("Count")
ax2.set_title("Figure MGWR-NY-2: Residual Distribution (New York)")
ax2.grid(alpha=0.2, linestyle="--")
savefig(fig2, "MGWR-NY-2_residual_hist")
plt.show()

# Figure MGWR-NY-3/4: Local coefficient maps (first two predictors if available)
for i, var in enumerate(names[:2], start=3):
    vals = betas[var].values
    vmin, vmax = diverging_limits(vals, pct=1.0)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=vmin, vmax=vmax)
    fig, ax = plt.subplots(figsize=(9.0, 7.6))
    sc = ax.scatter(betas["longitude"], betas["latitude"], c=vals, s=18,
                    cmap="coolwarm", norm=norm, alpha=0.95, linewidths=0)
    cb = plt.colorbar(sc, ax=ax); cb.set_label(f"Local coefficient: {var}")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title(f"Figure MGWR-NY-{i}: Local Coefficient Map — {var}")
    ax.grid(alpha=0.15, linestyle="--")
    savefig(fig, f"MGWR-NY-{i}_coef_map_{var.replace(' ', '_')}")
    plt.show()

# Figure MGWR-NY-5: Standardized Residual Map
resid_std = (resid - resid.mean())/(resid.std(ddof=1)+1e-12)
q = np.nanpercentile(np.abs(resid_std), 99)
vmax = max(2.5, q)
norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
fig5, ax5 = plt.subplots(figsize=(9.0, 7.6))
sc = ax5.scatter(betas["longitude"], betas["latitude"], c=resid_std, s=18,
                 cmap="coolwarm", norm=norm, alpha=0.95, linewidths=0)
plt.colorbar(sc, ax=ax5, label="Standardized residual")
ax5.set_xlabel("Longitude"); ax5.set_ylabel("Latitude")
ax5.set_title("Figure MGWR-NY-5: Standardized Residuals Map")
ax5.grid(alpha=0.15, linestyle="--")
savefig(fig5, "MGWR-NY-5_residual_map")
plt.show()

# Figure MGWR-NY-6: Distribution of Local Coefficients (box + jitter)
melt = betas[names].melt(var_name="Variable", value_name="Local coefficient")
fig6, ax6 = plt.subplots(figsize=(8.8, 5.4))
sns.boxplot(data=melt, x="Variable", y="Local coefficient", whis=(5,95), ax=ax6)
sns.stripplot(data=melt, x="Variable", y="Local coefficient", size=2.0, alpha=0.25, color="gray", ax=ax6)
ax6.set_title("Figure MGWR-NY-6: Distribution of Local Coefficients")
ax6.set_xlabel(""); ax6.tick_params(axis='x', rotation=20)
ax6.grid(axis="y", alpha=0.2, linestyle="--")
savefig(fig6, "MGWR-NY-6_coef_distributions")
plt.show()

# Figure MGWR-NY-7: Bandwidths bar chart (annotated)
bws = getattr(res, "scale", None)
if bws is not None:
    bws = np.array(bws).ravel()
    labels = ["Intercept"] + names
    if len(bws) == len(labels):
        fig7, ax7 = plt.subplots(figsize=(9.2, 4.6))
        idx = np.arange(len(labels))
        bars = ax7.bar(idx, bws)
        ax7.set_xticks(idx); ax7.set_xticklabels(labels, rotation=20, ha="right")
        ax7.set_ylabel("Adaptive bandwidth (neighbours)\n(smaller ⇒ more local)")
        ax7.set_title("Figure MGWR-NY-7: Variable Bandwidths")
        # numeric labels
        for r, b in zip(idx, bars):
            ax7.text(r, b.get_height()+1, f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=10)
        ax7.margins(y=0.15)
        ax7.grid(axis="y", alpha=0.2, linestyle="--")
        savefig(fig7, "MGWR-NY-7_bandwidths")
        plt.show()
    else:
        print("[Note] Bandwidth vector length did not match variables; skipping bandwidth plot.")
else:
    print("[Note] No 'scale' (bandwidths) attribute on result; skipping bandwidth plot.")

# ========================= TORONTO — MGWR (FAST, CLEAN) ======================

# --------------- CONFIG ----------------
TOR_PATH    = r"C:/Users/deepi/Downloads/Toronto Listings.csv"  # EXACT path
CAD_TO_USD  = 0.73           # convert CAD → USD
MAX_N       = 2000           # sample for speed (raise if your PC allows)
KERNEL      = "bisquare"     # "bisquare" | "gaussian"
NUM_PREDICTORS = ["availability_365","number_of_reviews","reviews_per_month","minimum_nights"]
USE_ROOM_DUMMY  = True

OUT_DIR = Path("mgwr_output/Toronto")
FIG_DIR = OUT_DIR / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 500,
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})

# --------------- HELPERS ----------------
def savefig(fig, name):
    p = FIG_DIR / f"{name}.png"
    fig.savefig(p, bbox_inches="tight")
    print("Saved figure:", p)

def load_toronto_usd(path):
    df = pd.read_csv(path)
    # price -> numeric
    if not np.issubdtype(df["price"].dtype, np.number):
        df["price"] = pd.to_numeric(df["price"].astype(str).str.replace(r"[\$,£€]", "", regex=True),
                                    errors="coerce")
    df = df.dropna(subset=["price","latitude","longitude"]).copy()
    df = df[df["price"] > 0].copy()
    # CAD → USD conversion
    df["price"] = df["price"] * CAD_TO_USD
    # tame outliers (99th)
    df = df[df["price"] <= df["price"].quantile(0.99)].copy()
    df["log_price"] = np.log(df["price"])

    # room dummies
    if "room_type" in df.columns:
        d = pd.get_dummies(df["room_type"], prefix="room_type", drop_first=True)
        df = pd.concat([df, d], axis=1)
    return df

def choose_one_room_dummy(df):
    if not USE_ROOM_DUMMY: return None
    candidates = [c for c in df.columns if c.lower().startswith("room_type_")]
    if not candidates: return None
    # Prefer Private / Hotel, else first with 5–95% prevalence
    pref = [c for c in candidates if "Private" in c] or [c for c in candidates if "Hotel" in c] or candidates
    for c in pref:
        s = pd.to_numeric(df[c], errors="coerce").fillna(0)
        p = s.mean()
        if 0.05 < p < 0.95:
            return c
    return None

def project_to_utm(df):
    """Project lon/lat to local UTM meters for Toronto area."""
    lon_m, lat_m = df["longitude"].mean(), df["latitude"].mean()
    zone = int(np.floor((lon_m + 180)/6) + 1)
    epsg_utm = (32700 if lat_m < 0 else 32600) + zone
    tr = Transformer.from_crs("epsg:4326", f"epsg:{epsg_utm}", always_xy=True)
    x, y = tr.transform(df["longitude"].values, df["latitude"].values)
    return np.column_stack([x, y]), tr

def diverging_limits(vals, pct=1.0):
    lo = np.nanpercentile(vals, pct)
    hi = np.nanpercentile(vals, 100-pct)
    m = max(abs(lo), abs(hi))
    return (-m if m>0 else -0.01, m if m>0 else 0.01)

# --------------- LOAD & PREP ----------------
df = load_toronto_usd(TOR_PATH)

# keep only rows with all required numeric predictors present
num_cols = [c for c in NUM_PREDICTORS if c in df.columns]
for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

room_dummy = choose_one_room_dummy(df)
keep = ["log_price","latitude","longitude"] + num_cols + ([room_dummy] if room_dummy else [])
df = df.dropna(subset=keep).copy()

# sample for speed
if len(df) > MAX_N:
    df = df.sample(MAX_N, random_state=42).copy()

# jitter exact dup coords
dups = df.duplicated(subset=["longitude","latitude"])
if dups.any():
    idx = df.index[dups]
    df.loc[idx,"longitude"] += np.random.normal(0, 1e-4, len(idx))
    df.loc[idx,"latitude"]  += np.random.normal(0, 1e-4, len(idx))

# --------------- DESIGN MATRIX ----------------
y = df["log_price"].values.reshape(-1,1)

scaler = StandardScaler()
X_num = scaler.fit_transform(df[num_cols].astype(float).values) if num_cols else np.empty((len(df),0))
names = num_cols[:]
parts = [X_num]

if room_dummy:
    v = (pd.to_numeric(df[room_dummy], errors="coerce").fillna(0).values > 0).astype(float).reshape(-1,1)
    if 0 < v.sum() < len(v):
        parts.append(v); names.append(room_dummy)

X = np.hstack(parts)
k = X.shape[1]
if k == 0:
    raise ValueError("No predictors available after cleaning.")

coords, transformer = project_to_utm(df)

# --------------- BANDWIDTH & FIT (FAST/SAFE) ----------------
min_nei = max(60, 3*(k+1))   # safe floor; also speeds search
selector = Sel_BW(coords, y, X, multi=True, spherical=False)
selector.search(multi_bw_min=[min_nei])

mgwr = MGWR(coords=coords, y=y, X=X,
            selector=selector, fixed=False, kernel=KERNEL, constant=True)
res = mgwr.fit()

# --------------- SAVE SUMMARY & METRICS ----------------
summary_txt = getattr(res, "summary", lambda: str(res))()
(OUT_DIR / "toronto_mgwr_summary.txt").write_text(str(summary_txt), encoding="utf-8")

def _flt(a, d=np.nan):
    try:
        return float(a)
    except Exception:
        return d

pd.DataFrame([{
    "City": "Toronto",
    "N": len(df),
    "K": k,
    "R2": _flt(getattr(res, "R2", np.nan)),
    "Adj_R2": _flt(getattr(res, "adj_R2", np.nan)),
    "AIC": _flt(getattr(res, "AIC", np.nan)),
    "BIC": _flt(getattr(res, "BIC", np.nan))
}]).to_csv(OUT_DIR / "toronto_mgwr_metrics.csv", index=False)

# --------------- LOCAL COEFFICIENTS TABLE ----------------
betas = pd.DataFrame(res.params, columns=["Intercept"] + names)
# back-transform to lon/lat for mapping
lon_back, lat_back = transformer.transform(coords[:,0], coords[:,1], direction="INVERSE")
betas["longitude"] = lon_back
betas["latitude"]  = lat_back
betas.to_csv(OUT_DIR / "toronto_mgwr_local_betas.csv", index=False)

print("\n=== TORONTO MGWR DONE ===")
print("Predictors used:", names)
print("Rows used:", len(df))
print("Outputs saved in:", OUT_DIR.resolve())

# ===================== PLOTS (NUMBERED, HI-DPI, CLEAR) =======================
# Figure MGWR-TO-1: Observed vs Fitted
fig1, ax1 = plt.subplots(figsize=(6.8, 6.0))
obs = y.ravel()
fit = res.predy.ravel()
sns.scatterplot(x=obs, y=fit, s=20, alpha=0.5, edgecolor=None, ax=ax1)
lims = [min(obs.min(), fit.min()), max(obs.max(), fit.max())]
ax1.plot(lims, lims, ls="--")
ax1.set_xlim(lims); ax1.set_ylim(lims)
ax1.set_xlabel("Observed log(Price USD)")
ax1.set_ylabel("Fitted log(Price USD)")
ax1.set_title("Figure MGWR-TO-1: Observed vs Fitted (Toronto)")
ax1.grid(alpha=0.2, linestyle="--")
savefig(fig1, "MGWR-TO-1_obs_vs_fitted")
plt.show()

# Figure MGWR-TO-2: Residual Histogram
resid = (obs - fit)
fig2, ax2 = plt.subplots(figsize=(6.8, 5.0))
sns.histplot(resid, bins=50, kde=True, ax=ax2)
ax2.set_xlabel("Residual (log price)")
ax2.set_ylabel("Count")
ax2.set_title("Figure MGWR-TO-2: Residual Distribution (Toronto)")
ax2.grid(alpha=0.2, linestyle="--")
savefig(fig2, "MGWR-TO-2_residual_hist")
plt.show()

# Figure MGWR-TO-3/4: Local coefficient maps (first two predictors if available)
for i, var in enumerate(names[:2], start=3):
    vals = betas[var].values
    vmin, vmax = diverging_limits(vals, pct=1.0)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=vmin, vmax=vmax)
    fig, ax = plt.subplots(figsize=(9.0, 7.6))
    sc = ax.scatter(betas["longitude"], betas["latitude"], c=vals, s=18,
                    cmap="coolwarm", norm=norm, alpha=0.95, linewidths=0)
    cb = plt.colorbar(sc, ax=ax); cb.set_label(f"Local coefficient: {var}")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title(f"Figure MGWR-TO-{i}: Local Coefficient Map — {var}")
    ax.grid(alpha=0.15, linestyle="--")
    savefig(fig, f"MGWR-TO-{i}_coef_map_{var.replace(' ', '_')}")
    plt.show()

# Figure MGWR-TO-5: Standardized Residual Map
resid_std = (resid - resid.mean())/(resid.std(ddof=1)+1e-12)
q = np.nanpercentile(np.abs(resid_std), 99)
vmax = max(2.5, q)
norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
fig5, ax5 = plt.subplots(figsize=(9.0, 7.6))
sc = ax5.scatter(betas["longitude"], betas["latitude"], c=resid_std, s=18,
                 cmap="coolwarm", norm=norm, alpha=0.95, linewidths=0)
plt.colorbar(sc, ax=ax5, label="Standardized residual")
ax5.set_xlabel("Longitude"); ax5.set_ylabel("Latitude")
ax5.set_title("Figure MGWR-TO-5: Standardized Residuals Map")
ax5.grid(alpha=0.15, linestyle="--")
savefig(fig5, "MGWR-TO-5_residual_map")
plt.show()

# Figure MGWR-TO-6: Distribution of Local Coefficients (box + jitter)
melt = betas[names].melt(var_name="Variable", value_name="Local coefficient")
fig6, ax6 = plt.subplots(figsize=(8.8, 5.4))
sns.boxplot(data=melt, x="Variable", y="Local coefficient", whis=(5,95), ax=ax6)
sns.stripplot(data=melt, x="Variable", y="Local coefficient", size=2.0, alpha=0.25, color="gray", ax=ax6)
ax6.set_title("Figure MGWR-TO-6: Distribution of Local Coefficients")
ax6.set_xlabel(""); ax6.tick_params(axis='x', rotation=20)
ax6.grid(axis="y", alpha=0.2, linestyle="--")
savefig(fig6, "MGWR-TO-6_coef_distributions")
plt.show()

# Figure MGWR-TO-7: Bandwidths bar chart (annotated)
bws = getattr(res, "scale", None)
if bws is not None:
    bws = np.array(bws).ravel()
    labels = ["Intercept"] + names
    if len(bws) == len(labels):
        fig7, ax7 = plt.subplots(figsize=(9.2, 4.6))
        idx = np.arange(len(labels))
        bars = ax7.bar(idx, bws)
        ax7.set_xticks(idx); ax7.set_xticklabels(labels, rotation=20, ha="right")
        ax7.set_ylabel("Adaptive bandwidth (neighbours)\n(smaller ⇒ more local)")
        ax7.set_title("Figure MGWR-TO-7: Variable Bandwidths")
        # numeric labels
        for r, b in zip(idx, bars):
            ax7.text(r, b.get_height()+1, f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=10)
        ax7.margins(y=0.15)
        ax7.grid(axis="y", alpha=0.2, linestyle="--")
        savefig(fig7, "MGWR-TO-7_bandwidths")
        plt.show()
    else:
        print("[Note] Bandwidth vector length did not match variables; skipping bandwidth plot.")
else:
    print("[Note] No 'scale' (bandwidths) attribute on result; skipping bandwidth plot.")


# ========================= SYDNEY — MGWR (FAST, CLEAN) =======================

# --------------- CONFIG ----------------
SYD_PATH    = r"C:/Users/deepi/Downloads/sydney listings.csv"  # EXACT path
AUD_TO_USD  = 0.66           # convert AUD → USD
MAX_N       = 2000           # sample for speed (raise if your PC allows)
KERNEL      = "bisquare"     # "bisquare" | "gaussian"
NUM_PREDICTORS = ["availability_365","number_of_reviews","reviews_per_month","minimum_nights"]
USE_ROOM_DUMMY  = True

OUT_DIR = Path("mgwr_output/Sydney")
FIG_DIR = OUT_DIR / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 500,
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})

# --------------- HELPERS ----------------
def savefig(fig, name):
    p = FIG_DIR / f"{name}.png"
    fig.savefig(p, bbox_inches="tight")
    print("Saved figure:", p)

def load_sydney_usd(path):
    df = pd.read_csv(path)
    # price -> numeric
    if not np.issubdtype(df["price"].dtype, np.number):
        df["price"] = pd.to_numeric(
            df["price"].astype(str).str.replace(r"[\$,£€A$]", "", regex=True),
            errors="coerce"
        )
    df = df.dropna(subset=["price","latitude","longitude"]).copy()
    df = df[df["price"] > 0].copy()
    # AUD → USD conversion
    df["price"] = df["price"] * AUD_TO_USD
    # tame outliers (99th)
    df = df[df["price"] <= df["price"].quantile(0.99)].copy()
    df["log_price"] = np.log(df["price"])

    # room dummies
    if "room_type" in df.columns:
        d = pd.get_dummies(df["room_type"], prefix="room_type", drop_first=True)
        df = pd.concat([df, d], axis=1)
    return df

def choose_one_room_dummy(df):
    if not USE_ROOM_DUMMY: return None
    candidates = [c for c in df.columns if c.lower().startswith("room_type_")]
    if not candidates: return None
    # Prefer Private / Hotel, else first with 5–95% prevalence
    pref = [c for c in candidates if "Private" in c] or [c for c in candidates if "Hotel" in c] or candidates
    for c in pref:
        s = pd.to_numeric(df[c], errors="coerce").fillna(0)
        p = s.mean()
        if 0.05 < p < 0.95:
            return c
    return None

def project_to_utm(df):
    """Project lon/lat to local UTM meters for Sydney area (S hemisphere)."""
    lon_m, lat_m = df["longitude"].mean(), df["latitude"].mean()
    zone = int(np.floor((lon_m + 180)/6) + 1)
    epsg_utm = (32700 if lat_m < 0 else 32600) + zone
    tr = Transformer.from_crs("epsg:4326", f"epsg:{epsg_utm}", always_xy=True)
    x, y = tr.transform(df["longitude"].values, df["latitude"].values)
    return np.column_stack([x, y]), tr

def diverging_limits(vals, pct=1.0):
    lo = np.nanpercentile(vals, pct)
    hi = np.nanpercentile(vals, 100-pct)
    m = max(abs(lo), abs(hi))
    return (-m if m>0 else -0.01, m if m>0 else 0.01)

# --------------- LOAD & PREP ----------------
df = load_sydney_usd(SYD_PATH)

# keep only rows with all required numeric predictors present
num_cols = [c for c in NUM_PREDICTORS if c in df.columns]
for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

room_dummy = choose_one_room_dummy(df)
keep = ["log_price","latitude","longitude"] + num_cols + ([room_dummy] if room_dummy else [])
df = df.dropna(subset=keep).copy()

# sample for speed
if len(df) > MAX_N:
    df = df.sample(MAX_N, random_state=42).copy()

# jitter exact dup coords
dups = df.duplicated(subset=["longitude","latitude"])
if dups.any():
    idx = df.index[dups]
    df.loc[idx,"longitude"] += np.random.normal(0, 1e-4, len(idx))
    df.loc[idx,"latitude"]  += np.random.normal(0, 1e-4, len(idx))

# --------------- DESIGN MATRIX ----------------
y = df["log_price"].values.reshape(-1,1)

scaler = StandardScaler()
X_num = scaler.fit_transform(df[num_cols].astype(float).values) if num_cols else np.empty((len(df),0))
names = num_cols[:]
parts = [X_num]

if room_dummy:
    v = (pd.to_numeric(df[room_dummy], errors="coerce").fillna(0).values > 0).astype(float).reshape(-1,1)
    if 0 < v.sum() < len(v):
        parts.append(v); names.append(room_dummy)

X = np.hstack(parts)
k = X.shape[1]
if k == 0:
    raise ValueError("No predictors available after cleaning.")

coords, transformer = project_to_utm(df)

# --------------- BANDWIDTH & FIT (FAST/SAFE) ----------------
min_nei = max(60, 3*(k+1))   # safe floor; also speeds search
selector = Sel_BW(coords, y, X, multi=True, spherical=False)
selector.search(multi_bw_min=[min_nei])

mgwr = MGWR(coords=coords, y=y, X=X,
            selector=selector, fixed=False, kernel=KERNEL, constant=True)
res = mgwr.fit()

# --------------- SAVE SUMMARY & METRICS ----------------
summary_txt = getattr(res, "summary", lambda: str(res))()
(OUT_DIR / "sydney_mgwr_summary.txt").write_text(str(summary_txt), encoding="utf-8")

def _flt(a, d=np.nan):
    try:
        return float(a)
    except Exception:
        return d

pd.DataFrame([{
    "City": "Sydney",
    "N": len(df),
    "K": k,
    "R2": _flt(getattr(res, "R2", np.nan)),
    "Adj_R2": _flt(getattr(res, "adj_R2", np.nan)),
    "AIC": _flt(getattr(res, "AIC", np.nan)),
    "BIC": _flt(getattr(res, "BIC", np.nan))
}]).to_csv(OUT_DIR / "sydney_mgwr_metrics.csv", index=False)

# --------------- LOCAL COEFFICIENTS TABLE ----------------
betas = pd.DataFrame(res.params, columns=["Intercept"] + names)
# back-transform to lon/lat for mapping
lon_back, lat_back = transformer.transform(coords[:,0], coords[:,1], direction="INVERSE")
betas["longitude"] = lon_back
betas["latitude"]  = lat_back
betas.to_csv(OUT_DIR / "sydney_mgwr_local_betas.csv", index=False)

print("\n=== SYDNEY MGWR DONE ===")
print("Predictors used:", names)
print("Rows used:", len(df))
print("Outputs saved in:", OUT_DIR.resolve())

# ===================== PLOTS (NUMBERED, HI-DPI, CLEAR) =======================
# Figure MGWR-SY-1: Observed vs Fitted
fig1, ax1 = plt.subplots(figsize=(6.8, 6.0))
obs = y.ravel()
fit = res.predy.ravel()
sns.scatterplot(x=obs, y=fit, s=20, alpha=0.5, edgecolor=None, ax=ax1)
lims = [min(obs.min(), fit.min()), max(obs.max(), fit.max())]
ax1.plot(lims, lims, ls="--")
ax1.set_xlim(lims); ax1.set_ylim(lims)
ax1.set_xlabel("Observed log(Price USD)")
ax1.set_ylabel("Fitted log(Price USD)")
ax1.set_title("Figure MGWR-SY-1: Observed vs Fitted (Sydney)")
ax1.grid(alpha=0.2, linestyle="--")
savefig(fig1, "MGWR-SY-1_obs_vs_fitted")
plt.show()

# Figure MGWR-SY-2: Residual Histogram
resid = (obs - fit)
fig2, ax2 = plt.subplots(figsize=(6.8, 5.0))
sns.histplot(resid, bins=50, kde=True, ax=ax2)
ax2.set_xlabel("Residual (log price)")
ax2.set_ylabel("Count")
ax2.set_title("Figure MGWR-SY-2: Residual Distribution (Sydney)")
ax2.grid(alpha=0.2, linestyle="--")
savefig(fig2, "MGWR-SY-2_residual_hist")
plt.show()

# Figure MGWR-SY-3/4: Local coefficient maps (first two predictors if available)
for i, var in enumerate(names[:2], start=3):
    vals = betas[var].values
    vmin, vmax = diverging_limits(vals, pct=1.0)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=vmin, vmax=vmax)
    fig, ax = plt.subplots(figsize=(9.0, 7.6))
    sc = ax.scatter(betas["longitude"], betas["latitude"], c=vals, s=18,
                    cmap="coolwarm", norm=norm, alpha=0.95, linewidths=0)
    cb = plt.colorbar(sc, ax=ax); cb.set_label(f"Local coefficient: {var}")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title(f"Figure MGWR-SY-{i}: Local Coefficient Map — {var}")
    ax.grid(alpha=0.15, linestyle="--")
    savefig(fig, f"MGWR-SY-{i}_coef_map_{var.replace(' ', '_')}")
    plt.show()

# Figure MGWR-SY-5: Standardized Residual Map
resid_std = (resid - resid.mean())/(resid.std(ddof=1)+1e-12)
q = np.nanpercentile(np.abs(resid_std), 99)
vmax = max(2.5, q)
norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
fig5, ax5 = plt.subplots(figsize=(9.0, 7.6))
sc = ax5.scatter(betas["longitude"], betas["latitude"], c=resid_std, s=18,
                 cmap="coolwarm", norm=norm, alpha=0.95, linewidths=0)
plt.colorbar(sc, ax=ax5, label="Standardized residual")
ax5.set_xlabel("Longitude"); ax5.set_ylabel("Latitude")
ax5.set_title("Figure MGWR-SY-5: Standardized Residuals Map")
ax5.grid(alpha=0.15, linestyle="--")
savefig(fig5, "MGWR-SY-5_residual_map")
plt.show()

# Figure MGWR-SY-6: Distribution of Local Coefficients (box + jitter)
melt = betas[names].melt(var_name="Variable", value_name="Local coefficient")
fig6, ax6 = plt.subplots(figsize=(8.8, 5.4))
sns.boxplot(data=melt, x="Variable", y="Local coefficient", whis=(5,95), ax=ax6)
sns.stripplot(data=melt, x="Variable", y="Local coefficient", size=2.0, alpha=0.25, color="gray", ax=ax6)
ax6.set_title("Figure MGWR-SY-6: Distribution of Local Coefficients")
ax6.set_xlabel(""); ax6.tick_params(axis='x', rotation=20)
ax6.grid(axis="y", alpha=0.2, linestyle="--")
savefig(fig6, "MGWR-SY-6_coef_distributions")
plt.show()

# Figure MGWR-SY-7: Bandwidths bar chart (annotated)
bws = getattr(res, "scale", None)
if bws is not None:
    bws = np.array(bws).ravel()
    labels = ["Intercept"] + names
    if len(bws) == len(labels):
        fig7, ax7 = plt.subplots(figsize=(9.2, 4.6))
        idx = np.arange(len(labels))
        bars = ax7.bar(idx, bws)
        ax7.set_xticks(idx); ax7.set_xticklabels(labels, rotation=20, ha="right")
        ax7.set_ylabel("Adaptive bandwidth (neighbours)\n(smaller ⇒ more local)")
        ax7.set_title("Figure MGWR-SY-7: Variable Bandwidths")
        # numeric labels
        for r, b in zip(idx, bars):
            ax7.text(r, b.get_height()+1, f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=10)
        ax7.margins(y=0.15)
        ax7.grid(axis="y", alpha=0.2, linestyle="--")
        savefig(fig7, "MGWR-SY-7_bandwidths")
        plt.show()
    else:
        print("[Note] Bandwidth vector length did not match variables; skipping bandwidth plot.")
else:
    print("[Note] No 'scale' (bandwidths) attribute on result; skipping bandwidth plot.")

# ========================= PARIS — MGWR (FAST, CLEAN) ========================

# --------------- CONFIG ----------------
PARIS_PATH  = r"C:/Users/deepi/Downloads/Paris Listings.csv"  # EXACT path
EUR_TO_USD  = 1.09           # convert EUR → USD
MAX_N       = 2000           # sample for speed (raise if your PC allows)
KERNEL      = "bisquare"     # "bisquare" | "gaussian"
NUM_PREDICTORS = ["availability_365","number_of_reviews","reviews_per_month","minimum_nights"]
USE_ROOM_DUMMY  = True

OUT_DIR = Path("mgwr_output/Paris")
FIG_DIR = OUT_DIR / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 500,
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})

# --------------- HELPERS ----------------
def savefig(fig, name):
    p = FIG_DIR / f"{name}.png"
    fig.savefig(p, bbox_inches="tight")
    print("Saved figure:", p)

def load_paris_usd(path):
    df = pd.read_csv(path)
    # price -> numeric
    if not np.issubdtype(df["price"].dtype, np.number):
        df["price"] = pd.to_numeric(
            df["price"].astype(str).str.replace(r"[\$,£€]", "", regex=True),
            errors="coerce"
        )
    df = df.dropna(subset=["price","latitude","longitude"]).copy()
    df = df[df["price"] > 0].copy()
    # EUR → USD conversion
    df["price"] = df["price"] * EUR_TO_USD
    # tame outliers (99th)
    df = df[df["price"] <= df["price"].quantile(0.99)].copy()
    df["log_price"] = np.log(df["price"])

    # room dummies
    if "room_type" in df.columns:
        d = pd.get_dummies(df["room_type"], prefix="room_type", drop_first=True)
        df = pd.concat([df, d], axis=1)
    return df

def choose_one_room_dummy(df):
    if not USE_ROOM_DUMMY: return None
    candidates = [c for c in df.columns if c.lower().startswith("room_type_")]
    if not candidates: return None
    # Prefer Private / Hotel, else first with 5–95% prevalence
    pref = [c for c in candidates if "Private" in c] or [c for c in candidates if "Hotel" in c] or candidates
    for c in pref:
        s = pd.to_numeric(df[c], errors="coerce").fillna(0)
        p = s.mean()
        if 0.05 < p < 0.95:
            return c
    return None

def project_to_utm(df):
    """Project lon/lat to local UTM meters for Paris area (N hemisphere)."""
    lon_m, lat_m = df["longitude"].mean(), df["latitude"].mean()
    zone = int(np.floor((lon_m + 180)/6) + 1)
    epsg_utm = (32700 if lat_m < 0 else 32600) + zone
    tr = Transformer.from_crs("epsg:4326", f"epsg:{epsg_utm}", always_xy=True)
    x, y = tr.transform(df["longitude"].values, df["latitude"].values)
    return np.column_stack([x, y]), tr

def diverging_limits(vals, pct=1.0):
    lo = np.nanpercentile(vals, pct)
    hi = np.nanpercentile(vals, 100-pct)
    m = max(abs(lo), abs(hi))
    return (-m if m>0 else -0.01, m if m>0 else 0.01)

# --------------- LOAD & PREP ----------------
df = load_paris_usd(PARIS_PATH)

# keep only rows with all required numeric predictors present
num_cols = [c for c in NUM_PREDICTORS if c in df.columns]
for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

room_dummy = choose_one_room_dummy(df)
keep = ["log_price","latitude","longitude"] + num_cols + ([room_dummy] if room_dummy else [])
df = df.dropna(subset=keep).copy()

# sample for speed
if len(df) > MAX_N:
    df = df.sample(MAX_N, random_state=42).copy()

# jitter exact dup coords
dups = df.duplicated(subset=["longitude","latitude"])
if dups.any():
    idx = df.index[dups]
    df.loc[idx,"longitude"] += np.random.normal(0, 1e-4, len(idx))
    df.loc[idx,"latitude"]  += np.random.normal(0, 1e-4, len(idx))

# --------------- DESIGN MATRIX ----------------
y = df["log_price"].values.reshape(-1,1)

scaler = StandardScaler()
X_num = scaler.fit_transform(df[num_cols].astype(float).values) if num_cols else np.empty((len(df),0))
names = num_cols[:]
parts = [X_num]

if room_dummy:
    v = (pd.to_numeric(df[room_dummy], errors="coerce").fillna(0).values > 0).astype(float).reshape(-1,1)
    if 0 < v.sum() < len(v):
        parts.append(v); names.append(room_dummy)

X = np.hstack(parts)
k = X.shape[1]
if k == 0:
    raise ValueError("No predictors available after cleaning.")

coords, transformer = project_to_utm(df)

# --------------- BANDWIDTH & FIT (FAST/SAFE) ----------------
min_nei = max(60, 3*(k+1))   # safe floor; also speeds search
selector = Sel_BW(coords, y, X, multi=True, spherical=False)
selector.search(multi_bw_min=[min_nei])

mgwr = MGWR(coords=coords, y=y, X=X,
            selector=selector, fixed=False, kernel=KERNEL, constant=True)
res = mgwr.fit()

# --------------- SAVE SUMMARY & METRICS ----------------
summary_txt = getattr(res, "summary", lambda: str(res))()
(OUT_DIR / "paris_mgwr_summary.txt").write_text(str(summary_txt), encoding="utf-8")

def _flt(a, d=np.nan):
    try:
        return float(a)
    except Exception:
        return d

pd.DataFrame([{
    "City": "Paris",
    "N": len(df),
    "K": k,
    "R2": _flt(getattr(res, "R2", np.nan)),
    "Adj_R2": _flt(getattr(res, "adj_R2", np.nan)),
    "AIC": _flt(getattr(res, "AIC", np.nan)),
    "BIC": _flt(getattr(res, "BIC", np.nan))
}]).to_csv(OUT_DIR / "paris_mgwr_metrics.csv", index=False)

# --------------- LOCAL COEFFICIENTS TABLE ----------------
betas = pd.DataFrame(res.params, columns=["Intercept"] + names)
# back-transform to lon/lat for mapping
lon_back, lat_back = transformer.transform(coords[:,0], coords[:,1], direction="INVERSE")
betas["longitude"] = lon_back
betas["latitude"]  = lat_back
betas.to_csv(OUT_DIR / "paris_mgwr_local_betas.csv", index=False)

print("\n=== PARIS MGWR DONE ===")
print("Predictors used:", names)
print("Rows used:", len(df))
print("Outputs saved in:", OUT_DIR.resolve())

# ===================== PLOTS (NUMBERED, HI-DPI, CLEAR) =======================
# Figure MGWR-PA-1: Observed vs Fitted
fig1, ax1 = plt.subplots(figsize=(6.8, 6.0))
obs = y.ravel()
fit = res.predy.ravel()
sns.scatterplot(x=obs, y=fit, s=20, alpha=0.5, edgecolor=None, ax=ax1)
lims = [min(obs.min(), fit.min()), max(obs.max(), fit.max())]
ax1.plot(lims, lims, ls="--")
ax1.set_xlim(lims); ax1.set_ylim(lims)
ax1.set_xlabel("Observed log(Price USD)")
ax1.set_ylabel("Fitted log(Price USD)")
ax1.set_title("Figure MGWR-PA-1: Observed vs Fitted (Paris)")
ax1.grid(alpha=0.2, linestyle="--")
savefig(fig1, "MGWR-PA-1_obs_vs_fitted")
plt.show()

# Figure MGWR-PA-2: Residual Histogram
resid = (obs - fit)
fig2, ax2 = plt.subplots(figsize=(6.8, 5.0))
sns.histplot(resid, bins=50, kde=True, ax=ax2)
ax2.set_xlabel("Residual (log price)")
ax2.set_ylabel("Count")
ax2.set_title("Figure MGWR-PA-2: Residual Distribution (Paris)")
ax2.grid(alpha=0.2, linestyle="--")
savefig(fig2, "MGWR-PA-2_residual_hist")
plt.show()

# Figure MGWR-PA-3/4: Local coefficient maps (first two predictors if available)
for i, var in enumerate(names[:2], start=3):
    vals = betas[var].values
    vmin, vmax = diverging_limits(vals, pct=1.0)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=vmin, vmax=vmax)
    fig, ax = plt.subplots(figsize=(9.0, 7.6))
    sc = ax.scatter(betas["longitude"], betas["latitude"], c=vals, s=18,
                    cmap="coolwarm", norm=norm, alpha=0.95, linewidths=0)
    cb = plt.colorbar(sc, ax=ax); cb.set_label(f"Local coefficient: {var}")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title(f"Figure MGWR-PA-{i}: Local Coefficient Map — {var}")
    ax.grid(alpha=0.15, linestyle="--")
    savefig(fig, f"MGWR-PA-{i}_coef_map_{var.replace(' ', '_')}")
    plt.show()

# Figure MGWR-PA-5: Standardized Residual Map
resid_std = (resid - resid.mean())/(resid.std(ddof=1)+1e-12)
q = np.nanpercentile(np.abs(resid_std), 99)
vmax = max(2.5, q)
norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
fig5, ax5 = plt.subplots(figsize=(9.0, 7.6))
sc = ax5.scatter(betas["longitude"], betas["latitude"], c=resid_std, s=18,
                 cmap="coolwarm", norm=norm, alpha=0.95, linewidths=0)
plt.colorbar(sc, ax=ax5, label="Standardized residual")
ax5.set_xlabel("Longitude"); ax5.set_ylabel("Latitude")
ax5.set_title("Figure MGWR-PA-5: Standardized Residuals Map")
ax5.grid(alpha=0.15, linestyle="--")
savefig(fig5, "MGWR-PA-5_residual_map")
plt.show()

# Figure MGWR-PA-6: Distribution of Local Coefficients (box + jitter)
melt = betas[names].melt(var_name="Variable", value_name="Local coefficient")
fig6, ax6 = plt.subplots(figsize=(8.8, 5.4))
sns.boxplot(data=melt, x="Variable", y="Local coefficient", whis=(5,95), ax=ax6)
sns.stripplot(data=melt, x="Variable", y="Local coefficient", size=2.0, alpha=0.25, color="gray", ax=ax6)
ax6.set_title("Figure MGWR-PA-6: Distribution of Local Coefficients")
ax6.set_xlabel(""); ax6.tick_params(axis='x', rotation=20)
ax6.grid(axis="y", alpha=0.2, linestyle="--")
savefig(fig6, "MGWR-PA-6_coef_distributions")
plt.show()

# Figure MGWR-PA-7: Bandwidths bar chart (annotated)
bws = getattr(res, "scale", None)
if bws is not None:
    bws = np.array(bws).ravel()
    labels = ["Intercept"] + names
    if len(bws) == len(labels):
        fig7, ax7 = plt.subplots(figsize=(9.2, 4.6))
        idx = np.arange(len(labels))
        bars = ax7.bar(idx, bws)
        ax7.set_xticks(idx); ax7.set_xticklabels(labels, rotation=20, ha="right")
        ax7.set_ylabel("Adaptive bandwidth (neighbours)\n(smaller ⇒ more local)")
        ax7.set_title("Figure MGWR-PA-7: Variable Bandwidths")
        # numeric labels
        for r, b in zip(idx, bars):
            ax7.text(r, b.get_height()+1, f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=10)
        ax7.margins(y=0.15)
        ax7.grid(axis="y", alpha=0.2, linestyle="--")
        savefig(fig7, "MGWR-PA-7_bandwidths")
        plt.show()
    else:
        print("[Note] Bandwidth vector length did not match variables; skipping bandwidth plot.")
else:
    print("[Note] No 'scale' (bandwidths) attribute on result; skipping bandwidth plot.")
    

# ---------- 8) Forecasting (smoothed monthly averages) ----------
airbnb["last_review"] = pd.to_datetime(airbnb.get("last_review"), errors="coerce")
airbnb["ym"] = airbnb["last_review"].dt.to_period("M")
ts = airbnb.dropna(subset=["ym","price_usd"]).copy()
if not ts.empty:
    mavg = (ts.groupby(["city","ym"])["price_usd"].mean().reset_index())
    mavg["ym"] = mavg["ym"].dt.to_timestamp()
    plt.figure(figsize=(13,7))
    for c in sorted(mavg["city"].unique()):
        sub = mavg[mavg["city"]==c]
        if len(sub) < 5: 
            continue
        x = sub["ym"].map(pd.Timestamp.timestamp)
        smth = sm.nonparametric.lowess(sub["price_usd"], x, frac=0.25)
        plt.plot(sub["ym"], smth[:,1], label=c, lw=2.5)
    plt.title("Figure F-1. Smoothed Monthly Average Price (USD)")
    plt.xlabel("Year"); plt.ylabel("Average Price (USD)")
    plt.gca().xaxis.set_major_locator(mdates.YearLocator())
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.legend(); plt.grid(alpha=0.3, ls="--")
    savefig_tight("forecast_smoothed_monthly"); plt.show()
else:
    print("No time information (last_review) to plot forecasts.")
    
 #COMAPRISONS 
 # ========= OLS vs RF vs MGWR — Feature-Importance Comparison (standalone) =========
from pathlib import Path
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
import statsmodels.api as sm

sns.set_theme(style="whitegrid", context="notebook")

# --- feature lists (standalone; no dependency on earlier variables) ---
BASE_FEATS = [
    "availability_365", "number_of_reviews", "reviews_per_month",
    "minimum_nights", "calculated_host_listings_count"
]
ROOM_FEATS = [c for c in airbnb.columns if c.startswith("room_type_")]
# OLS/RF will both use the same set; remove anything missing/constant
OLS_FEATS = [f for f in BASE_FEATS + ROOM_FEATS if f in airbnb.columns]
OLS_FEATS = [f for f in OLS_FEATS if airbnb[f].nunique(dropna=True) > 1]
RF_FEATS  = OLS_FEATS[:]  # same set is fine

# --- where your MGWR local-betas were saved by your code above ---
MGWR_CSV = {
    "Global":   "mgwr_output/Global_FAST_MGWR/global_mgwr_local_betas.csv",
    "London":   "mgwr_output/London/london_mgwr_local_betas.csv",
    "New York": "mgwr_output/New_York/ny_mgwr_local_betas.csv",
    "Toronto":  "mgwr_output/Toronto/toronto_mgwr_local_betas.csv",
    "Sydney":   "mgwr_output/Sydney/sydney_mgwr_local_betas.csv",
    "Paris":    "mgwr_output/Paris/paris_mgwr_local_betas.csv",
}

def _norm(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").fillna(0.0)
    m = s.abs().max()
    return s / m if np.isfinite(m) and m > 0 else s*0

def ols_std_importance(df: pd.DataFrame, features: list) -> pd.Series:
    feats = [f for f in features if f in df.columns]
    if not feats:
        return pd.Series(dtype=float, name="OLS")
    d = df.dropna(subset=feats + ["log_price"]).copy()
    if len(d) < 50:
        return pd.Series(dtype=float, name="OLS")
    X = sm.add_constant(d[feats].astype(float))
    y = d["log_price"].astype(float)
    m = sm.OLS(y, X).fit()
    imp = (m.params[feats].abs() * d[feats].astype(float).std(ddof=0))
    return _norm(imp).rename("OLS")

def rf_importance(df: pd.DataFrame, features: list, max_n: int = 25000) -> pd.Series:
    from sklearn.ensemble import RandomForestRegressor
    feats = [f for f in features if f in df.columns]
    if not feats:
        return pd.Series(dtype=float, name="RF")
    d = df.dropna(subset=["log_price"]).copy()
    if len(d) > max_n:
        d = d.sample(max_n, random_state=42)
    X = d[feats].fillna(0).astype(float)
    y = d["log_price"].astype(float)
    rf = RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    return _norm(pd.Series(rf.feature_importances_, index=feats)).rename("RF")

def mgwr_importance_from_csv(path: str | Path) -> pd.Series:
    p = Path(path)
    if not p.exists():
        print(f"[MGWR CSV missing] {p}")
        return pd.Series(dtype=float, name="MGWR")
    dfb = pd.read_csv(p)
    drop_cols = {"Intercept", "longitude", "latitude", "city"}
    cols = [c for c in dfb.columns if c not in drop_cols]
    if not cols:
        return pd.Series(dtype=float, name="MGWR")
    return _norm(dfb[cols].abs().mean()).rename("MGWR")

def _stack_importances(scope_name: str, df_scope: pd.DataFrame) -> pd.DataFrame:
    imp_ols  = ols_std_importance(df_scope, OLS_FEATS)
    imp_rf   = rf_importance(df_scope, RF_FEATS)
    imp_mgwr = mgwr_importance_from_csv(MGWR_CSV.get(scope_name, ""))
    idx = sorted(set(imp_ols.index) | set(imp_rf.index) | set(imp_mgwr.index))
    combo = pd.concat([imp_ols.reindex(idx), imp_rf.reindex(idx), imp_mgwr.reindex(idx)], axis=1).fillna(0.0)
    combo.index.name = "Feature"
    return combo

# ---------- Global comparison ----------
global_imp = _stack_importances("Global", airbnb)
plt.figure(figsize=(10.5, 6.2))
top = global_imp.max(axis=1).sort_values(ascending=False).head(12).index
ax = global_imp.loc[top].sort_values(by=["OLS","RF","MGWR"], ascending=False).plot(kind="barh", width=0.84)
ax.invert_yaxis()
ax.set_xlabel("Relative importance (0–1, within model)"); ax.set_ylabel("")
ax.set_title("Global — Feature Importance (OLS vs RF vs MGWR)")
plt.legend(title="")
plt.grid(axis="x", ls="--", alpha=0.25)
savefig_tight("feature_importance_global_ols_rf_mgwr"); plt.show()

# ---------- Per-city Top-6 ----------
cities = sorted(airbnb["city"].unique())
n = len(cities); cols = 2; rows = int(np.ceil(n/cols))
fig, axes = plt.subplots(rows, cols, figsize=(13.5, 4.6*rows), sharex=False)
axes = np.ravel(axes) if n > 1 else [axes]

for ax, city in zip(axes, cities):
    dcity = airbnb[airbnb["city"] == city]
    combo = _stack_importances(city, dcity)
    if combo.empty:
        ax.axis("off"); ax.set_title(f"{city} (no MGWR CSV / not enough data)")
        continue
    top6 = combo.max(axis=1).sort_values(ascending=False).head(6).index
    combo.loc[top6].plot(kind="barh", ax=ax, width=0.84)
    ax.invert_yaxis()
    ax.set_title(city)
    ax.set_xlabel("Relative importance (0–1, within model)")
    ax.set_ylabel("")
    ax.grid(axis="x", ls="--", alpha=0.25)

for j in range(len(cities), len(axes)):
    axes[j].axis("off")

fig.suptitle("Top-6 Feature Importance per City — OLS vs RF vs MGWR",
             y=0.98, fontsize=16, weight="bold")
fig.tight_layout()
savefig_tight("feature_importance_per_city_top6"); plt.show()

# INDIVIDUAL FEATURE IMPORTANCE 
# =========================
# INDIVIDUAL FEATURE IMPORTANCE — OLS, RF, MGWR
# =========================

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

OUT_DIR = Path("outputs"); (OUT_DIR/"figs").mkdir(parents=True, exist_ok=True)

# --- figure helper ---
def _plot_imp(s: pd.Series, title: str, fname: str, fmt="{:.2f}"):
    s = s.sort_values()
    plt.figure(figsize=(9.5, 6.2))
    ax = sns.barplot(x=s.values, y=s.index, color="#4C78A8")
    for p, v in zip(ax.patches, s.values):
        ax.text(p.get_width()+abs(s.values.max())*0.01, p.get_y()+p.get_height()/2,
                fmt.format(v), va="center", ha="left", fontsize=10, weight="bold")
    ax.set_xlabel("Importance (model-specific units)")
    ax.set_ylabel("")
    ax.set_title(title, weight="bold")
    ax.grid(axis="x", ls="--", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR/"figs"/f"{fname}.png", dpi=300, bbox_inches="tight")
    plt.show()

# --- feature lists (reuse yours if present) ---
if "ols_feats" in globals():
    OLS_FEATS = [c for c in ols_feats if c in airbnb.columns]
else:
    OLS_FEATS = [c for c in [
        "availability_365","number_of_reviews","minimum_nights","reviews_per_month",
        "calculated_host_listings_count","room_type_Hotel room","room_type_Private room",
        "room_type_Shared room"
    ] if c in airbnb.columns]

if "rf_features" in globals():
    RF_FEATS = [c for c in rf_features if c in airbnb.columns]
else:
    RF_FEATS = [c for c in ["minimum_nights","availability_365","number_of_reviews",
                            "reviews_per_month","calculated_host_listings_count"]
                if c in airbnb.columns] + [c for c in airbnb.columns if c.startswith("room_type_")]

# --- 1) OLS importance (|β| * sd(X); y is log_price so units are log-USD per 1 sd of X) ---
def ols_std_importance(df: pd.DataFrame, feats: list) -> pd.Series:
    d = df.dropna(subset=feats+["log_price"]).copy()
    if d.empty:
        return pd.Series(dtype=float)
    X = sm.add_constant(d[feats].astype(float))
    y = d["log_price"].astype(float)
    m = sm.OLS(y, X).fit()
    sdX = d[feats].std(ddof=0).replace(0, np.nan)
    imp = (m.params[feats].abs() * sdX).fillna(0.0)
    imp.name = "OLS_importance"
    return imp

# --- 2) RF importance (two flavors: impurity + permutation; pick impurity for speed) ---
def rf_impurity_importance(df: pd.DataFrame, feats: list, test_size=0.2) -> pd.Series:
    d = df.copy()
    X = d[feats].astype(float).fillna(0.0)
    y = d["log_price"].astype(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=42)
    rf = RandomForestRegressor(n_estimators=400, max_depth=14, random_state=42, n_jobs=-1)
    rf.fit(Xtr, ytr)
    imp = pd.Series(rf.feature_importances_, index=feats)
    imp.name = "RF_impurity"
    return imp

def rf_permutation_importance(df: pd.DataFrame, feats: list, test_size=0.2, n_repeats=5) -> pd.Series:
    """Slower but more comparable. Uses drop in R²."""
    d = df.copy()
    X = d[feats].astype(float).fillna(0.0)
    y = d["log_price"].astype(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=42)
    rf = RandomForestRegressor(n_estimators=400, max_depth=14, random_state=42, n_jobs=-1)
    rf.fit(Xtr, ytr)
    pi = permutation_importance(rf, Xte, yte, scoring="r2", n_repeats=n_repeats, random_state=42, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=feats)
    imp.name = "RF_permutation"
    return imp

# --- 3) MGWR importance (mean |local β| from your saved local_betas CSVs) ---
def mgwr_importance_from_csv(csv_path: str | Path) -> pd.Series:
    p = Path(csv_path)
    if not p.exists():
        return pd.Series(dtype=float)
    bet = pd.read_csv(p)
    drop_cols = {"Intercept","longitude","latitude","lon","lat"}
    cols = [c for c in bet.columns if c not in drop_cols]
    if not cols:
        return pd.Series(dtype=float)
    imp = bet[cols].abs().mean().sort_values(ascending=False)
    imp.name = "MGWR_mean_abs_beta"
    return imp

# -------------------
# GLOBAL importances
# -------------------
print("\n=== GLOBAL — OLS importance ===")
imp_ols_g  = ols_std_importance(airbnb, OLS_FEATS)
print(imp_ols_g.sort_values(ascending=False).round(3))
_plot_imp(imp_ols_g, "Global — OLS Feature Importance (|β|·sd(X))", "imp_global_ols", fmt="{:.3f}")

print("\n=== GLOBAL — RF importance (impurity) ===")
imp_rf_g   = rf_impurity_importance(airbnb, RF_FEATS)
print(imp_rf_g.sort_values(ascending=False).round(3))
_plot_imp(imp_rf_g, "Global — RF Feature Importance (impurity)", "imp_global_rf_imp", fmt="{:.3f}")

# If you also want permutation (comment out to save time)
# imp_rf_perm_g = rf_permutation_importance(airbnb, RF_FEATS)
# _plot_imp(imp_rf_perm_g, "Global — RF Feature Importance (permutation ΔR²)", "imp_global_rf_perm", fmt="{:.3f}")

print("\n=== GLOBAL — MGWR importance (mean |local β|) ===")
MGWR_GLOBAL = Path("mgwr_output/Global_FAST_MGWR/global_mgwr_local_betas.csv")
imp_mgwr_g  = mgwr_importance_from_csv(MGWR_GLOBAL)
if not imp_mgwr_g.empty:
    print(imp_mgwr_g.round(3))
    _plot_imp(imp_mgwr_g, "Global — MGWR Feature Importance (mean |local β|)", "imp_global_mgwr", fmt="{:.3f}")
else:
    print(f"[No MGWR local betas at {MGWR_GLOBAL}]")

# -------------------------------------
# (Optional) PER-CITY individual charts
# -------------------------------------
MGWR_CITY_BETAS = {
    "London":   "mgwr_output/London/london_mgwr_local_betas.csv",
    "New York": "mgwr_output/New_York/ny_mgwr_local_betas.csv",
    "Toronto":  "mgwr_output/Toronto/toronto_mgwr_local_betas.csv",
    "Sydney":   "mgwr_output/Sydney/sydney_mgwr_local_betas.csv",
    "Paris":    "mgwr_output/Paris/paris_mgwr_local_betas.csv",
}

for city in sorted(airbnb["city"].unique()):
    sub = airbnb[airbnb["city"]==city]
    if len(sub) < 80:
        print(f"\n[Skip {city}] not enough rows for stable estimates.")
        continue

    print(f"\n=== {city} — OLS importance ===")
    s1 = ols_std_importance(sub, [f for f in OLS_FEATS if f in sub.columns])
    print(s1.sort_values(ascending=False).round(3))
    _plot_imp(s1, f"{city} — OLS Feature Importance", f"imp_{city.lower().replace(' ','_')}_ols", fmt="{:.3f}")

    print(f"\n=== {city} — RF importance (impurity) ===")
    s2 = rf_impurity_importance(sub, [f for f in RF_FEATS if f in sub.columns])
    print(s2.sort_values(ascending=False).round(3))
    _plot_imp(s2, f"{city} — RF Feature Importance (impurity)",
              f"imp_{city.lower().replace(' ','_')}_rf_imp", fmt="{:.3f}")

    print(f"\n=== {city} — MGWR importance (mean |local β|) ===")
    s3 = mgwr_importance_from_csv(MGWR_CITY_BETAS.get(city, ""))
    if not s3.empty:
        print(s3.round(3))
        _plot_imp(s3, f"{city} — MGWR Feature Importance (mean |local β|)",
                  f"imp_{city.lower().replace(' ','_')}_mgwr", fmt="{:.3f}")
    else:
        print(f"[No MGWR local betas for {city}]")
def mgwr_importance_from_csv(csv_path: str | Path) -> pd.Series:
    """
    Read a *_local_betas.csv and return mean|beta| per feature.
    Robust to string dtypes and stray non-numeric columns.
    """
    p = Path(csv_path)
    if not p.exists():
        return pd.Series(dtype=float)

    bet = pd.read_csv(p)

    # columns to exclude (coords, intercept, ids)
    drop_cols = {"Intercept", "longitude", "latitude", "lon", "lat", "city", "geom", "geometry", "id", "ID"}
    # candidate feature columns
    cols = [c for c in bet.columns if c not in drop_cols]

    if not cols:
        return pd.Series(dtype=float)

    # force numeric; anything non-numeric -> NaN
    bet[cols] = bet[cols].apply(pd.to_numeric, errors="coerce")

    # drop all-NaN columns (e.g., a dummy that was constant 0/1 and got filtered)
    cols = [c for c in cols if bet[c].notna().any()]
    if not cols:
        return pd.Series(dtype=float)

    imp = bet[cols].abs().mean(skipna=True).sort_values(ascending=False)
    imp.name = "MGWR_mean_abs_beta"
    return imp

#top 10 pricing neighbourhoods for london and newyork 

def _fmt_dollars(ax):
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

def _text_color_for_face(patch):
    # pick black/white for contrast against the bar color
    r, g, b, _ = patch.get_facecolor()
    luminance = 0.2126*r + 0.7152*g + 0.0722*b
    return "black" if luminance > 0.6 else "white"

def _annotate_inside_hbars(ax, values, counts, pad_frac=0.012):
    xmax = ax.get_xlim()[1]
    pad = xmax * pad_frac
    for p, v, n in zip(ax.patches, values, counts):
        y = p.get_y() + p.get_height()/2
        x_label = max(p.get_width() - pad, pad)          # keep label inside the bar
        txt = f"${v:,.0f}  (n={int(n)})"
        ax.text(
            x_label, y, txt,
            ha="right", va="center",
            color=_text_color_for_face(p),
            fontsize=11, weight="bold"
        )

def plot_top_neighbourhoods_inside(df, city: str, metric="mean_price",
                                   min_listings=30, top_n=10, save=True):
    col = next(c for c in
               ["neighbourhood_cleansed","neighborhood_cleansed","neighbourhood","neighborhood",
                "neighbourhood_group_cleansed"]
               if c in df.columns)

    sub = (df.loc[df["city"].eq(city), [col, "price_usd"]]
             .dropna().copy())
    sub["price_usd"] = pd.to_numeric(sub["price_usd"], errors="coerce")
    sub = sub.dropna(subset=["price_usd"])

    agg = (sub.groupby(col)["price_usd"]
              .agg(listings="size", mean_price="mean", median_price="median")
              .query("listings >= @min_listings")
              .sort_values(metric, ascending=False)
              .head(top_n)
              .reset_index()
              .rename(columns={col: "neighbourhood"}))

    if agg.empty:
        print(f"[{city}] Not enough rows after filtering.")
        return

    # sort ascending for horizontal plot, then draw
    plot_df = agg.sort_values(metric, ascending=True)

    sns.set_theme(style="whitegrid", context="notebook")
    plt.figure(figsize=(11.8, 7.0), dpi=150)
    ax = sns.barplot(
        data=plot_df, x=metric, y="neighbourhood",
        palette="Blues_r", edgecolor="none"
    )
    ax.invert_yaxis()
    _fmt_dollars(ax)

    # tighten x-limits (no empty space on the right)
    ax.set_xlim(0, plot_df[metric].max()*1.00)

    # labels INSIDE bars (values must match the plotting order)
    _annotate_inside_hbars(ax,
                           values=plot_df[metric].to_numpy(),
                           counts=plot_df["listings"].to_numpy())

    ax.set_xlabel("Average price (USD)")
    ax.set_ylabel("")
    ax.set_title(
        f"Top {min(top_n, len(plot_df))} Neighbourhoods — {city} "
        f"({'Mean' if metric=='mean_price' else 'Median'} USD Price)",
        fontsize=16, weight="bold"
    )
    # subtle grid only behind bars
    ax.grid(axis="x", ls="--", alpha=0.25)
    plt.tight_layout()

    if save:
        fname = f"top10_neighbourhoods_{city.lower().replace(' ','_')}_{metric}_inside"
        (FIG_DIR / f"{fname}.png").write_bytes(plt.savefig(fname:=FIG_DIR/f"{fname}.png", bbox_inches="tight") or b"")
        plt.savefig(FIG_DIR/f"{fname.stem}.pdf", bbox_inches="tight")
        print("Saved:", FIG_DIR/f"{fname.stem}.png", "|", FIG_DIR/f"{fname.stem}.pdf")
    plt.show()
for city in ["New York", "London"]:
    plot_top_neighbourhoods_inside(airbnb, city, metric="mean_price",  min_listings=30, top_n=10)
    # If you also want median-based ranking inside bars:
    # plot_top_neighbourhoods_inside(airbnb, city, metric="median_price", min_listings=30, top_n=10)

# Complete SUMMARY STATISTICS 
def label_inside_vertical(ax, fmt=str, pad_frac=0.03):
    """Place labels inside vertical bars near the top edge."""
    ymax = ax.get_ylim()[1]
    pad = pad_frac * ymax
    for p in ax.patches:
        h = p.get_height()
        if not np.isfinite(h) or h <= 0:
            continue
        x = p.get_x() + p.get_width()/2
        txt = fmt(h)
        # choose contrasting color
        color = "white" if h > 0.25*ymax else "black"
        ax.text(x, h - pad, txt, ha="center", va="top", fontsize=11, weight="bold", color=color)

# ROOM WISE AVERAGE PRICE BY  CITY 

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 600,
    "font.size": 12.5,
    "axes.titlesize": 15,
    "axes.labelsize": 13,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 11.5,
})

def _label_inside(ax, fmt="${:,.0f}", pad_frac=0.04):
    """Place black labels inside vertical bars near the top."""
    ymax = ax.get_ylim()[1]
    pad = pad_frac * ymax
    for p in ax.patches:
        h = p.get_height()
        if np.isfinite(h) and h > 0:
            ax.text(
                p.get_x() + p.get_width()/2,
                h - pad,
                fmt.format(h),
                ha="center", va="top",
                color="black", fontsize=11, weight="bold"
            )

def plot_citywise_avg_by_roomtype(df, save=True, fname="avg_price_by_roomtype_citywise"):
    # pick price column
    price_col = "price_usd" if "price_usd" in df.columns else "price"
    d = df[["city","room_type",price_col]].dropna().copy()
    if d.empty:
        raise ValueError("No data with city, room_type and price/price_usd.")

    # compute means
    g = d.groupby(["city","room_type"], as_index=False)[price_col].mean()

    # consistent room order (only those present)
    room_order = [rt for rt in ["Entire home/apt","Hotel room","Private room","Shared room"]
                  if rt in g["room_type"].unique()]

    # set up grid
    cities = sorted(g["city"].unique())
    n = len(cities)
    cols = 2
    rows = int(np.ceil(n/cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12.5, 4.8*rows), sharey=True)
    axes = np.ravel(axes) if n > 1 else [axes]

    # consistent y-limit across panels
    ymax = g[price_col].max()
    ymax = np.ceil(ymax/50) * 50  # nice round top
    ytop = ymax * 1.1

    for ax, city in zip(axes, cities):
        sub = (g[g["city"] == city]
               .set_index("room_type")
               .reindex(room_order)
               .dropna()
               .reset_index())

        sns.barplot(
            data=sub, x="room_type", y=price_col, ax=ax,
            order=room_order, color="#4C78A8"  # single tidy color
        )
        ax.set_ylim(0, ytop)
        ax.set_title(city)
        ax.set_xlabel("")
        ax.set_ylabel("Average price (USD)")
        ax.grid(axis="y", ls="--", alpha=0.3)
        ax.tick_params(axis="x", rotation=15)

        _label_inside(ax, fmt="${:,.0f}")

    # turn off unused axes
    for j in range(len(cities), len(axes)):
        axes[j].axis("off")

    fig.suptitle("Average Airbnb Price by Room Type — City-wise", y=0.995, weight="bold")
    fig.tight_layout()

    if save:
        out = Path("outputs/figs"); out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{fname}.png", bbox_inches="tight")
        fig.savefig(out / f"{fname}.pdf", bbox_inches="tight")
    plt.show()

# --- run it ---
plot_citywise_avg_by_roomtype(airbnb)

#AIRBNB DISTRIBUTION B Y CITY KDE 
# ====== INPUT ======
# Expect a DataFrame named `airbnb` with columns: city, price_usd (preferred) or price
price_col = "price_usd" if "price_usd" in airbnb.columns else "price"

# Keep sensible values for plotting (clip for long tails so panels are comparable)
df = airbnb[["city", price_col]].copy()
df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
df = df.dropna(subset=[price_col, "city"])
df = df[df[price_col] > 0].copy()

# Optional: cap to the 99.5th percentile (or 1000 if you want an absolute cap)
upper_cap = min(1000, df[price_col].quantile(0.995))
df = df[df[price_col] <= upper_cap]

# Order cities (adjust if your data uses different names)
city_order = ["London", "New York", "Paris", "Toronto", "Sydney"]
city_order = [c for c in city_order if c in df["city"].unique()]

# ====== PLOT ======
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 600,
    "font.size": 11.5,
    "axes.titlesize": 12.5,
    "axes.labelsize": 11,
})

rows, cols = 2, 3                       # 3 panels on row 1, 2 panels on row 2
fig, axes = plt.subplots(rows, cols, figsize=(14, 7), sharex=True, sharey=False)
axes = axes.ravel()

letters = list("abcdefghijklmnopqrstuvwxyz")
bins = 25                                # same number of bins for comparability
xmax = upper_cap

for i, city in enumerate(city_order):
    ax = axes[i]
    sub = df[df["city"] == city][price_col].dropna()

    # Normalized histogram (area = 1)
    sns.histplot(
        sub, bins=bins, stat="density", binrange=(0, xmax),
        color="#9ecae1", edgecolor="#084594", linewidth=0.8, alpha=0.65, ax=ax
    )

    # Smooth density (KDE) overlay
    sns.kdeplot(
        sub, clip=(0, xmax), bw_method="scott",
        color="#08306b", linewidth=2.0, ax=ax
    )

    ax.set_xlim(0, xmax)
    ax.set_xlabel("Price (USD)")
    ax.set_ylabel("Density")
    ax.set_title(f"({letters[i]}) {city}")
    ax.grid(axis="y", linestyle="--", alpha=0.25)

# Hide any unused subplot (since we made a 2x3 grid)
for j in range(len(city_order), rows*cols):
    axes[j].axis("off")

fig.suptitle("Figure 4.1: Airbnb Price Distribution by City (Normalized with Density Overlay)",
             y=0.98, weight="bold")
fig.tight_layout()

# Save
out = Path("outputs/figs")
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "price_distribution_by_city_density.png", bbox_inches="tight")
fig.savefig(out / "price_distribution_by_city_density.pdf", bbox_inches="tight")
plt.show()

#ECDF (CRISP DISTRIUBUTION COMPARISON)
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns

df = airbnb.copy()
price_col = "price_usd" if "price_usd" in df.columns else "price"
df = df[["city", price_col]].dropna()
df = df[df[price_col] > 0]
xmax = min(1000, df[price_col].quantile(0.995))

plt.figure(figsize=(10.5, 6))
palette = sns.color_palette("Set2", n_colors=df["city"].nunique())

for (city, sub), color in zip(df.groupby("city"), palette):
    x = np.sort(np.clip(sub[price_col].values, 0, xmax))
    y = np.arange(1, len(x)+1) / len(x)
    plt.step(x, y, where="post", label=city, linewidth=2, color=color)

plt.xlim(0, xmax)
plt.xlabel("Price (USD)")
plt.ylabel("ECDF")
plt.title("Price ECDF by City (full distribution, no binning)")
plt.grid(alpha=0.25, ls="--"); plt.legend(ncol=2, frameon=True)
plt.tight_layout()

#QUAMTILE HEATMAP ( ROOM VS CITY) 
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns

df = airbnb.copy()
price_col = "price_usd" if "price_usd" in df.columns else "price"
df = df[["city", "room_type", price_col]].dropna()
df = df[df[price_col] > 0]

# choose statistic: median; you can swap to 'mean' or a quantile
pivot = df.pivot_table(
    index="room_type", columns="city", values=price_col,
    aggfunc="median"
).round(0)

plt.figure(figsize=(10, 6))
ax = sns.heatmap(pivot, annot=True, fmt=".0f", cmap="Blues", cbar_kws={"label":"Median price (USD)"})
ax.set_xlabel("City"); ax.set_ylabel("Room Type")
ax.set_title("Median Airbnb Price (USD) — by Room Type and City")
plt.tight_layout()


# RIDGELINE
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns

df = airbnb.copy()
price_col = "price_usd" if "price_usd" in df.columns else "price"
df = df[["city", price_col]].dropna()
df = df[df[price_col] > 0]
xmax = min(1000, df[price_col].quantile(0.995))

# order by median price for a nice gradient
order = (df.groupby("city")[price_col].median().sort_values().index.tolist())
n = len(order)

fig, axes = plt.subplots(n, 1, figsize=(10, 1.1*n), sharex=True)
if n == 1: axes = [axes]
x = np.linspace(0, xmax, 512)
for ax, city in zip(axes, order):
    sub = df.loc[df["city"]==city, price_col]
    sns.kdeplot(sub.clip(0, xmax), ax=ax, bw_method="scott",
                fill=True, linewidth=1.2, color="#6baed6", alpha=0.85, clip=(0, xmax))
    ax.set_yticks([]); ax.set_ylabel(""); ax.set_xlim(0, xmax)
    ax.set_title(city, loc="left", fontsize=11, weight="bold")
    ax.grid(axis="x", alpha=0.2, ls="--")
axes[-1].set_xlabel("Price (USD)")
fig.suptitle("Ridgeline: Price Densities by City", y=0.99, fontsize=14, weight="bold")
fig.tight_layout()

#PAIRWISE DISTRIBUTION HEATMAP
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
from scipy.stats import ks_2samp

# Build KS distance matrix (log(price) is more shape-sensitive)
df = airbnb[['city','price_usd']].dropna()
df = df[df.price_usd > 0]
cities  = sorted(df.city.unique())
samples = {c: np.log(df.loc[df.city==c, 'price_usd']).values for c in cities}

M = pd.DataFrame(index=cities, columns=cities, dtype=float)
for c1 in cities:
    for c2 in cities:
        M.loc[c1, c2] = ks_2samp(samples[c1], samples[c2]).statistic

# --- Blue heatmap ---
plt.figure(figsize=(9,7))
ax = sns.heatmap(
    M, cmap="Blues", vmin=0, vmax=float(M.values.max()),
    cbar_kws={'label':'KS distance'}, annot=False, square=True, linewidths=.5
)

# Contrast-aware annotations (black on light, white on dark)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = float(M.iloc[i, j])
        ax.text(
            j + 0.5, i + 0.5, f"{v:.2f}",
            ha="center", va="center",
            color=("black" if v < 0.18 else "white"),  # tweak threshold if needed
            fontsize=11, fontweight="bold"
        )

plt.title("How Different Are City Price Distributions? (KS distance)", pad=12)
plt.xticks(rotation=0); plt.yticks(rotation=0)
plt.tight_layout()
# savefig_tight("ks_distance_heatmap_blue")  # optional if you have this helper
plt.show()


#INEQAUALITY ( LORENZ CURVES + GINI BARS )
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt

def gini(x):
    x = np.asarray(x, float)
    x = x[x>0]; 
    if x.size == 0: return np.nan
    x.sort()
    n = x.size
    cum = np.cumsum(x)
    return 1 - 2*np.sum(cum)/(n*cum[-1]) + 1/n

df = airbnb[['city','price_usd']].dropna()
df = df[df.price_usd > 0]

# Lorenz
plt.figure(figsize=(11,5))
ax = plt.subplot(1,2,1)
for city, sub in df.groupby('city'):
    x = np.sort(sub.price_usd.values)
    x = x / x.sum()
    L = np.r_[0, np.cumsum(x)]
    p = np.linspace(0,1,len(L))
    ax.plot(p, L, lw=2, label=city)
ax.plot([0,1],[0,1], ls='--', c='k', lw=1)
ax.set_title("Lorenz Curves by City"); ax.set_xlabel("Population share"); ax.set_ylabel("Income share")
ax.grid(alpha=.25, ls="--"); ax.legend(fontsize=9)

# Gini bars
g = (df.groupby('city')['price_usd'].apply(gini)
       .sort_values(ascending=False))
ax2 = plt.subplot(1,2,2)
bars = ax2.bar(g.index, g.values)
ax2.set_ylim(0,1); ax2.set_title("Price Inequality (Gini) by City")
for b,v in zip(bars, g.values):
    ax2.text(b.get_x()+b.get_width()/2, v+0.02, f"{v:.2f}", ha='center', color='black', weight='bold')
plt.tight_layout()

#NEIGHBOURHOOD ADJUST EFFECTS 
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
import statsmodels.formula.api as smf

def neighbourhood_adjusted_plot(city, top=10):
    cols = {'neighbourhood','neighbourhood_cleansed'}
    nb_col = next((c for c in cols if c in airbnb.columns), None)
    if nb_col is None:
        print("No neighbourhood column found."); return
    sub = airbnb.loc[airbnb.city==city, [nb_col,'room_type','price_usd']].dropna()
    if sub.empty: 
        print(f"No data for {city}"); return
    sub['log_price'] = np.log(sub['price_usd'])

    # control for room_type only (fast & robust)
    has_room = 'room_type' in sub.columns and sub['room_type'].nunique()>1
    formula = 'log_price ~ C(room_type)' if has_room else 'log_price ~ 1'
    m = smf.ols(formula, data=sub).fit()
    sub['resid'] = m.resid

    eff = (sub.groupby(nb_col)['resid']
              .agg(['mean','size']).rename(columns={'mean':'adj_effect','size':'n'}))
    eff = eff[eff['n']>=30]  # stability
    if eff.empty: 
        print("No neighbourhood with n>=30."); return
    eff = eff.sort_values('adj_effect')
    show = pd.concat([eff.head(top), eff.tail(top)])

    plt.figure(figsize=(8.5,6))
    y = show.index
    x = show['adj_effect']
    ax = sns.scatterplot(x=x, y=y, s=60, color="#2c7fb8")
    for yi, xi, ni in zip(y, x, show['n']):
        plt.plot([0, xi], [yi, yi], color="#2c7fb8", lw=2)
        plt.text(xi, yi, f"  n={ni}", va='center', color='black')
    plt.axvline(0, ls='--', c='k', lw=1)
    plt.xlabel("Adjusted effect on log price (vs. city mean, room-type controlled)")
    plt.ylabel("Neighbourhood")
    plt.title(f"{city}: Neighbourhood Price Effects (Top/Bottom {top})")
    plt.tight_layout()

# Example:
neighbourhood_adjusted_plot("New York", top=10)
neighbourhood_adjusted_plot("London", top=10)

#DECILE PROFILES ( WHICH IS EXPENSIVE IN WHICH PART OF CITY)
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt

qs = np.arange(0.1, 1.0, 0.1)
prof = (airbnb[['city','price_usd']].dropna()
        .groupby('city')['price_usd']
        .quantile(qs).unstack().rename(columns=lambda q: f"P{int(q*100)}"))

plt.figure(figsize=(11,6))
for city,row in prof.iterrows():
    plt.plot(prof.columns, row.values, marker='o', label=city)
plt.ylabel("Price (USD)"); plt.xlabel("Quantile")
plt.title("Price Decile Profiles by City")
plt.grid(alpha=.25, ls="--"); plt.legend()
plt.tight_layout()

#Entire summary statistics 
TABLE_DIR = Path("outputs/tables"); TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR   = Path("outputs/figs");   FIG_DIR.mkdir(parents=True, exist_ok=True)

CITY_COL  = "city"
PRICE_COL = "price_usd"

_df = airbnb.copy()                                      # <- single underscore
_df[PRICE_COL] = pd.to_numeric(_df[PRICE_COL], errors="coerce")
_df = _df.dropna(subset=[CITY_COL, PRICE_COL]).copy()
_df = _df[_df[PRICE_COL] > 0].copy()

print(_df[[CITY_COL, PRICE_COL]].head())

def kurtosis_fisher_unbiased(x: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce").dropna()
    n = x.size
    if n < 4: return np.nan
    m  = x.mean()
    v  = ((x - m)**2).sum() / (n - 1)
    m4 = ((x - m)**4).sum() / (n - 1)
    g2 = m4/(v**2) - 3.0
    return ((n-1)/((n-2)*(n-3))) * ((n+1)*g2 + 6)

g = _df.groupby(CITY_COL)[PRICE_COL]
city_tab = g.agg(
    N="size",
    Mean="mean",
    Median="median",
    Std=lambda s: s.std(ddof=1),
    CV=lambda s: s.std(ddof=1)/s.mean(),
    Min="min",
    P25=lambda s: s.quantile(0.25),
    P75=lambda s: s.quantile(0.75),
    IQR=lambda s: s.quantile(0.75)-s.quantile(0.25),
    Skew=lambda s: s.skew()
).sort_index()
city_tab["Kurtosis"] = _df.groupby(CITY_COL)[PRICE_COL].apply(kurtosis_fisher_unbiased)
city_tab = city_tab.round(2)

# Save CSV + styled HTML
city_tab.to_csv(TABLE_DIR/"city_price_summary.csv")
styled = (city_tab.style
          .format({c:"${:,.0f}" for c in ["Mean","Median","Std","Min","P25","P75","IQR"]})
          .format({"CV":"{:.2f}","Skew":"{:.2f}","Kurtosis":"{:.2f}"})
          .set_caption("City-level Airbnb Price Summary (USD)")
         )
(Path(TABLE_DIR/"city_price_summary.html")).write_text(styled.to_html(), encoding="utf-8")

city_tab

def table_figure(df: pd.DataFrame, title: str, out_name: str, font_size=12, row_height=0.45, col_width=1.5):
    # Make everything strings with formatting
    num_fmt_money = {"Mean","Median","Std","Min","P25","P75","IQR"}
    df_disp = df.copy()
    for c in df_disp.columns:
        if c in num_fmt_money:
            df_disp[c] = df_disp[c].map(lambda v: "" if pd.isna(v) else f"${v:,.0f}")
        elif c in {"CV","Skew","Kurtosis"}:
            df_disp[c] = df_disp[c].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
        else:
            df_disp[c] = df_disp[c].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")

    n_rows, n_cols = df_disp.shape
    fig_w = max(8, col_width*(n_cols+1))
    fig_h = max(2.5, row_height*(n_rows+2))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=160)
    ax.axis("off")
    ax.set_title(title, fontweight="bold", fontsize=14, pad=12)

    table = ax.table(cellText=df_disp.values,
                     rowLabels=df_disp.index.tolist(),
                     colLabels=df_disp.columns.tolist(),
                     loc="center",
                     cellLoc="center",
                     rowLoc="center")

    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1, 1.2)

    # Header styling
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#e6eef8")
            cell.set_edgecolor("#b8cbe3")
            cell.set_linewidth(0.8)
            cell.set_text_props(weight="bold")
        else:
            cell.set_edgecolor("#d0d7e2")
            cell.set_linewidth(0.6)

    out_path = FIG_DIR / f"{out_name}.png"
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.show()
    print("Saved figure:", out_path.resolve())

table_figure(
    city_tab[["N","Mean","Median","Std","CV","Min","P25","P75","IQR","Skew","Kurtosis"]],
    title="Table — City-level Airbnb Price Summary (USD)",
    out_name="city_price_summary_table_fig",
    font_size=11
)

if "room_type" in _df.columns:
    room_price = (_df.groupby(["room_type", CITY_COL])[PRICE_COL]
                    .mean().unstack(CITY_COL).round(2))
    room_price.to_csv(TABLE_DIR/"room_type_by_city_mean_price.csv")

    table_figure(room_price, 
                 title="Table — Mean Price (USD) by Room Type and City",
                 out_name="room_type_by_city_mean_price_table",
                 font_size=11)

if "room_type" in _df.columns:
    share = pd.crosstab(_df[CITY_COL], _df["room_type"], normalize="index")*100
    share = share.round(1)
    share.to_csv(TABLE_DIR/"room_type_share_by_city.csv")

    table_figure(share,
                 title="Table — Room-type Composition by City (%)",
                 out_name="room_type_share_by_city_table",
                 font_size=11)

def table_figure(df: pd.DataFrame, title: str, out_name: str,
                 font_size=12, row_height=0.45, col_width=1.5):
    import matplotlib.pyplot as plt
    TABLE_FIG_DIR = Path("outputs/figs"); TABLE_FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Format copy
    money_cols = {"Mean","Median","Std","Min","P25","P75","IQR"}
    int_cols   = {"N"}
    shape_cols = {"CV","Skew","Kurtosis"}

    df_disp = df.copy()
    for c in df_disp.columns:
        if c in money_cols:
            df_disp[c] = pd.to_numeric(df_disp[c], errors="coerce").map(
                lambda v: "" if pd.isna(v) else f"${v:,.0f}"
            )
        elif c in int_cols:
            df_disp[c] = pd.to_numeric(df_disp[c], errors="coerce").map(
                lambda v: "" if pd.isna(v) else f"{int(round(v)):,}"
            )
        elif c in shape_cols:
            df_disp[c] = pd.to_numeric(df_disp[c], errors="coerce").map(
                lambda v: "" if pd.isna(v) else f"{v:.2f}"
            )
        else:  # fallback
            df_disp[c] = pd.to_numeric(df_disp[c], errors="coerce").map(
                lambda v: "" if pd.isna(v) else f"{v:.2f}"
            )

    n_rows, n_cols = df_disp.shape
    fig_w = max(7.5, col_width*(n_cols+1))
    fig_h = max(2.5, row_height*(n_rows+2))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=200)
    ax.axis("off")
    ax.set_title(title, fontweight="bold", fontsize=14, pad=12)

    table = ax.table(cellText=df_disp.values,
                     rowLabels=df_disp.index.tolist(),
                     colLabels=df_disp.columns.tolist(),
                     loc="center",
                     cellLoc="center",
                     rowLoc="center")

    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1, 1.2)

    # style header / grid
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#e6eef8")
            cell.set_edgecolor("#b8cbe3")
            cell.set_linewidth(0.8)
            cell.set_text_props(weight="bold")
        else:
            cell.set_edgecolor("#d0d7e2")
            cell.set_linewidth(0.6)

    out_path = TABLE_FIG_DIR / f"{out_name}.png"
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.show()
    print("Saved figure:", out_path.resolve())

# --- choose columns for each table
cols_A = ["N","Mean","Median","Min","P25","P75","IQR"]         # size & location
cols_B = ["Std","CV","Skew","Kurtosis"]                        # dispersion & shape

tab_A = city_tab[cols_A].copy()
tab_B = city_tab[cols_B].copy()

# Save CSV
TABLE_DIR = Path("outputs/tables"); TABLE_DIR.mkdir(parents=True, exist_ok=True)
tab_A.to_csv(TABLE_DIR/"city_price_summary_A.csv")
tab_B.to_csv(TABLE_DIR/"city_price_summary_B.csv")

# Save styled HTML (optional for the report appendix)
tab_A.style.set_caption("City Airbnb Price Summary — A: Size & Location (USD)") \
            .format({"Mean":"${:,.0f}","Median":"${:,.0f}","Min":"${:,.0f}",
                     "P25":"${:,.0f}","P75":"${:,.0f}","IQR":"${:,.0f}",
                     "N":"{:,.0f}","CV":"{:.2f}"}) \
            .to_html(TABLE_DIR/"city_price_summary_A.html")

tab_B.style.set_caption("City Airbnb Price Summary — B: Dispersion & Shape") \
            .format({"Std":"${:,.0f}","CV":"{:.2f}","Skew":"{:.2f}","Kurtosis":"{:.2f}"}) \
            .to_html(TABLE_DIR/"city_price_summary_B.html")

# Render each as a high-DPI figure with the table embedded
table_figure(tab_A, "Table A — City Airbnb Price Summary: Size & Location (USD)",
             "city_price_summary_A_table", font_size=11)

table_figure(tab_B, "Table B — City Airbnb Price Summary: Dispersion & Shape",
             "city_price_summary_B_table", font_size=11)


