import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy import stats

#Read and inspect the data
cars = pd.read_excel("Car Details.xlsx")
print("Shape:", cars.shape)
print("Missing values per column:")
print(cars.isna().sum())

#Data cleaning
#Remove duplicate rows
print("Duplicate rows:", cars.duplicated().sum())
cars = cars.drop_duplicates()

#Remove cars with a price of zero
print("Cars with zero price:", (cars["Price"] == 0).sum())
cars = cars[cars["Price"] > 0].copy()

#Engine ("1198 cc") and Max Power ("87 bhp @ 6000 rpm") are text: extract the number
cars["Engine"] = pd.to_numeric(cars["Engine"].astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce")
cars["Max Power"] = pd.to_numeric(cars["Max Power"].astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce")

#Make sure the other numeric variables are numeric
for col in ["Year", "Kilometer", "Seating Capacity", "Fuel Tank Capacity"]:
    cars[col] = pd.to_numeric(cars[col], errors="coerce")

#Check for outliers in Price
q1, q3 = cars["Price"].quantile([0.25, 0.75])
iqr = q3 - q1
n_out = ((cars["Price"] < q1 - 1.5 * iqr) | (cars["Price"] > q3 + 1.5 * iqr)).sum()
print("Price outliers (1.5*IQR rule):", n_out)

#Descriptive statistics for Price
p = cars["Price"]
print("Descriptive statistics for Price (full cleaned data):")
print("n        :", p.count())
print("Mean     :", p.mean())
print("Median   :", p.median())
print("Std Dev  :", p.std())
print("Variance :", p.var())
print("Min      :", p.min())
print("Max      :", p.max())

#Histogram of Price
plt.figure(figsize=(8, 5))
plt.hist(cars["Price"] / 1000000, bins=20, edgecolor="black")
plt.title("Distribution of Used Car Prices")
plt.xlabel("Price (Millions of Rupees)")
plt.ylabel("Number of Cars")
plt.savefig("fig1_price_histogram.png", dpi=200, bbox_inches="tight")
plt.show()

#Scatter plot: Year vs Price
plt.figure(figsize=(8, 5))
plt.scatter(cars["Year"], cars["Price"] / 1000000, alpha=0.5)
plt.title("Car Year vs Selling Price")
plt.xlabel("Year of Manufacture")
plt.ylabel("Price (Millions of Rupees)")
plt.savefig("fig2_year_vs_price.png", dpi=200, bbox_inches="tight")
plt.show()

#Correlation analysis
correlation = cars.corr(numeric_only=True)
print("Correlation with Price:")
print(correlation["Price"].sort_values(ascending=False))
r, r_p = stats.pearsonr(cars["Year"], cars["Price"])
print("Pearson r (Year, Price):", r, "p-value:", r_p)

#Filtered subset: cars from 2015 or later
filtered_cars = cars[cars["Year"] >= 2015].copy()
print("Original dataset:", cars.shape)
print("Filtered dataset:", filtered_cars.shape)
print("Price comparison (full vs filtered):")
print(pd.DataFrame({"Full": cars["Price"].describe(), "Year>=2015": filtered_cars["Price"].describe()}))

#Regression data
reg_vars = ["Price", "Year", "Kilometer", "Engine", "Max Power", "Seating Capacity", "Fuel Tank Capacity"]
regression_data = filtered_cars[reg_vars].dropna()
print("Regression dataset size:", regression_data.shape)

#Initial multiple linear regression (alpha = 0.05)
predictors = ["Year", "Kilometer", "Engine", "Q('Max Power')", "Q('Seating Capacity')", "Q('Fuel Tank Capacity')"]
model = smf.ols("Price ~ " + " + ".join(predictors), data=regression_data).fit()
print("Initial Regression Model:")
print(model.summary())

#Backward elimination: drop the highest p-value above 0.05
step = 1
while len(predictors) > 2:
    pvals = model.pvalues.drop("Intercept")
    if pvals.max() <= 0.05:
        break
    worst = pvals.idxmax()
    print(f"Step {step}: removing {worst} (p = {pvals.max():.4f})")
    predictors.remove(worst)
    model = smf.ols("Price ~ " + " + ".join(predictors), data=regression_data).fit()
    step += 1

#Final model
final_model = model
print("Final Regression Model:")
print("Coefficients:\n", final_model.params)
print("Standard Errors:\n", final_model.bse)
print("T-Statistics:\n", final_model.tvalues)
print("P-Values:\n", final_model.pvalues)
print("F-Statistic:", final_model.fvalue, " p-value:", final_model.f_pvalue)
print("R-Squared:", final_model.rsquared)

#ANOVA table
regression_ss = final_model.ess
residual_ss = final_model.ssr
total_ss = final_model.centered_tss
regression_df = final_model.df_model
residual_df = final_model.df_resid
total_df = regression_df + residual_df
regression_ms = regression_ss / regression_df
residual_ms = residual_ss / residual_df

anova_table = pd.DataFrame({
    "Source": ["Regression", "Residual", "Total"],
    "Degrees of Freedom": [regression_df, residual_df, total_df],
    "Sum of Squares": [regression_ss, residual_ss, total_ss],
    "Mean Squares": [regression_ms, residual_ms, np.nan],
    "F-Statistic": [final_model.fvalue, np.nan, np.nan],
    "p-value": [final_model.f_pvalue, np.nan, np.nan]
})
print(anova_table)

#Correlation among final predictors (multicollinearity check)
pred_names = [c.replace("Q('", "").replace("')", "") for c in predictors]
print("Correlation among final predictors:")
print(regression_data[pred_names].corr())