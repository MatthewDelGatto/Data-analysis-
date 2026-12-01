
# --- Import libraries ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

#Read the data
cars = pd.read_excel("Car Details.xlsx")

#Inspect the data
print(type(cars))
print(cars.shape)
print(cars.columns)
print(cars.head())
cars.info()

#Missing values per column
print(cars.isna().sum())

#Summary statistics
print(cars.describe())

#Remove Duplicate Rows
print("Duplicate rows:", cars.duplicated().sum())
cars = cars.drop_duplicates()

#Remove cars with a price of zero
print("Cars with zero price:", (cars["Price"] == 0).sum())
cars = cars[cars["Price"] > 0].copy()

#Convert Engine and Max Power into numerical values
cars["Engine"] = pd.to_numeric(cars["Engine"].astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce")
cars["Max Power"] = pd.to_numeric(cars["Max Power"].astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce")

#Convert other variables into numerical values
cars["Year"] = pd.to_numeric(cars["Year"], errors="coerce")
cars["Kilometer"] = pd.to_numeric(cars["Kilometer"], errors="coerce")
cars["Seating Capacity"] = pd.to_numeric(cars["Seating Capacity"], errors="coerce")

#histogram of Price
plt.figure(figsize=(8, 5))
plt.hist(cars["Price"] / 1000000, bins=20, edgecolor="black")
plt.title("Distribution of Car Prices")
plt.xlabel("Price (Millions)")
plt.ylabel("Number of Cars")
plt.show()

#scatter plot of year vs selling price
plt.figure(figsize=(8, 5))
plt.scatter(cars["Year"], cars["Price"], alpha=0.5, label="Cars")
#Add the simple linear regression line (least squares fit)
year_data = cars[["Year", "Price"]].dropna()
slope, intercept = np.polyfit(year_data["Year"], year_data["Price"], 1)
year_range = np.linspace(year_data["Year"].min(), year_data["Year"].max(), 100)
plt.plot(year_range, intercept + slope * year_range, color="red", linewidth=2, label="Regression line")
plt.legend()
plt.title("Car Year vs Selling Price")
plt.xlabel("Year")
plt.ylabel("Price")
plt.show()

#Correlation between numerical variables
correlation = cars.corr(numeric_only=True)
print("Correlation Matrix:")
print(correlation)

#Correlation between independent variables and Price
print("Correlation with Price:")
print(correlation["Price"].sort_values(ascending=False))

#Create a filtered subset
filtered_cars = cars[cars["Year"] >= 2015].copy()

print("Original dataset:", cars.shape)
print("Filtered dataset:", filtered_cars.shape)
print("Filtered dataset statistics:")
print(filtered_cars.describe())

#Prepare data for regression
regression_data = filtered_cars[["Price", "Year", "Kilometer", "Engine", "Max Power", "Seating Capacity"]].dropna()

print("Regression dataset size:", regression_data.shape)

#Initial multiple linear regression model
initial_model = smf.ols("Price ~ Year + Kilometer + Engine + Q('Max Power') + Q('Seating Capacity')", data=regression_data).fit()

print("Initial Regression Model:")
print(initial_model.summary())

#Select variables for the final regression model
predictors = ["Year", "Kilometer", "Engine", "Q('Max Power')", "Q('Seating Capacity')"]
model = initial_model

#Remove variables with p-values above 0.05 until at least two predictors remain
while len(predictors) > 2 and model.pvalues.drop("Intercept").max() > 0.05: predictors.remove(model.pvalues.drop("Intercept").idxmax().replace("Q('Max Power')", "Q('Max Power')").replace("Q('Seating Capacity')", "Q('Seating Capacity')")); model = smf.ols("Price ~ " + " + ".join(predictors), data=regression_data).fit()

#Final multiple linear regression model
final_model = model

print("Final Regression Model:")
print(final_model.summary())

#Display final model coefficients
print("Final Model Coefficients:")
print(final_model.params)

#Display standard errors
print("Standard Errors:")
print(final_model.bse)

#Display t-statistics
print("T-Statistics:")
print(final_model.tvalues)

#Display p-values
print("P-Values:")
print(final_model.pvalues)

#Display F-statistic and R-squared
print("F-Statistic:", final_model.fvalue)
print("R-Squared:", final_model.rsquared)

#Actual vs predicted price (points close to the red line = good fit)
fitted_values = final_model.fittedvalues
residuals = final_model.resid

plt.figure(figsize=(8, 5))
plt.scatter(fitted_values, regression_data["Price"], alpha=0.5)
line_limits = [regression_data["Price"].min(), regression_data["Price"].max()]
plt.plot(line_limits, line_limits, color="red", linewidth=2)
plt.title("Actual vs Predicted Price")
plt.xlabel("Predicted Price")
plt.ylabel("Actual Price")
plt.show()

#Residuals vs fitted values (should be a random cloud around 0)
plt.figure(figsize=(8, 5))
plt.scatter(fitted_values, residuals, alpha=0.5)
plt.axhline(0, color="red", linewidth=2)
plt.title("Residuals vs Fitted Values")
plt.xlabel("Fitted Price")
plt.ylabel("Residual")
plt.show()

#Normal Q-Q plot of residuals (points should follow the line)
sm.qqplot(residuals, line="s")
plt.title("Normal Q-Q Plot of Residuals")
plt.show()

#ANOVA table
print("ANOVA Table:")
print(anova_lm(final_model))

#Overall regression ANOVA table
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
    "F-Statistic": [final_model.fvalue, np.nan, np.nan]
})

print(anova_table)
