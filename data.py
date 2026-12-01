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
cars = cars.drop_duplicates()

#histogram of Price
plt.figure(figsize=(8, 5))
plt.hist(cars["Price"] / 1000000, bins=20, edgecolor="black")

plt.title("Distribution of Car Prices")
plt.xlabel("Price (Millions)")
plt.ylabel("Number of Cars")
plt.show()

#scatter plot of year vs selling price
plt.figure(figsize=(8, 5))

plt.scatter(cars["Year"], cars["Price"])

plt.title("Car Year vs Selling Price")
plt.xlabel("Year")
plt.ylabel("Selling Price")

plt.show()