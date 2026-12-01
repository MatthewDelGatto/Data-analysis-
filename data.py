# --- Import libraries ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

# --- Read the data ---
cars = pd.read_excel("Car Details.xlsx")

# --- Inspect the data ---
print(type(cars))
print(cars.shape)
print(cars.columns)
print(cars.head())
cars.info()

# --- Missing values per column ---
print(cars.isna().sum())

# --- Summary statistics ---
print(cars.describe())