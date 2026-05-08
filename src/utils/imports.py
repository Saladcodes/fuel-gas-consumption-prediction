# src/utils/imports.py

"""
Centralized imports for the project
"""

# Data manipulation
import pandas as pd
import numpy as np
import statsmodels.api as sm

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Advanced visualization
import sweetviz as sv
import klib

# Time handling
import time
import datetime

# Warnings
import warnings
warnings.filterwarnings('ignore')

# Statistics
from scipy.stats import skew, norm

# PCA & Scaling
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Model interpretation
import shap
import lime
import lime.lime_tabular

# ML utilities
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score