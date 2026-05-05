import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Load cleaned data
df = pd.read_csv("Cleaned_Consumer_Decision_Data.csv")
spend_data = df['Monthly_Spend_Midpoint'].dropna()

# --- STEP 2: EDA ---
print(f"Mean Spending: INR {spend_data.mean():.2f}")
print(f"Median Spending: INR {spend_data.median():.2f}")
print(f"Variance: {spend_data.var():.2f}")

# --- STEP 3: LOG-NORMAL ANALYSIS ---
# Apply Transformation Y = ln(X)
log_spend_data = np.log(spend_data)

# Setup plots
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.histplot(spend_data, kde=True, color='blue', bins=10)
plt.title('Monthly Spending Distribution (Raw)')

plt.subplot(1, 2, 2)
sns.histplot(log_spend_data, kde=True, color='green', bins=10)
plt.title('Log-Transformed Spending Distribution')
plt.savefig('spending_distribution.png')

# Normality Tests on Log-Transformed Data
shapiro_stat, shapiro_p = stats.shapiro(log_spend_data)
print("Shapiro-Wilk Test: Stat={:.4f}, p-value={:.4e}".format(shapiro_stat, shapiro_p))

standardized_log = (log_spend_data - log_spend_data.mean()) / log_spend_data.std(ddof=1)
ks_stat, ks_p = stats.kstest(standardized_log, 'norm')
print("Kolmogorov-Smirnov Test: Stat={:.4f}, p-value={:.4e}".format(ks_stat, ks_p))