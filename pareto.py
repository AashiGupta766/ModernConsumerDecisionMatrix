import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

# Load cleaned data
df = pd.read_csv("Cleaned_Consumer_Decision_Data.csv")
spend_data = df['Monthly_Spend_Midpoint'].dropna()

# Sort spending in descending order
sorted_spend = spend_data.sort_values(ascending=False).values

# Calculate cumulative metrics
total_spend = sorted_spend.sum()
cumulative_spend = np.cumsum(sorted_spend)
cumulative_spend_pct = (cumulative_spend / total_spend) * 100

# Identify top 20% users
total_users = len(sorted_spend)
top_20_idx = int(0.2 * total_users)
top_20_spend_pct = cumulative_spend_pct[top_20_idx - 1] 

print(f"Total Users: {total_users}")
print(f"Top 20% Users ({top_20_idx} users) account for: {top_20_spend_pct:.2f}% of total spending.")

# --- PLOT PARETO CHART ---
fig, ax1 = plt.subplots(figsize=(10, 6))

# Bar chart for individual spending
ax1.bar(range(total_users), sorted_spend, color='C0', alpha=0.7)
ax1.set_xlabel('Users (Sorted by Spending)')
ax1.set_ylabel('Monthly Spending (INR)', color='C0')

# Line chart for cumulative percentage
ax2 = ax1.twinx()
ax2.plot(range(total_users), cumulative_spend_pct, color='C1', marker='', linewidth=2)
ax2.set_ylabel('Cumulative % of Total Spending', color='C1')
ax2.yaxis.set_major_formatter(PercentFormatter())

# Add reference lines for Top 20%
ax1.axvline(x=top_20_idx, color='red', linestyle='--', label='Top 20% Users')
ax2.axhline(y=top_20_spend_pct, color='red', linestyle=':')

plt.title('Pareto Analysis: Consumer Spending (80-20 Rule)')
ax1.legend(loc='center right')
plt.savefig('pareto_chart.png')