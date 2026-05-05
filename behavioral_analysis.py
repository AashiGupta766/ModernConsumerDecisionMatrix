import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned data
df = pd.read_csv("Cleaned_Consumer_Decision_Data.csv")

# 1. Risk Aversion
cod_pref_pct = df['COD_Preference_Binary'].mean() * 100
print(f"Prefers COD (Risk Averse): {cod_pref_pct:.1f}%")

# 2. Brand Switching
discount_col = 'Minimum discount needed for you to switch brands?'
avg_switch = df[discount_col].mean() * 100
print(f"Average discount to switch: {avg_switch:.1f}%")

# Plotting
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].pie([cod_pref_pct, 100-cod_pref_pct], labels=['COD', 'UPI'], autopct='%1.1f%%')
axes[0].set_title('Risk Aversion')

sns.histplot(df[discount_col] * 100, bins=10, kde=True, ax=axes[1])
axes[1].axvline(avg_switch, color='red', linestyle='dashed')
axes[1].set_title('Minimum Discount to Switch Brands')
plt.savefig('behavioral_biases.png')