import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned data
df = pd.read_csv("Cleaned_Consumer_Decision_Data.csv")

# --- 1. UTILITY COEFFICIENTS (Importance Means) ---
importance_cols = {
    'Price': 'When choosing a product, how important is price?',
    'Ratings/Reviews': 'How important are product ratings & reviews?',
    'Brand/Reputation': 'How important is the brand / brand reputation? ',
    'Delivery Speed': 'How important is delivery speed?',
    'Return Policy': 'How important is a flexible return policy or warranty?',
    'Discounts/Sales': 'How important is a discount or sale before buying?'
}

importance_means = {key: df[col].mean() for key, col in importance_cols.items()}
importance_df = pd.DataFrame(list(importance_means.items()), columns=['Factor', 'Average Importance'])
importance_df = importance_df.sort_values(by='Average Importance', ascending=False)
print(importance_df)

# Plot Utility Factors
plt.figure(figsize=(12, 5))
sns.barplot(x='Average Importance', y='Factor', data=importance_df, palette='viridis')
plt.title('Consumer Decision Factors: Utility Weightings')
plt.savefig('decision_factors_importance.png')

# --- 2. EMPIRICAL CHOICE PROBABILITIES ---
choice_cols = [col for col in df.columns if 'Which product will you choose' in col]

# Flatten choices to calculate P(j)
all_choices = df[choice_cols].values.flatten()
choice_counts = pd.Series(all_choices).value_counts().sort_index()
choice_probs = choice_counts / len(all_choices)

print("Empirical Probabilities:")
for choice, prob in choice_probs.items():
    print(f"Option {int(choice)}: {prob*100:.2f}%")

# Plot Choice Probabilities
plt.figure(figsize=(8, 5))
sns.barplot(x=[f"Option {int(c)}" for c in choice_probs.index], y=choice_probs.values * 100, palette='Set2')
plt.title('Overall Empirical Choice Probabilities')
plt.savefig('choice_probabilities.png')