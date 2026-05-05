import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt

# Load cleaned data
df = pd.read_csv("Cleaned_Consumer_Decision_Data.csv")

# --- STEP 6: HYPOTHESIS TESTING ---

# H1: Price vs Brand Correlation (Spearman for ordinal 1-5 data)
price_col = 'When choosing a product, how important is price?'
brand_col = 'How important is the brand / brand reputation? '
corr_pb, p_pb = stats.spearmanr(df[price_col], df[brand_col])
print(f"H1 (Price vs Brand): r = {corr_pb:.3f}, p-value = {p_pb:.4e}")

# H2: Discount vs Waiting for Sales
discount_col = 'How important is a discount or sale before buying?'
wait_col = 'I wait for sales before purchasing'
corr_dw, p_dw = stats.spearmanr(df[discount_col], df[wait_col])
print(f"H2 (Discount vs Wait for Sales): r = {corr_dw:.3f}, p-value = {p_dw:.4e}")


# --- STEP 7: SEGMENTATION ---

# Segment Function
def assign_segment(val):
    if val <= 1500: return '1. Low Spender'
    elif val <= 3500: return '2. Medium Spender'
    else: return '3. High Spender'

df['Spend_Segment'] = df['Monthly_Spend_Midpoint'].apply(assign_segment)

# Calculate conditional means for behavioral traits
segment_cols = [price_col, brand_col, 'How important are product ratings & reviews?']
segment_profile = df.groupby('Spend_Segment')[segment_cols].mean()
segment_profile.columns = ['Price', 'Brand', 'Ratings']

print("\nBehavioral Profiles by Segment:")
print(segment_profile)

# Plotting
segment_profile.plot(kind='bar', figsize=(10, 6), colormap='Set2', edgecolor='black')
plt.title('Consumer Behavioral Profiles by Spending Segment')
plt.ylabel('Average Importance (1-5 Scale)')
plt.xticks(rotation=0)
plt.savefig('segmentation_profile.png')