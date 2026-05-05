import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv("Consumer Decision Matrix (Data).xlsx - Form Responses 1.csv")

# 1. Quality Control Filter 
# (Filtering out those who failed the attention check)
qc_col = 'For quality control, please select “Somewhat agree” for this question'
df = df[df[qc_col] == 'Somewhat agree']

# 2. Convert Categorical Ranges to Numerical Midpoints
purchase_mapping = {
    'Less than 500': 250,
    '500-1500': 1000,
    '1500-3000': 2250,
    '3000-5000': 4000,
    '5000 and above': 6000
}
spend_col = 'How much do you typically spend per purchase (INR)?'
df['Spend_Per_Purchase_Midpoint'] = df[spend_col].map(purchase_mapping)

monthly_mapping = {
    'Less than 1,000': 500,
    '1000-2000': 1500,
    '2000-5000': 3500,
    '5000-10000': 7500,
    '10000 or more': 12000
}
month_col = 'Approximately how much do you spend online per month (INR) on non-grocery items?'
df['Monthly_Spend_Midpoint'] = df[month_col].map(monthly_mapping)

# 3. Convert Yes/No responses to Binary (1/0)
yes_no_mapping = {'Yes': 1, 'No': 0}
df['COD_Preference_Binary'] = df['Do you prefer COD for safety over UPI?'].map(yes_no_mapping)
df['Trust_Unknown_Brands_Binary'] = df['Do you trust unknown brands with high ratings?'].map(yes_no_mapping)

# 4. Handle Missing Values
# Filling missing text values with "Unknown" to preserve data integrity
df.fillna("Unknown", inplace=True)

# Save the cleaned dataset for modeling
df.to_csv("Cleaned_Consumer_Decision_Data.csv", index=False)