import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# ===============================
# LOAD DATA
# ===============================
df = pd.read_csv(r"C:\Users\Mritunjay\Downloads\prob_project\Cleaned_Consumer_Decision_Data.csv")

# Fix column names
df.columns = df.columns.str.strip()

# ===============================
# USE ALREADY CLEAN COLUMNS (IMPORTANT)
# ===============================

df = df[[
    'Monthly_Spend_Midpoint',
    'Spend_Per_Purchase_Midpoint',
    'When choosing a product, how important is price?',
    'How important are product ratings & reviews?',
    'How important is the brand / brand reputation?',
    'How important is a discount or sale before buying?',
    'Minimum discount needed for you to switch brands?',
    'COD_Preference_Binary',
    'Trust_Unknown_Brands_Binary'
]].copy()

# Rename
df.columns = [
    'Monthly_spend',
    'Spend_per_purchase',
    'Price_importance',
    'Rating_importance',
    'Brand_importance',
    'Discount_importance',
    'Switch_discount',
    'COD',
    'Trust_unknown'
]

# ===============================
# CHECK DATA (VERY IMPORTANT)
# ===============================
print("\nSwitch_discount stats:")
print(df['Switch_discount'].describe())

# Remove ONLY rows where target is missing
df = df[df['Switch_discount'].notna()].copy()

# ===============================
# TARGET VARIABLE
# ===============================

threshold = df['Switch_discount'].median()
print("\nSwitch threshold:", threshold)

df['Will_switch'] = (df['Switch_discount'] <= threshold).astype(int)

# ===============================
# FEATURES
# ===============================

X = df.drop(['Switch_discount', 'Will_switch'], axis=1)
y = df['Will_switch']

# ===============================
# TRAIN TEST SPLIT
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# LOGISTIC REGRESSION
# ===============================

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train_scaled, y_train)

y_pred = log_model.predict(X_test_scaled)

print("\n===== LOGISTIC REGRESSION =====")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ===============================
# RANDOM FOREST
# ===============================

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

print("\n===== RANDOM FOREST =====")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

# ===============================
# FEATURE IMPORTANCE
# ===============================

importance = pd.Series(rf_model.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False)

print("\nFeature Importance:")
print(importance)

importance.plot(kind='bar')
plt.title("Feature Importance")
plt.show()

# ===============================
# SIMULATION
# ===============================

print("\n===== SIMULATION =====")

sample = X.iloc[0:1]   # keep as dataframe

print("\nOriginal sample:")
print(sample)

# simulate increase
sample_mod = sample.copy()
sample_mod['Discount_importance'] += 1

orig_prob = log_model.predict_proba(scaler.transform(sample))[0][1]
new_prob = log_model.predict_proba(scaler.transform(sample_mod))[0][1]

print("\nOriginal switch probability:", round(orig_prob, 3))
print("After increasing discount importance:", round(new_prob, 3))