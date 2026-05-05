import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm

# ===============================
# SETTINGS
# ===============================

ALPHA = 0.05
FILE_PATH = "C:/Users/Mritunjay/Downloads/prob_project/Cleaned_Consumer_Decision_Data.csv"

# ===============================
# HELPER FUNCTIONS
# ===============================

def interpret_p(p, alpha=ALPHA):
    if pd.isna(p):
        return "Test could not be completed"
    return "Reject H0 (Significant)" if p < alpha else "Fail to Reject H0 (Not Significant)"

def print_test_header(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

def convert_range(x):
    """
    Converts spend range text into numeric approximate values.
    Works for strings like:
    - Less than 1,000
    - 1000-2000
    - 2000-5000
    - 5000-10000
    - 10000 or more
    """
    if pd.isna(x):
        return np.nan

    if isinstance(x, (int, float, np.integer, np.floating)):
        return x

    s = str(x).replace(",", "").lower().strip()

    if "less than" in s:
        nums = [int(n) for n in ''.join(ch if ch.isdigit() else ' ' for ch in s).split() if n.isdigit()]
        return nums[0] / 2 if nums else 500

    if "or more" in s or "+" in s:
        nums = [int(n) for n in ''.join(ch if ch.isdigit() else ' ' for ch in s).split() if n.isdigit()]
        return nums[0] * 1.2 if nums else 12000

    if "-" in s:
        parts = s.split("-")
        nums = []
        for part in parts:
            digits = ''.join(ch if ch.isdigit() else ' ' for ch in part).split()
            if digits:
                nums.append(int(digits[0]))
        if len(nums) == 2:
            return (nums[0] + nums[1]) / 2

    # fallback: try to extract a number
    digits = ''.join(ch if ch.isdigit() else ' ' for ch in s).split()
    if digits:
        return float(digits[0])

    return np.nan

def chi_test(df, col1, col2, name):
    table = pd.crosstab(df[col1], df[col2])
    if table.shape[0] < 2 or table.shape[1] < 2:
        print_test_header(name)
        print("Not enough categories to run chi-square test.")
        return

    chi2, p, dof, expected = stats.chi2_contingency(table)

    print_test_header(name)
    print("H0: No association between the two variables")
    print("H1: Significant association exists")
    print("Chi-square statistic:", round(chi2, 4))
    print("Degrees of freedom:", dof)
    print("p-value:", round(p, 6))
    print("Decision:", interpret_p(p))

def get_two_groups_for_spending(df, occupation_col="Occupation", spend_col="Monthly_spend"):
    """
    Tries to find student and worker groups by text.
    If exact labels do not exist, falls back to two most common groups.
    """
    occ_series = df[occupation_col].astype(str).str.lower()

    student_mask = occ_series.str.contains("student", na=False)
    worker_mask = occ_series.str.contains("worker|employ|job|professional|service|business", na=False)

    if student_mask.sum() > 0 and worker_mask.sum() > 0:
        return df.loc[student_mask, spend_col].dropna(), df.loc[worker_mask, spend_col].dropna(), "Student", "Worker"

    # fallback: use two most frequent groups
    top_groups = df[occupation_col].dropna().astype(str).value_counts().index.tolist()
    if len(top_groups) >= 2:
        g1, g2 = top_groups[0], top_groups[1]
        return (
            df[df[occupation_col].astype(str) == g1][spend_col].dropna(),
            df[df[occupation_col].astype(str) == g2][spend_col].dropna(),
            g1,
            g2,
        )

    return pd.Series(dtype=float), pd.Series(dtype=float), None, None

# ===============================
# LOAD DATA
# ===============================

df = pd.read_csv(FILE_PATH)
print_test_header("RAW DATA PREVIEW")
print(df.head())

# ===============================
# RENAME COLUMNS
# ===============================

df = df.rename(columns={
    "Approximately how much do you spend online per month (INR) on non-grocery items?": "Monthly_spend",
    "How much do you typically spend per purchase (INR)?": "Spend_per_purchase",
    "Which best describes you?": "Occupation",
    "Which city type do you live in?": "City_type",
    "When choosing a product, how important is price?": "Price_importance",
    "How important are product ratings & reviews?": "Rating_importance",
    "How important is the brand / brand reputation?": "Brand_importance",
    "How important is a discount or sale before buying?": "Discount_importance",
    "Minimum discount needed for you to switch brands?": "Switch_discount",
    "Do you prefer COD for safety over UPI?": "COD_preference",
    "Do you trust unknown brands with high ratings?": "Trust_unknown_brand",
    "Which product will you choose?": "Choice_1"
})

# Keep only columns that exist
needed_cols = [
    "Monthly_spend", "Spend_per_purchase", "Occupation", "City_type",
    "Price_importance", "Rating_importance", "Brand_importance",
    "Discount_importance", "Switch_discount", "COD_preference",
    "Trust_unknown_brand", "Choice_1"
]

missing_cols = [c for c in needed_cols if c not in df.columns]
if missing_cols:
    print_test_header("WARNING")
    print("These expected columns were not found in the dataset:")
    for c in missing_cols:
        print("-", c)

# ===============================
# CLEANING
# ===============================

# Drop rows with all-null in required fields
existing_needed = [c for c in needed_cols if c in df.columns]
df = df.dropna(subset=existing_needed).copy()

# Standardize text columns
for col in ["Occupation", "City_type", "Choice_1", "COD_preference", "Trust_unknown_brand"]:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip()

# Convert Yes/No to 1/0
if "COD_preference" in df.columns:
    df["COD_preference"] = df["COD_preference"].map({"Yes": 1, "No": 0})

if "Trust_unknown_brand" in df.columns:
    df["Trust_unknown_brand"] = df["Trust_unknown_brand"].map({"Yes": 1, "No": 0})

# Convert spend ranges to numeric
for col in ["Monthly_spend", "Spend_per_purchase", "Switch_discount"]:
    if col in df.columns:
        df[col] = df[col].apply(convert_range)

# Convert rating/importance columns to numeric if possible
numeric_like_cols = [
    "Price_importance", "Rating_importance", "Brand_importance",
    "Discount_importance"
]

for col in numeric_like_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Drop rows that became unusable after conversion
df = df.dropna(subset=[
    c for c in [
        "Monthly_spend", "Spend_per_purchase", "Occupation", "City_type",
        "Price_importance", "Rating_importance", "Brand_importance",
        "Discount_importance", "Switch_discount", "COD_preference",
        "Trust_unknown_brand", "Choice_1"
    ] if c in df.columns
]).copy()

# Encode categorical variables for models
if "Occupation" in df.columns:
    df["Occupation_code"] = df["Occupation"].astype("category").cat.codes

if "City_type" in df.columns:
    df["City_type_code"] = df["City_type"].astype("category").cat.codes

if "Choice_1" in df.columns:
    df["Choice_1_code"] = df["Choice_1"].astype("category").cat.codes

print_test_header("CLEANED DATA PREVIEW")
print(df.head())

# ===============================
# HYPOTHESIS TESTS
# ===============================

# H1 Price vs Choice
if "Price_importance" in df.columns and "Choice_1" in df.columns:
    chi_test(df, "Price_importance", "Choice_1", "H1: Price Importance vs Product Choice")

# H2 Rating vs Choice
if "Rating_importance" in df.columns and "Choice_1" in df.columns:
    chi_test(df, "Rating_importance", "Choice_1", "H2: Rating Importance vs Product Choice")

# H3 Brand vs Choice
if "Brand_importance" in df.columns and "Choice_1" in df.columns:
    chi_test(df, "Brand_importance", "Choice_1", "H3: Brand Importance vs Product Choice")

# H4 Student vs Worker Spending
if "Occupation" in df.columns and "Monthly_spend" in df.columns:
    students, workers, g1, g2 = get_two_groups_for_spending(df, "Occupation", "Monthly_spend")

    print_test_header("H4: Spending Comparison Between Two Occupation Groups")
    if g1 is not None and g2 is not None and len(students) > 1 and len(workers) > 1:
        t_stat, p_val = stats.ttest_ind(students, workers, equal_var=False, nan_policy="omit")
        print(f"Group 1: {g1}")
        print(f"Group 2: {g2}")
        print("H0: No difference in mean monthly spending")
        print("H1: A difference exists in mean monthly spending")
        print("t-statistic:", round(t_stat, 4))
        print("p-value:", round(p_val, 6))
        print("Decision:", interpret_p(p_val))
    else:
        print("Not enough valid occupation groups for t-test.")

# H5 City Type vs Spending
if "City_type" in df.columns and "Monthly_spend" in df.columns:
    print_test_header("H5: City Type vs Monthly Spending")
    print("H0: Mean spending is equal across city types")
    print("H1: At least one city type has a different mean spending")

    groups = [
        g["Monthly_spend"].dropna().values
        for _, g in df.groupby("City_type")
        if len(g["Monthly_spend"].dropna()) > 1
    ]

    if len(groups) >= 2:
        f_stat, p_val = stats.f_oneway(*groups)
        print("F-statistic:", round(f_stat, 4))
        print("p-value:", round(p_val, 6))
        print("Decision:", interpret_p(p_val))
    else:
        print("Not enough groups for ANOVA.")

# H6 Discount vs Switching
if "Discount_importance" in df.columns and "Switch_discount" in df.columns:
    print_test_header("H6: Discount Importance vs Switching Threshold")
    print("H0: No linear correlation between discount importance and switching discount")
    print("H1: Significant linear correlation exists")

    corr, p_val = stats.pearsonr(df["Discount_importance"], df["Switch_discount"])
    print("Correlation:", round(corr, 4))
    print("p-value:", round(p_val, 6))
    print("Decision:", interpret_p(p_val))

# H7 COD vs Trust
if "COD_preference" in df.columns and "Trust_unknown_brand" in df.columns:
    chi_test(df, "COD_preference", "Trust_unknown_brand", "H7: COD Preference vs Trust in Unknown Brands")

# H9 Log-normal test for spending
if "Monthly_spend" in df.columns:
    print_test_header("H9: Log-normality Test on Monthly Spend")
    print("H0: Log-transformed spending is normally distributed")
    print("H1: Log-transformed spending is not normally distributed")

    log_spend = np.log(df["Monthly_spend"].replace(0, np.nan).dropna())
    if len(log_spend) >= 3:
        shapiro_stat, p_val = stats.shapiro(log_spend)
        print("Shapiro statistic:", round(shapiro_stat, 4))
        print("p-value:", round(p_val, 6))
        print("Decision:", interpret_p(p_val))
    else:
        print("Not enough data for Shapiro test.")

# H10 Pareto Analysis
if "Monthly_spend" in df.columns:
    print_test_header("H10: Pareto Analysis")
    df_sorted = df.sort_values(by="Monthly_spend", ascending=False).copy()
    top_n = max(1, int(0.2 * len(df_sorted)))
    pareto_share = df_sorted.head(top_n)["Monthly_spend"].sum() / df_sorted["Monthly_spend"].sum()

    print("Top 20% share of total spending:", round(pareto_share, 4))
    if pareto_share >= 0.8:
        print("Conclusion: Data follows the Pareto 80-20 pattern.")
    else:
        print("Conclusion: Data does not strongly follow the Pareto 80-20 pattern.")

# H11 High Spender vs Choice
if "Monthly_spend" in df.columns and "Choice_1" in df.columns:
    print_test_header("H11: High Spender vs Product Choice")
    threshold = df["Monthly_spend"].quantile(0.8)
    df["High_spender"] = (df["Monthly_spend"] >= threshold).astype(int)

    chi_test(df, "High_spender", "Choice_1", "H11: High Spender vs Product Choice")

# H12 Multinomial Logit
print_test_header("H12: Multinomial Logit Model")

required_model_cols = [
    "Price_importance", "Rating_importance", "Brand_importance",
    "Monthly_spend", "Choice_1_code"
]

if all(col in df.columns for col in required_model_cols):
    model_df = df[required_model_cols].dropna().copy()

    if model_df["Choice_1_code"].nunique() >= 2:
        X = model_df[["Price_importance", "Rating_importance", "Brand_importance", "Monthly_spend"]]
        y = model_df["Choice_1_code"]

        X = sm.add_constant(X, has_constant="add")

        try:
            model = sm.MNLogit(y, X)
            result = model.fit(method="newton", maxiter=100, disp=False)

            print(result.summary())

            print("\nSignificant coefficients (p < 0.05):")
            sig = result.pvalues[result.pvalues < ALPHA]
            if sig.empty:
                print("No significant coefficients found.")
            else:
                print(sig)

        except Exception as e:
            print("Multinomial logit model failed:", e)
    else:
        print("Choice_1 has less than 2 categories, so multinomial logit cannot be fit.")
else:
    print("Required columns for multinomial logit are missing.")