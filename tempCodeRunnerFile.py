# ===============================
# Imports
# ===============================
import pandas as pd
import matplotlib.pyplot as plt
import pingouin as pg
from scipy.stats import mannwhitneyu

# ===============================
# Load datasets
# ===============================
men = pd.read_csv("men_results.csv")
women = pd.read_csv("women_results.csv")

# ===============================
# Convert date column to datetime
# ===============================
men["date"] = pd.to_datetime(men["date"])
women["date"] = pd.to_datetime(women["date"])

# ===============================
# Filter data (World Cup matches after 2002)
# ===============================
men_subset = men.loc[
    (men["date"] > "2002-01-01") &
    (men["tournament"] == "FIFA World Cup")
].copy()

women_subset = women.loc[
    (women["date"] > "2002-01-01") &
    (women["tournament"] == "FIFA World Cup")
].copy()

# ===============================
# Create new columns safely
# ===============================
men_subset.loc[:, "group"] = "men"
women_subset.loc[:, "group"] = "women"

men_subset.loc[:, "goals_scored"] = (
    men_subset["home_score"] + men_subset["away_score"]
)

women_subset.loc[:, "goals_scored"] = (
    women_subset["home_score"] + women_subset["away_score"]
)

# ===============================
# Check distribution (Histogram)
# ===============================
men_subset["goals_scored"].hist()
plt.title("Goals Scored Distribution - Men")
plt.xlabel("Goals Scored")
plt.ylabel("Frequency")
plt.show()
plt.clf()

women_subset["goals_scored"].hist()
plt.title("Goals Scored Distribution - Women")
plt.xlabel("Goals Scored")
plt.ylabel("Frequency")
plt.show()
plt.clf()

# ===============================
# Combine datasets
# ===============================
both = pd.concat(
    [women_subset, men_subset],
    axis=0,
    ignore_index=True
)

# ===============================
# Prepare data for Pingouin
# ===============================
both_subset = both[["goals_scored", "group"]]

both_subset_wide = both_subset.pivot(
    columns="group",
    values="goals_scored"
)

# ===============================
# Mann-Whitney U Test (Right-tailed)
# ===============================
results_pg = pg.mwu(
    x=both_subset_wide["women"],
    y=both_subset_wide["men"],
    alternative="greater"
)

results_scipy = mannwhitneyu(
    x=women_subset["goals_scored"],
    y=men_subset["goals_scored"],
    alternative="greater"
)

# ===============================
# Extract p-value and decision
# ===============================
p_val = results_pg["p-val"].values[0]

alpha = 0.01
if p_val <= alpha:
    result = "reject"
else:
    result = "fail to reject"

result_dict = {
    "p_value": p_val,
    "alpha": alpha,
    "decision": result
}

print(result_dict)
