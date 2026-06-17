"""
Generates a realistic synthetic customer dataset for a retail/e-commerce
business, combining demographics + purchase behavior. Five underlying
"archetypes" are simulated with overlapping, noisy distributions so that
clustering has to genuinely discover structure (not just recover labels).
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

N = 850

REGIONS = ["North", "South", "East", "West", "Central"]
CATEGORIES = ["Electronics", "Apparel", "Home & Kitchen", "Beauty & Personal Care", "Groceries", "Sports & Outdoors"]
CHANNELS = ["Online", "In-Store", "Mobile App"]
EDUCATION = ["High School", "Bachelor's", "Master's", "PhD"]
MARITAL = ["Single", "Married", "Divorced"]

archetypes = [
    # name, share, param dict (mean, sd) per numeric field
    dict(
        name="VIP Loyalists", share=0.12,
        age=(45, 9), income=(135000, 28000), tenure=(54, 16),
        recency=(8, 5), frequency=(28, 6), aov=(180, 45),
        web_visits=(9, 3), discount_rate=(0.18, 0.08),
        email_open=(0.62, 0.12), complaints=(0.2, 0.4),
        loyalty_p=0.92, online_bias=0.0,
    ),
    dict(
        name="Steady Regulars", share=0.25,
        age=(40, 12), income=(78000, 18000), tenure=(36, 14),
        recency=(22, 10), frequency=(14, 4), aov=(95, 25),
        web_visits=(5, 2), discount_rate=(0.32, 0.12),
        email_open=(0.40, 0.14), complaints=(0.5, 0.7),
        loyalty_p=0.55, online_bias=0.0,
    ),
    dict(
        name="Bargain Hunters", share=0.20,
        age=(33, 10), income=(52000, 14000), tenure=(20, 12),
        recency=(18, 9), frequency=(11, 4), aov=(42, 14),
        web_visits=(7, 3), discount_rate=(0.71, 0.12),
        email_open=(0.48, 0.15), complaints=(0.6, 0.8),
        loyalty_p=0.30, online_bias=0.3,
    ),
    dict(
        name="New & Occasional", share=0.23,
        age=(28, 8), income=(48000, 13000), tenure=(5, 4),
        recency=(35, 18), frequency=(3, 2), aov=(60, 20),
        web_visits=(6, 3), discount_rate=(0.40, 0.18),
        email_open=(0.30, 0.16), complaints=(0.3, 0.5),
        loyalty_p=0.15, online_bias=0.4,
    ),
    dict(
        name="At-Risk / Lapsing", share=0.20,
        age=(50, 13), income=(70000, 22000), tenure=(42, 18),
        recency=(120, 35), frequency=(4, 3), aov=(85, 30),
        web_visits=(1.5, 1.2), discount_rate=(0.25, 0.15),
        email_open=(0.12, 0.08), complaints=(1.4, 1.1),
        loyalty_p=0.45, online_bias=-0.2,
    ),
]

rows = []
for arche in archetypes:
    n = int(round(N * arche["share"]))
    for _ in range(n):
        age = int(np.clip(rng.normal(*arche["age"]), 18, 80))
        income = max(18000, rng.normal(*arche["income"]))
        tenure = max(0, rng.normal(*arche["tenure"]))
        recency = max(0, rng.normal(*arche["recency"]))
        frequency = max(0, rng.normal(*arche["frequency"]))
        aov = max(8, rng.normal(*arche["aov"]))
        monetary = round(frequency * aov, 2)
        web_visits = max(0, rng.normal(*arche["web_visits"]))
        discount_rate = float(np.clip(rng.normal(*arche["discount_rate"]), 0, 1))
        email_open = float(np.clip(rng.normal(*arche["email_open"]), 0, 1))
        complaints = max(0, int(round(rng.normal(*arche["complaints"]))))
        loyalty = rng.random() < arche["loyalty_p"]

        # channel preference, nudged by archetype's online_bias
        channel_probs = np.array([0.45, 0.40, 0.15]) + np.array([arche["online_bias"], -arche["online_bias"]*0.5, arche["online_bias"]*0.5])
        channel_probs = np.clip(channel_probs, 0.02, None)
        channel_probs /= channel_probs.sum()
        channel = rng.choice(CHANNELS, p=channel_probs)

        rows.append(dict(
            CustomerID=None,
            Age=age,
            Gender=rng.choice(["Male", "Female"], p=[0.49, 0.51]),
            MaritalStatus=rng.choice(MARITAL, p=[0.42, 0.45, 0.13]),
            Education=rng.choice(EDUCATION, p=[0.28, 0.45, 0.22, 0.05]),
            Region=rng.choice(REGIONS),
            AnnualIncome=round(income, 0),
            TenureMonths=round(tenure, 1),
            RecencyDays=round(recency, 0),
            FrequencyPerYear=round(frequency, 0),
            AvgOrderValue=round(aov, 2),
            MonetaryAnnual=monetary,
            WebVisitsPerMonth=round(web_visits, 1),
            DiscountUsageRate=round(discount_rate, 3),
            EmailOpenRate=round(email_open, 3),
            NumComplaints=complaints,
            LoyaltyMember=loyalty,
            PreferredChannel=channel,
            PreferredCategory=rng.choice(CATEGORIES),
            _true_archetype=arche["name"],  # kept hidden from the "input" file; useful only for validation
        ))

df = pd.DataFrame(rows)
df = df.sample(frac=1, random_state=7).reset_index(drop=True)  # shuffle
df["CustomerID"] = [f"CUST{1000+i}" for i in range(len(df))]

# Save the validation copy (with true archetype, for our own sanity-checking only)
df.to_csv("/home/claude/segmentation/_internal_with_truth.csv", index=False)

# Save the "real world" input file Power BI / the clustering script would actually receive
public_cols = [c for c in df.columns if c != "_true_archetype"]
df[public_cols].to_csv("/home/claude/segmentation/customer_data_raw.csv", index=False)

print(f"Generated {len(df)} customers")
print(df[public_cols].head(3).to_string())
print("\nArchetype mix (ground truth, hidden from clustering):")
print(df["_true_archetype"].value_counts())
