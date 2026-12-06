#-----------------------Setup------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc, accuracy_score, classification_report
from xgboost import XGBClassifier

RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

mpl.rcParams["figure.dpi"] = 120
mpl.rcParams["font.size"] = 10

COL_LOW, COL_MED, COL_HIGH = "#4C9BE8", "#F2A93B", "#D9534F"
PALETTE = {"Low Risk": COL_LOW, "Medium Risk": COL_MED, "High Risk": COL_HIGH}

#-----------------------EDA----------------------------

df = pd.read_csv("tax_risk_dataset.csv")

print(f"Dataset shape: {df.shape}")
print(df.head())
print("Missing values:", df.isna().sum().sum())
print(f"Historical audit rate: {df['Audit_Flag'].mean():.1%}")

numeric_cols = ["Declared_Income_MIRR", "Calculated_Tax_MIRR", "Paid_Tax_MIRR",
                "Last_Year_Tax_MIRR", "Tax_Gap_Ratio", "ETR_Deviation",
                "Quarterly_Profit_Volatility", "Payment_Delay_Days",
                "Abnormal_Deduction_Ratio", "Risk_Score"]

fig, axes = plt.subplots(2, 2, figsize=(9, 6))
feats = ["Declared_Income_MIRR", "Tax_Gap_Ratio", "Payment_Delay_Days", "ETR_Deviation"]
colors = ["#2F5C8A", COL_HIGH, COL_MED, COL_LOW]
for ax, feat, c in zip(axes.ravel(), feats, colors):
    ax.hist(df[feat], bins=35, color=c, alpha=0.85, edgecolor="white", linewidth=0.3)
    ax.set_title(feat.replace("_", " "))
    ax.set_ylabel("Count")
fig.suptitle("Distributions of Key Numeric Features", y=1.02, fontsize=13)
fig.tight_layout()
plt.show()

corr = df[numeric_cols].corr()
fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(numeric_cols)))
ax.set_yticks(range(len(numeric_cols)))
ax.set_xticklabels([c.replace("_", " ") for c in numeric_cols], rotation=45, ha="right", fontsize=8)
ax.set_yticklabels([c.replace("_", " ") for c in numeric_cols], fontsize=8)
for i in range(len(numeric_cols)):
    for j in range(len(numeric_cols)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                 color="white" if abs(corr.iloc[i, j]) > 0.5 else "black")
fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson correlation")
ax.set_title("Correlation Matrix of Financial & Behavioral Features")
fig.tight_layout()
plt.show()

# raw financial columns (income/tax) are almost perfectly correlated with
# each other, all driven by firm size, which is why the engineered
# ratios below are used as model inputs instead of the raw columns

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
order_size = ["Small", "Medium", "Large"]
sns.boxplot(data=df, x="Company_Size", y="Risk_Score", order=order_size, ax=axes[0],
            hue="Company_Size", palette=["#4C9BE8", "#7CA9D9", "#2F5C8A"], legend=False)
axes[0].set_title("Risk Score by Company Size")

industry_order = df.groupby("Industry_Type")["Risk_Score"].median().sort_values(ascending=False).index
sns.boxplot(data=df, x="Industry_Type", y="Risk_Score", order=industry_order, ax=axes[1],
            hue="Industry_Type", palette="OrRd_r", legend=False)
axes[1].set_title("Risk Score by Industry Type")
axes[1].tick_params(axis="x", rotation=35)
fig.tight_layout()
plt.show()

#-----------------------Feature Engineering----------------------------

risk_features = ["Tax_Gap_Ratio", "ETR_Deviation", "Quarterly_Profit_Volatility",
                  "Payment_Delay_Days", "Abnormal_Deduction_Ratio"]

X_features = df[risk_features].values
X_scaled = StandardScaler().fit_transform(X_features)
print("Feature matrix shape:", X_scaled.shape)

#-----------------------Kmeans Clustering----------------------------

# Risk_Score / Audit_Flag stay out of clustering 

k_range = range(2, 7)
inertias, sil_scores = [], []
for k in k_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    labels_k = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels_k))

fig, ax1 = plt.subplots(figsize=(6.5, 4))
ax1.plot(list(k_range), inertias, "o-", color="#2F5C8A", label="Inertia (elbow)")
ax1.set_xlabel("Number of clusters (k)")
ax1.set_ylabel("Inertia", color="#2F5C8A")
ax1.tick_params(axis="y", labelcolor="#2F5C8A")

ax2 = ax1.twinx()
ax2.plot(list(k_range), sil_scores, "s--", color=COL_HIGH, label="Silhouette score")
ax2.set_ylabel("Silhouette score", color=COL_HIGH)
ax2.tick_params(axis="y", labelcolor=COL_HIGH)
ax1.axvline(3, color="gray", linestyle=":", linewidth=1)
ax1.set_title("Choosing k: Elbow Method & Silhouette Score")
fig.tight_layout()
plt.show()

for k, inertia, sil in zip(k_range, inertias, sil_scores):
    print(f"k={k}: inertia={inertia:.1f}, silhouette={sil:.3f}")

# silhouette is technically highest at k=2, but k=3 still scores well (0.46)
# and matches the Low/Medium/High business framing

kmeans = KMeans(n_clusters=3, n_init=10, random_state=RANDOM_STATE)
raw_labels = kmeans.fit_predict(X_scaled)
sil_final = silhouette_score(X_scaled, raw_labels)
print(f"Final silhouette score (k=3): {sil_final:.3f}")

tmp = df.copy()
tmp["raw_cluster"] = raw_labels
cluster_order = (
    tmp.groupby("raw_cluster")[["Tax_Gap_Ratio", "ETR_Deviation"]]
    .mean().mean(axis=1).sort_values().index.tolist()
)
risk_tier_map = {cluster_order[0]: "Low Risk", cluster_order[1]: "Medium Risk", cluster_order[2]: "High Risk"}
df["Risk_Cluster"] = [risk_tier_map[c] for c in raw_labels]

cluster_sizes = df["Risk_Cluster"].value_counts().reindex(["Low Risk", "Medium Risk", "High Risk"])
print("Cluster sizes:")
print(cluster_sizes)
print("Cluster sizes (%):")
print((cluster_sizes / len(df) * 100).round(1))

pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_scaled)
df["pca1"], df["pca2"] = X_pca[:, 0], X_pca[:, 1]

fig, ax = plt.subplots(figsize=(6.5, 5))
for tier in ["Low Risk", "Medium Risk", "High Risk"]:
    sub = df[df["Risk_Cluster"] == tier]
    ax.scatter(sub["pca1"], sub["pca2"], s=14, alpha=0.6, color=PALETTE[tier], label=tier)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
ax.set_title("Behavioral Segmentation — K-Means Clusters (PCA projection)")
ax.legend(frameon=False)
fig.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(5.5, 4))
bars = ax.bar(cluster_sizes.index, cluster_sizes.values, color=[PALETTE[t] for t in cluster_sizes.index])
for b, v in zip(bars, cluster_sizes.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 15, f"{v}\n({v/len(df)*100:.0f}%)", ha="center", fontsize=9)
ax.set_ylabel("Number of taxpayers")
ax.set_title(f"Taxpayer Segmentation Results (N={len(df)})")
ax.set_ylim(0, cluster_sizes.max() * 1.25)
fig.tight_layout()
plt.show()

profile = df.groupby("Risk_Cluster")[risk_features].mean().reindex(["Low Risk", "Medium Risk", "High Risk"])
profile_norm = (profile - profile.min()) / (profile.max() - profile.min())

fig, ax = plt.subplots(figsize=(7.5, 4.5))
x = np.arange(len(risk_features))
width = 0.25
for i, tier in enumerate(["Low Risk", "Medium Risk", "High Risk"]):
    ax.bar(x + (i - 1) * width, profile_norm.loc[tier], width, label=tier, color=PALETTE[tier])
ax.set_xticks(x)
ax.set_xticklabels([f.replace("_", "\n") for f in risk_features], fontsize=8.5)
ax.set_ylabel("Normalized mean value (0-1 across tiers)")
ax.set_title("Cluster Profiles — Key Risk Signatures by Tier")
ax.legend(frameon=False)
fig.tight_layout()
plt.show()

print("Raw (unnormalized) cluster profile means:")
print(profile.round(3))

#-----------------------Supervised Models----------------------------

y_true = (df["Risk_Score"] > df["Risk_Score"].quantile(0.70)).astype(int).values

feature_noise_scale = 0.35 * X_features.std(axis=0)
X_noisy = X_features + rng.normal(0, feature_noise_scale, X_features.shape)

label_flip_rate = 0.10
flip_mask = rng.uniform(0, 1, len(y_true)) < label_flip_rate
y_noisy = y_true.copy()
y_noisy[flip_mask] = 1 - y_noisy[flip_mask]

X_train, X_test, y_train, y_test = train_test_split(
    X_noisy, y_noisy, test_size=0.25, stratify=y_noisy, random_state=RANDOM_STATE
)
print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
print(f"High-risk rate in test set: {y_test.mean():.1%}")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=RANDOM_STATE),
    "XGBoost": XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.1,
                              eval_metric="logloss", random_state=RANDOM_STATE),
}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
roc_colors = {"Logistic Regression": COL_MED, "Random Forest": "#2F5C8A", "XGBoost": COL_HIGH}
importances = {}
perf_rows = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    acc = accuracy_score(y_test, y_pred)
    axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.2f})", color=roc_colors[name], linewidth=2)
    perf_rows.append({"Model": name, "Accuracy": round(acc, 3), "AUC": round(roc_auc, 3)})
    if hasattr(model, "feature_importances_"):
        importances[name] = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances[name] = np.abs(model.coef_[0])

axes[0].plot([0, 1], [0, 1], "k:", linewidth=1)
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("ROC Curve Comparison")
axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")

imp_df = pd.DataFrame(importances, index=risk_features)
imp_df = imp_df.div(imp_df.sum(axis=0), axis=1)
imp_mean = imp_df.mean(axis=1).sort_values(ascending=True)
axes[1].barh(imp_mean.index.str.replace("_", " "), imp_mean.values, color="#2F5C8A")
axes[1].set_xlabel("Average normalized importance")
axes[1].set_title("Key Features Driving Risk Score")
fig.tight_layout()
plt.show()

perf_df = pd.DataFrame(perf_rows)
print(perf_df)

print("Feature importance ranking (high -> low):")
print(imp_mean.sort_values(ascending=False).round(3))

best_model = models["Random Forest"]
y_pred_best = best_model.predict(X_test)
print(classification_report(y_test, y_pred_best, target_names=["Not High-Risk", "High-Risk"]))
