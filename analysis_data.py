import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Load cleaned dataset
df = pd.read_csv('Data_Cleaned.csv')

print(df.shape)
print(df.columns)


# Number of records for each State
state_counts = df["Location"].value_counts()
print("\nNumber of records for each State:")
print(state_counts)

# Number of records for each Indicator
indicator_counts = df["Indicator"].value_counts()
print("\nNumber of records for each Indicator:")
print(indicator_counts)


# Define the 3 indicators
indicators = ["Depression", "Inactivity", "Obesity"]

# Filter for the three indicators only
df_sub = df[df["Indicator"].isin(indicators)]

# Compute yearly averages value for each indicator
indicator_yearly_mean = (
    df_sub.groupby(["Indicator", "Year"])["Value"]
    .mean()
    .reset_index()
)
print("\nYearly Mean Value for each Indicator:")
print(indicator_yearly_mean)

# Summary statistics: min, mean, max for each indicator
indicator_summary = (
    df_sub.groupby("Indicator")["Value"]
    .agg(["min", "mean", "max"])
    .reset_index()
    .rename(columns={
        "min": "Min Value",
        "mean": "Mean Value",
        "max": "Max Value"
    })
)
print("\nSummary Statistics for Indicators:")
print(indicator_summary)


# Pivot: rows = State, columns = Indicators, values = mean Value across years
pivot_df = (
    df_sub.groupby(["Location", "Indicator"])["Value"]
    .mean()
    .unstack()
)
print("\nMean Value of each Indicator across year for each State:")
print(pivot_df)



# Analysis 1 — Trend Over Time
# Combined line plot
plt.figure(figsize=(10, 8))

for indicator in indicators:
    sub = indicator_yearly_mean[indicator_yearly_mean["Indicator"] == indicator]
    plt.plot(sub["Year"], sub["Value"], marker="o", label=indicator)

plt.title("Yearly Trends of Health Indicators", fontsize=18)
plt.xlabel("Year", fontsize=16)
plt.ylabel("Percentage (%)", fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# Analysis 2 — Correlation Analysis
# Compute correlation matrix
corr_matrix = pivot_df.corr()
print("\nCorrelation matrix:")
print(corr_matrix)

# Plot heatmap
blue_cmap = LinearSegmentedColormap.from_list(
    "blue_gradient", ["#e6f0ff", "#1f77b4"], N=256
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    corr_matrix, annot=True, fmt=".2f", cmap=blue_cmap,
    linewidths=0.5, cbar=True, annot_kws={"size":14}
)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.xlabel("Indicator", fontsize=16)
plt.ylabel("Indicator", fontsize=16)
plt.title("Correlation Among Health Indicators", fontsize=18)
plt.tight_layout()
plt.show()



# Analysis 3 — K-Means Clustering
# Standardize
scaler = StandardScaler()
scaled_data = scaler.fit_transform(pivot_df)

# K-Means clustering
k = 3
kmeans = KMeans(n_clusters=k, random_state=42)
pivot_df["Cluster"] = kmeans.fit_predict(scaled_data)

print("\nCluster assignments:")
print(pivot_df[["Cluster"]])


# PCA for visualization
pca = PCA(n_components=2)
pca_result = pca.fit_transform(scaled_data)
pivot_df["PC1"] = pca_result[:, 0]
pivot_df["PC2"] = pca_result[:, 1]

# Visualization
plt.figure(figsize=(12, 9))

for cluster in sorted(pivot_df["Cluster"].unique()):   # ★排序
    cluster_data = pivot_df[pivot_df["Cluster"] == cluster]
    plt.scatter(
        cluster_data["PC1"],
        cluster_data["PC2"],
        s=120,
        label=f"Cluster {cluster}"
    )

# Add labels for states
for state in pivot_df.index:
    plt.text(
        pivot_df.loc[state, "PC1"] - 0.1,
        pivot_df.loc[state, "PC2"] + 0.06,
        state,
        fontsize=7
    )

plt.title("K-Means Clustering of U.S. States\n(Depression, Obesity, Inactivity)",
          fontsize=18)
plt.xlabel("PC1", fontsize=16)
plt.ylabel("PC2", fontsize=16)
plt.legend(fontsize=14)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()