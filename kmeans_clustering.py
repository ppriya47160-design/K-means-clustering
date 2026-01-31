# K-Means Clustering - Iris Dataset (Unsupervised Learning)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# -----------------------------
# Step 1: Load dataset
# -----------------------------
data = pd.read_csv("iris.csv")

print("Dataset Preview:")
print(data.head())

# -----------------------------
# Step 2: Remove label column (unsupervised learning)
# -----------------------------
X = data.drop("species", axis=1)

# -----------------------------
# Step 3: Feature scaling
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# Step 4: Elbow Method to find optimal K
# -----------------------------
inertia = []

for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

# Plot Elbow curve
plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), inertia, marker='o')
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method for Optimal K")
plt.show()

# -----------------------------
# Step 5: Apply K-Means (K = 3)
# -----------------------------
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

# Add cluster labels to data
data['Cluster'] = clusters

print("\nCluster Counts:")
print(data['Cluster'].value_counts())

# -----------------------------
# Step 6: Visualize clusters (2D Scatter Plot)
# -----------------------------
plt.figure(figsize=(8, 6))
sns.scatterplot(
    x=data['petal_length'],
    y=data['petal_width'],
    hue=data['Cluster'],
    palette='viridis',
    s=80
)
plt.title("K-Means Clustering (Petal Length vs Petal Width)")
plt.xlabel("Petal Length")
plt.ylabel("Petal Width")
plt.legend(title="Cluster")
plt.show()

# -----------------------------
# Step 7: Cluster Centers (Interpretation)
# -----------------------------
centers = scaler.inverse_transform(kmeans.cluster_centers_)
centers_df = pd.DataFrame(centers, columns=X.columns)

print("\nCluster Centers:")
print(centers_df)
