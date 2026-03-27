

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')



print("Loading dataset...")
df = pd.read_csv('Mall_Customers.csv')

print("\n--- First 5 rows of the dataset ---")
print(df.head())

print("\n--- Dataset Information ---")
df.info()


from sklearn.preprocessing import StandardScaler


X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)



from sklearn.cluster import KMeans

wcss = []
print("\nCalculating WCSS for Elbow Method... Please wait.")


for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--', color='b')
plt.title('The Elbow Method for Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS')

print("\n[NOTE] Displaying Elbow Graph. Please CLOSE the graph window to continue execution.")
plt.show()


from sklearn.decomposition import PCA

optimal_k = 4
print(f"\nApplying K-Means clustering with K={optimal_k}...")

kmeans = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42)
clusters = kmeans.fit_predict(X_scaled)

df['Cluster'] = clusters

print("Applying PCA for 2D visualization...")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame(data=X_pca, columns=['PCA1', 'PCA2'])
pca_df['Cluster'] = clusters

print("\nGenerating Customer Segments Scatter Plot...")

plt.figure(figsize=(10, 8))
sns.scatterplot(x='PCA1', y='PCA2', hue='Cluster', data=pca_df, palette='Set1', s=100)
plt.title('Customer Segments (PCA 2D View)')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.legend(title='Clusters')

print("[NOTE] Displaying final cluster visualization. Please CLOSE the graph window to view the business summary.")
plt.show()

print("\n========================================================")
print("--- Cluster Summary (Business Insights) ---")
print("========================================================")

cluster_summary = df.groupby('Cluster')[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].mean().round(1)
print(cluster_summary)

print("\nPipeline execution completed successfully.")