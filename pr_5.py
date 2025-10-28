import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load your dataset
df = pd.read_csv("expanded_cluster_data.csv")  # Replace with your actual dataset file

# Select relevant columns for clustering (modify column names as needed)
X = df[['age', 'Spent Time']].values  # Replace with actual column names

# Number of clusters
k = 3

# Initialize clusters
clusters = {}
np.random.seed(23)

for idx in range(k):
    center = 2 * (2 * np.random.random((X.shape[1],)) - 1)
    clusters[idx] = {'center': center, 'points': []}


# Function to compute Euclidean distance
def distance(p1, p2):
    return np.sqrt(np.sum((p1 - p2) ** 2))


# Assign clusters
def assign_clusters(X, clusters):
    for i in range(X.shape[0]):
        dist = [distance(X[i], clusters[j]['center']) for j in range(k)]
        clusters[np.argmin(dist)]['points'].append(X[i])
    return clusters


# Update cluster centers
def update_clusters(clusters):
    for i in range(k):
        points = np.array(clusters[i]['points'])
        if points.shape[0] > 0:
            clusters[i]['center'] = points.mean(axis=0)
            clusters[i]['points'] = []
    return clusters


# Predict cluster assignments
def pred_cluster(X, clusters):
    pred = []
    for i in range(X.shape[0]):
        dist = [distance(X[i], clusters[j]['center']) for j in range(k)]
        pred.append(np.argmin(dist))
    return pred


# Run K-Means clustering
for _ in range(10):  # Run multiple iterations for convergence
    clusters = assign_clusters(X, clusters)
    clusters = update_clusters(clusters)

# Predict final cluster assignments
pred = pred_cluster(X, clusters)

# Plot results
plt.scatter(X[:, 0], X[:, 1], c=pred, cmap='viridis')
for i in clusters:
    center = clusters[i]['center']
    plt.scatter(center[0], center[1], marker='^', c='red', s=200, edgecolors='black')
plt.grid(True)
plt.show()
