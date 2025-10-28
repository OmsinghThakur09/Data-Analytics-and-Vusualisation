import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_wine

# Load Wine dataset (Similar to Iris)
data = load_wine()
X = data.data  # Features
y = data.target  # Labels

# Convert to DataFrame for better visualization
df = pd.DataFrame(X, columns=data.feature_names)
print("Original Dataset (First 5 rows):\n", df.head())

# Standardize the Data (PCA needs normalized data)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA (Reduce to 2 Components)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Convert PCA results into a DataFrame
df_pca = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
df_pca["Target"] = y

# Print Transformed Data
print("\nPCA Transformed Data (First 5 rows):\n", df_pca.head())

# Visualize PCA Results
plt.figure(figsize=(8, 6))
plt.scatter(df_pca["PC1"], df_pca["PC2"], c=y, cmap='viridis', edgecolors='k')
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA on Wine Dataset")
plt.colorbar(label="Target Classes")
plt.show()
