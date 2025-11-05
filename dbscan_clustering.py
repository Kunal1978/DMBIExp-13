# pip install pandas numpy scikit-learn matplotlib seaborn

# --------------------------------------------
# Experiment 13: DBSCAN Clustering using Python
# --------------------------------------------

# Step 1️⃣: Import Libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
import seaborn as sns

# Step 2️⃣: Load the Cleaned Dataset
file_path = "./data/cleaned_dataset.csv"  # Change this to your dataset filename
data = pd.read_csv(file_path)

print("✅ Dataset loaded successfully!")
print("Shape of data:", data.shape)
print("\nFirst few rows:\n", data.head())

# Step 3️⃣: Select Only Numeric Columns for Clustering
numeric_data = data.select_dtypes(include=[np.number])
if numeric_data.empty:
    raise ValueError("No numeric columns found for clustering. Please check your dataset.")

# Step 4️⃣: Standardize the Data (DBSCAN works better with scaled data)
scaler = StandardScaler()
scaled_data = scaler.fit_transform(numeric_data)

# Step 5️⃣: Apply DBSCAN Algorithm
# eps = maximum distance between two samples to be considered neighbors
# min_samples = minimum number of points required to form a dense cluster
dbscan = DBSCAN(eps=1.5, min_samples=2)
clusters = dbscan.fit_predict(scaled_data)

# Step 6️⃣: Add Cluster Labels to the Original Dataset
data["Cluster"] = clusters

# Step 7️⃣: Display Cluster Information
print("\nCluster labels assigned:")
print(data["Cluster"].value_counts())

# Step 8️⃣: Check for Noise Points (Labeled as -1)
noise_points = len(data[data["Cluster"] == -1])
print("\nNumber of noise (outlier) points detected:", noise_points)

# Step 9️⃣: Visualize Clusters (Using First Two Numeric Columns)
if numeric_data.shape[1] >= 2:
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x=numeric_data.columns[0],
        y=numeric_data.columns[1],
        hue=data["Cluster"],
        palette="tab10",
        data=data,
        s=80,
        edgecolor="black"
    )
    plt.title("DBSCAN Clustering Results")
    plt.xlabel(numeric_data.columns[0])
    plt.ylabel(numeric_data.columns[1])
    plt.legend(title="Cluster")
    plt.tight_layout()
    plt.show()
else:
    print("\nNot enough numeric columns for visualization.")

# Step 🔟: Save Clustered Data
data.to_csv("dbscan_clustered_data.csv", index=False)
print("\n💾 Clustered data saved as 'dbscan_clustered_data.csv'")
