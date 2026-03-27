# Customer Segmentation Using K-Means + PCA

## Problem Statement
[cite_start]The goal of this project is to segment customers into meaningful groups using their purchasing behavior[cite: 63]. This helps in targeted marketing and understanding customer demographics.

## Tech Stack
- Python
- Pandas & NumPy (Data Manipulation)
- Scikit-Learn (Machine Learning: K-Means, PCA, StandardScaler)
- Matplotlib & Seaborn (Data Visualization)

## Approach
1. [cite_start]**Data Preprocessing:** Loaded the customer transaction dataset and applied Feature Scaling (StandardScaler) which is mandatory for distance-based algorithms like K-Means[cite: 69, 71].
2. [cite_start]**Finding K:** Used the Elbow Method to determine the optimal number of clusters, which was found to be K=4[cite: 73].
3. [cite_start]**Clustering:** Applied the K-Means algorithm to group the customers[cite: 72].
4. [cite_start]**Dimensionality Reduction:** Used Principal Component Analysis (PCA) to reduce the features into 2 dimensions for better visualization[cite: 74, 75].
5. [cite_start]**Business Insights:** Extracted the mean values of Age, Income, and Spending Score for each cluster to explain the business meaning of each group[cite: 76].

## How to Run
1. Ensure you have Python installed along with `pandas`, `scikit-learn`, `matplotlib`, and `seaborn`.
2. Place the `Mall_Customers.csv` dataset in the same directory as the script.
3. Run the script: `python customer_segmentation.py`
4. Close the Elbow graph window when it appears to allow the script to continue to the PCA scatter plot.

## Portfolio Value
[cite_start]Built a customer segmentation system using K-Means and PCA with business-driven insights[cite: 83].