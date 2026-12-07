#1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#2. Load the dataset
df = pd.read_csv("marketing_campaign.csv", sep="\t")

#3. Display the first five rows
print(df.head())

#4. Check the number of rows and columns
print(df.shape) 

#5. Check the data types of each column
print(df.info())

#6. Display statistical summary
print(df.describe())

#7. Display all column names
print(df.columns.tolist())

#8. Check missing values in each column
print(df.isnull().sum())

#9. Check for duplicate rows
print("number of duplicate rows:.", df.duplicated().sum())

#10. Check the oldest and youngest birth year
print("Oldest birth year:", df['Year_Birth'].min())
print("Youngest birth year:", df['Year_Birth'].max())

#11. check unique values in categorical colums
print("Education categories:")
print(df['Education'].unique())
print("Marital Status categories:")
print(df['Marital_Status'].unique())

#12. Check columns with only one unique value
for column in df.columns:   
    if df[column].nunique() == 1:
        print(column, ":", df[column].unique())

#13. Check customers born before 1940

print(df[df["Year_Birth"] < 1940]["Year_Birth"].value_counts().sort_index())
        
#14. Count customers in each marital status category

print(df["Marital_Status"].value_counts())

#15. Display income statistics

print(df["Income"].describe())

#16. Display the 10 highest incomes

print(df["Income"].nlargest(10))

# Display customers born before 1940

print(df[df["Year_Birth"] < 1940])

#18. Display customers with unusual marital statuses

print(df[df["Marital_Status"].isin(["Alone", "Absurd", "YOLO"])])

#19.Display customers earning more than 150,000

print(df[df["Income"] > 150000])

#20. Display the customer with the highest income

print(df.loc[df["Income"].idxmax()])


#21. Display unusual birth-year records
print("\nCustomers with unusual birth years:")
print(
    df.loc[
        df["Year_Birth"] < 1940,
        ["ID", "Year_Birth", "Income", "Marital_Status"]
    ].to_string(index=False)
)

#22. Display unusual marital-status records
print("\nCustomers with unusual marital statuses:")
print(
    df.loc[
        df["Marital_Status"].isin(["Alone", "Absurd", "YOLO"]),
        ["ID", "Year_Birth", "Income", "Marital_Status"]
    ].to_string(index=False)
)

#23. Display customers with very high incomes
print("\nCustomers with income above 150,000:")
print(
    df.loc[
        df["Income"] > 150000,
        ["ID", "Year_Birth", "Income", "MntWines",
         "MntMeatProducts", "MntGoldProds"]
    ].to_string(index=False)
)

## Data Cleaning


# STEP 1: Create a copy of the original dataset

clean_df = df.copy()

# STEP 2: Remove customers with unusual birth years

clean_df = clean_df[clean_df["Year_Birth"] >= 1940]

# STEP 3: Remove the extreme income anomaly

clean_df = clean_df[clean_df["Income"] != 666666]

# STEP 4: Group unusual marital-status categories

clean_df["Marital_Status"] = clean_df["Marital_Status"].replace({
    "Alone": "Other",
    "Absurd": "Other",
    "YOLO": "Other"
})

# STEP 5: Check the new dataset

print("\nDataset shape after cleaning:")
print(clean_df.shape)

print("\nUpdated marital status counts:")
print(clean_df["Marital_Status"].value_counts())

print("\nRemaining unusual birth years:")
print(clean_df[clean_df["Year_Birth"] < 1940])

print("\nRemaining extreme income values:")
print(clean_df[clean_df["Income"] > 200000])

# Handle missing income values by replacing them with the median income


# STEP 6: Check missing values before imputation

print("\nMissing income values before imputation:")
print(clean_df["Income"].isnull().sum())

# STEP 7: Calculate the median income

median_income = clean_df["Income"].median()

print("\nMedian income:")
print(median_income)

# STEP 8: Fill missing income values with the median

clean_df["Income"] = clean_df["Income"].fillna(median_income)

# STEP 9: Check missing values after imputation

print("\nMissing values after imputation:")
print(clean_df.isnull().sum())

# STEP 10: Confirm the dataset shape

print("\nFinal dataset shape:")
print(clean_df.shape)


# Feature Engineering

#STEP 1. Calculate customer age
current_year = 2024

clean_df["Age"] = current_year - clean_df["Year_Birth"]

#STEP 2. Display the first five customer ages
print("\nCustomer age:")
print(clean_df[["Year_Birth", "Age"]].head())



#STEP 3. Calculate total spending across all product categories

spending_columns = [
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds"
]

clean_df["Total_Spending"] = clean_df[spending_columns].sum(axis=1)

#STEP 4. Display the first five customers and their total spending
print("\nCustomer total spending:")
print(clean_df[["ID", "Total_Spending"]].head())


# STEP 5: Calculate family size

clean_df["Family_Size"] = (
    clean_df["Kidhome"] +
    clean_df["Teenhome"] +
    1
)

# Display the first five customers
print("\nCustomer family size:")
print(
    clean_df[
        ["Kidhome", "Teenhome", "Family_Size"]
    ].head()
)



# STEP 6: Calculate total purchases

purchase_columns = [
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases"
]

clean_df["Total_Purchases"] = clean_df[purchase_columns].sum(axis=1)

#STEP 7. Display the first five customers
print("\nCustomer total purchases:")
print(clean_df[["ID", "Total_Purchases"]].head())



# STEP 8: Review engineered features

new_features = [
    "Age",
    "Total_Spending",
    "Family_Size",
    "Total_Purchases"
]

print("\nSummary of engineered features:")
print(clean_df[new_features].describe())



# STEP 9: Convert customer registration date

clean_df["Dt_Customer"] = pd.to_datetime(
    clean_df["Dt_Customer"],
    format="%d-%m-%Y"
)

#STEP 10. Find the latest registration date in the dataset
latest_date = clean_df["Dt_Customer"].max()

#STEP 11. Calculate customer tenure in days
clean_df["Customer_Tenure"] = (
    latest_date - clean_df["Dt_Customer"]
).dt.days

#STEP 12. Display the results
print("\nCustomer tenure:")
print(
    clean_df[
        ["ID", "Dt_Customer", "Customer_Tenure"]
    ].head()
)



# STEP 13: Review all engineered features

engineered_features = [
    "Age",
    "Total_Spending",
    "Family_Size",
    "Total_Purchases",
    "Customer_Tenure"
]

print("\nSummary of all engineered features:")
print(clean_df[engineered_features].describe())

print("\nFirst five customers:")
print(clean_df[["ID"] + engineered_features].head())


# STEP 14: Review columns for customer segmentation

print("\nAll columns available for clustering:")
print(clean_df.columns.tolist())


# STEP 15: Select features for customer segmentation

features = [
    "Education",
    "Marital_Status",
    "Income",
    "Recency",
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds",
    "NumDealsPurchases",
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
    "NumWebVisitsMonth",
    "Age",
    "Family_Size",
    "Customer_Tenure"
]

# Create a separate dataset containing only selected features
X = clean_df[features].copy()

# Display the selected features
print("\nSelected features for clustering:")
print(X.head())

print("\nShape of selected dataset:")
print(X.shape)



# STEP 16: Encode categorical variables

X_encoded = pd.get_dummies(
    X,
    columns=["Education", "Marital_Status"],
    dtype=int
)

# Display the encoded dataset
print("\nEncoded dataset:")
print(X_encoded.head())

# Display the new dataset shape
print("\nShape after encoding:")
print(X_encoded.shape)

# Check the data types
print("\nData types after encoding:")
print(X_encoded.dtypes)



from sklearn.preprocessing import StandardScaler


# STEP 17: Feature Scaling

# Create the StandardScaler object
scaler = StandardScaler()

# Scale the encoded dataset
X_scaled = scaler.fit_transform(X_encoded)

# Convert the scaled array back into a DataFrame
X_scaled = pd.DataFrame(
    X_scaled,
    columns=X_encoded.columns,
    index=X_encoded.index
)

# Display the first five rows
print("\nScaled dataset:")
print(X_scaled.head())

# Check the shape
print("\nShape after scaling:")
print(X_scaled.shape)

# Check the mean of the scaled features
print("\nMean of scaled features:")
print(X_scaled.mean().round(2))



from sklearn.decomposition import PCA


# STEP 18: Apply Principal Component Analysis (PCA)

# Create PCA with two principal components
pca = PCA(n_components=2)

# Transform the scaled dataset
X_pca = pca.fit_transform(X_scaled)

# Display the shape of the reduced dataset
print("\nShape after PCA:")
print(X_pca.shape)

# Check the explained variance ratio
print("\nExplained variance ratio:")
print(pca.explained_variance_ratio_)

# Calculate the total explained variance
total_variance = sum(pca.explained_variance_ratio_)

print("\nTotal explained variance:")
print(round(total_variance * 100, 2), "%")





# STEP 19: Compare PCA with three components

pca_3 = PCA(n_components=3)

X_pca_3 = pca_3.fit_transform(X_scaled)

print("\nExplained variance with three components:")
print(pca_3.explained_variance_ratio_)

total_variance_3 = sum(pca_3.explained_variance_ratio_)

print("\nTotal explained variance with three components:")
print(round(total_variance_3 * 100, 2), "%")

print("\nShape after three-component PCA:")
print(X_pca_3.shape)



# STEP 20: Visualise PCA results

plt.figure(figsize=(10, 7))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    alpha=0.5
)

plt.title("Customer Distribution Using PCA")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.grid(True)
plt.tight_layout()

plt.savefig("pca_customer_distribution.png")

plt.show()


from sklearn.cluster import KMeans

# STEP 21: Find the optimal number of clusters using the Elbow Method

inertia_values = []

# Test between 2 and 10 clusters
for k in range(2, 11):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    inertia_values.append(kmeans.inertia_)

# Plot the Elbow Method
plt.figure(figsize=(10, 6))

plt.plot(
    range(2, 11),
    inertia_values,
    marker="o"
)

plt.title("Elbow Method for Optimal Number of Clusters")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")

plt.grid(True)
plt.tight_layout()

plt.savefig("elbow_method.png")

plt.show()



# STEP 22: Elbow Method

inertia_values = []

# Test between 2 and 8 clusters
for k in range(2, 9):

    print(f"Testing {k} clusters...")

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=3,
        max_iter=100
    )

    kmeans.fit(X_scaled)

    inertia_values.append(kmeans.inertia_)

# Display results
print("\nElbow Method Results:")

for k, inertia in zip(range(2, 9), inertia_values):
    print(f"Clusters: {k}, Inertia: {inertia:.2f}")


from sklearn.metrics import silhouette_score


# STEP 23: Evaluate clusters using Silhouette Score

silhouette_values = []

for k in range(2, 7):

    print(f"Calculating Silhouette Score for {k} clusters...")

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=3,
        max_iter=100
    )

    labels = kmeans.fit_predict(X_scaled)

    score = silhouette_score(
        X_scaled,
        labels,
        sample_size=1000,
        random_state=42
    )

    silhouette_values.append(score)

# Display results
print("\nSilhouette Score Results:")

for k, score in zip(range(2, 7), silhouette_values):
    print(f"Clusters: {k}, Silhouette Score: {score:.4f}")



# STEP 24: Build the final K-Means model

# Create K-Means with 2 clusters
final_kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

# Assign each customer to a cluster
clean_df["Cluster"] = final_kmeans.fit_predict(X_scaled)

# Display the number of customers in each cluster
print("\nCustomer distribution across clusters:")
print(clean_df["Cluster"].value_counts().sort_index())

# Display cluster percentages
print("\nCluster percentages:")
print(
    (clean_df["Cluster"].value_counts(normalize=True)
     .sort_index() * 100).round(2)
)



# STEP 25: Analyse customer cluster profiles

profile_columns = [
    "Age",
    "Income",
    "Recency",
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds",
    "NumDealsPurchases",
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
    "NumWebVisitsMonth",
    "Family_Size",
    "Customer_Tenure"
]

cluster_profiles = clean_df.groupby("Cluster")[profile_columns].mean()

print("\nCustomer Cluster Profiles:")
print(cluster_profiles.round(2))


# STEP 26: Display complete cluster profiles

print("\nComplete Customer Cluster Profiles:")

print(cluster_profiles.round(2).to_string())



# STEP 27: Compare total spending and purchases by cluster

cluster_summary = clean_df.groupby("Cluster")[
    ["Total_Spending", "Total_Purchases"]
].mean()

print("\nAverage Total Spending and Purchases by Cluster:")
print(cluster_summary.round(2).to_string())



# STEP 28: Visualise customer clusters using PCA

plt.figure(figsize=(10, 7))

plt.scatter(
    X_pca[clean_df["Cluster"] == 0, 0],
    X_pca[clean_df["Cluster"] == 0, 1],
    label="Budget-Conscious Shoppers",
    alpha=0.5
)

plt.scatter(
    X_pca[clean_df["Cluster"] == 1, 0],
    X_pca[clean_df["Cluster"] == 1, 1],
    label="High-Value Shoppers",
    alpha=0.5
)

plt.title("Customer Segmentation Using K-Means and PCA")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("customer_segmentation_clusters.png")

plt.show()

# STEP 29: Save final customer segmentation results

# Save the cleaned dataset with cluster labels
clean_df.to_csv("customer_segmentation_results.csv", index=False)

# Save the cluster profiles
cluster_profiles.to_csv("customer_cluster_profiles.csv")

# Save average spending and purchases by cluster
cluster_summary.to_csv("customer_cluster_summary.csv")

print("Project results saved successfully!")



