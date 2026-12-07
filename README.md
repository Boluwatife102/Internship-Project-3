# Customer Segmentation Using Unsupervised Learning

## 1. Project Overview

This project applies unsupervised machine learning techniques to segment customers based on their demographic information, income, purchasing behaviour, and product spending patterns.

The goal is to identify groups of customers with similar characteristics and translate the findings into actionable business recommendations.

The project uses **Principal Component Analysis (PCA)** and **K-Means Clustering** to explore customer patterns and develop meaningful customer segments.

## 2. Project Objectives

- Explore and understand customer purchasing behaviour.
- Clean and prepare the dataset for machine learning.
- Create meaningful features to improve customer analysis.
- Apply encoding and feature scaling.
- Use PCA to reduce the dimensionality of the dataset.
- Apply K-Means clustering to group similar customers.
- Use the Elbow Method and Silhouette Score to evaluate cluster selection.
- Develop customer profiles and business recommendations.

## 3. Dataset Description

The project uses the **Customer Personality Analysis** dataset.

The original dataset contains:
- 2,240 customer records.
- 29 original columns.
- Customer demographics, income, household information, product spending, and purchasing behaviour.

The dataset was obtained from Kaggle.

Dataset: https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis

## 4. Data Cleaning and Preprocessing

The following cleaning steps were performed:

- Removed customers with implausible birth years below 1940.
- Removed one suspected income anomaly of 666,666.
- Replaced unusual marital status categories with "Other".
- Handled missing income values using median imputation.
- Converted customer registration dates into datetime format.
- Checked for duplicate records.

After cleaning, the dataset contained **2,236 customer records and no missing values**.

## 5. Feature Engineering and Selection

New features were created to provide additional insight into customer behaviour:

- **Age:** Calculated using 2024 as the reference year.
- **Total Spending:** Combined spending across six product categories.
- **Family Size:** Estimated using the number of children and teenagers, plus one adult.
- **Total Purchases:** Combined web, catalogue, and store purchases.
- **Customer Tenure:** Calculated as the number of days between a customer's registration date and the latest registration date in the dataset.

Eighteen features were selected for the segmentation process to represent customer demographics, income, spending, and purchasing behaviour while avoiding redundant identifiers and constant columns.

## 6. Encoding and Feature Scaling

Categorical variables, including Education and Marital Status, were converted into numerical values using one-hot encoding.

StandardScaler was then applied to standardise the features so that variables with larger numerical values would not dominate the distance-based clustering algorithm.

The resulting dataset contained **27 encoded and scaled features**.

## 7. Principal Component Analysis (PCA)

PCA was applied to reduce the dimensionality of the dataset and make customer patterns easier to visualise.

Results:

| PCA Components | Explained Variance |
|---|---:|
| 2 Components | 30.15% |
| 3 Components | 36.69% |

The two-component PCA transformation was used to create a two-dimensional customer distribution plot.

The explained variance indicates that the two-dimensional plot represents only part of the information in the original dataset.

## 8. K-Means Clustering

K-Means was used to group customers based on similarities across the selected scaled features.

The Elbow Method was explored alongside Silhouette Scores to help determine an appropriate number of clusters.

### Silhouette Score Results

| Number of Clusters | Silhouette Score |
|---|---:|
| 2 | 0.2021 |
| 3 | 0.1277 |
| 4 | 0.0914 |
| 5 | 0.1040 |
| 6 | 0.1195 |

Two clusters achieved the highest Silhouette Score among the tested options. Therefore, two clusters were selected for the final segmentation.

The relatively low score suggests that the clusters have some overlap and are not strongly separated.

## 9. Customer Segmentation Results

The final K-Means model identified two customer segments among the 2,236 customers.

| Cluster | Number of Customers | Percentage |
|---|---:|---:|
| Cluster 0 | 1,363 | 60.96% |
| Cluster 1 | 873 | 39.04% |

### Cluster 0: Budget-Conscious Shoppers

This segment represents approximately 60.96% of customers.

Key characteristics:
- Average income: 39,400.49
- Average total spending: 197.04
- Average total purchases: 7.94
- Higher average number of monthly website visits.
- Higher average number of discount purchases.
- Larger estimated household size.

**Business Recommendation:**

Businesses could target this segment with affordable product bundles, discounts, loyalty promotions, and personalised offers to encourage repeat purchases.

### Cluster 1: High-Value Shoppers

This segment represents approximately 39.04% of customers.

Key characteristics:
- Average income: 71,549.75
- Average total spending: 1,244.47
- Average total purchases: 19.73
- Higher spending across all six product categories.
- More purchases across web, catalogue, and store channels.
- Lower average number of monthly website visits.

**Business Recommendation:**

Businesses could focus on premium product recommendations, exclusive loyalty rewards, personalised shopping experiences, and retention strategies to maintain engagement with these customers.

## 10. Visualisations

The project generated the following visualisations:

- `pca_customer_distribution.png` – Displays customer distribution using two principal components.
- `elbow_method.png` – Shows the Elbow Method results for selecting the number of clusters.
- `customer_segmentation_clusters.png` – Displays the final customer clusters using PCA.
- Additional spending and cluster comparison charts generated during the analysis.

## 11. Key Findings

- The analysis identified two distinct customer groups based on their average purchasing and spending patterns.
- Cluster 1 spends substantially more than Cluster 0.
- Average total spending was 1,244.47 for Cluster 1 compared with 197.04 for Cluster 0.
- Cluster 1 also recorded a higher average number of purchases.
- Cluster 0 had more frequent website visits and discount purchases.
- Customer segmentation can help businesses develop more targeted marketing strategies.

## 12. Limitations

- The Silhouette Scores were relatively low, indicating some overlap between customer groups.
- The two-component PCA visualisation captures only 30.15% of the variance.
- Age was calculated using 2024 as a fixed reference year.
- Customer tenure was measured relative to the latest registration date in the dataset.
- Cluster profiles represent averages and may not describe every individual customer.

## 13. Conclusion

This project demonstrated how unsupervised learning can be used to understand customer behaviour and identify meaningful customer segments.

Using data cleaning, feature engineering, one-hot encoding, standardisation, PCA, and K-Means clustering, the analysis grouped 2,236 customers into two segments.

The findings revealed a larger budget-conscious customer group and a smaller high-value customer group.

These insights can support businesses in developing targeted marketing campaigns, improving customer engagement, and strengthening customer retention strategies.

## 14. Technologies and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Visual Studio Code

## 15. Project Files

The project folder contains:

- `Customer_Segmentaion.py` – Main Python analysis script.
- `customer_segmentation_results.csv` – Cleaned dataset with cluster assignments.
- `customer_cluster_profiles.csv` – Average customer characteristics by cluster.
- `customer_cluster_summary.csv` – Average spending and purchases by cluster.
- `pca_customer_distribution.png` – PCA visualisation.
- `elbow_method.png` – Elbow Method chart.
- `customer_segmentation_clusters.png` – Final customer cluster visualisation.
- `.gitignore` – Excludes the original dataset from GitHub.

**Note:** The original `marketing_campaign.csv` dataset is excluded from this repository..

---

**Project:** Customer Segmentation Using Unsupervised Learning  
**Project Type:** Data Science / Machine Learning  
**Learning Focus:** PCA, K-Means Clustering, Customer Analytics and Business Intelligence
