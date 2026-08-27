# RFM Customer Segmentation

## Project Overview

This project focuses on **customer segmentation using RFM (Recency, Frequency, Monetary) analysis** combined with multiple unsupervised machine learning techniques.

The objective is to identify groups of customers with similar purchasing behaviour and evaluate which clustering approach provides the most meaningful customer segmentation. The resulting customer segments can then be used to support targeted marketing, customer retention, and data-driven business decision-making.

This project was developed as part of the **Big Data Management in Finance** module for the **MSc Financial Technology** programme.

---

## Project Objectives

The main objectives of this project are to:

- Understand and assess the quality of the RFM dataset.
- Perform data cleaning and preprocessing.
- Conduct Exploratory Data Analysis (EDA).
- Analyse the distribution of customer behaviour.
- Examine correlations between RFM variables.
- Detect and analyse potential outliers.
- Scale the RFM variables before applying machine learning.
- Perform customer segmentation using multiple clustering algorithms.
- Compare the clustering models.
- Apply K-Nearest Neighbours (KNN) for customer segment prediction.
- Evaluate the classification performance using F1 Score, Precision and Recall.
- Interpret the customer segments from a business perspective.

---

# Project Workflow

The complete analysis follows an end-to-end data science workflow:

```text
Raw Dataset
     ↓
Data Understanding
     ↓
Data Cleaning
     ↓
Exploratory Data Analysis (EDA)
     ↓
Summary Statistics
     ↓
Missing Value Analysis
     ↓
Distribution Analysis
     ↓
Correlation Analysis
     ↓
Outlier Detection
     ↓
Feature Preparation
     ↓
Feature Scaling
     ↓
Unsupervised Machine Learning
     ↓
 ┌───────────────┐
 │   DBSCAN      │
 │   K-Means     │
 │   GMM         │
 │   HAC         │
 │   BIRCH       │
 └───────────────┘
     ↓
Cluster Evaluation
     ↓
KNN Classification
     ↓
Model Comparison
     ↓
Customer Segment Interpretation
     ↓
Business Recommendations
```

---

# 1. Dataset

The dataset used in this project is:

**`Group_4.txt`**

The dataset contains customer-level purchasing information used for RFM analysis.

The main variables are:

| Variable | Description |
|---|---|
| Customer_id | Unique identifier for each customer |
| Last purchased | Number of days since the customer's last purchase |
| Frequency | Number of purchases made by the customer |
| Amount | Total monetary value of purchases |

The dataset initially contains **1,000 customer observations**.

The `Customer_id` variable is used as an identifier and is therefore not used as a clustering feature.

---

# 2. Data Cleaning

The first stage of the analysis focuses on preparing the dataset for further analysis.

The following data quality checks are performed:

- Checking dataset dimensions.
- Checking data types.
- Checking duplicate observations.
- Checking missing values.
- Converting variables into appropriate formats.
- Removing observations with missing values where appropriate.
- Removing the customer identifier from the modelling features.

The `Last purchased` variable is converted from an object/string representation into a numerical format so that it can be used in statistical analysis and machine learning.

The original dataset contains **32 missing values**, distributed across the RFM variables.

These missing observations are handled before proceeding with the machine learning analysis.

---

# 3. Exploratory Data Analysis (EDA)

Exploratory Data Analysis is performed to understand the characteristics and behaviour of customers in the dataset.

The EDA stage includes:

- Summary statistics.
- Missing value analysis.
- Distribution analysis.
- Pairplot visualisation.
- Correlation analysis.
- Outlier analysis.

---

## 3.1 Summary Statistics

Descriptive statistics are calculated for the RFM variables.

The analysis includes:

- Mean
- Median
- Standard deviation
- Minimum
- Maximum
- Quartiles

These statistics provide an overview of the purchasing behaviour of customers.

After handling missing values, the statistical characteristics of the dataset are recalculated to ensure that the subsequent analysis is based on valid observations.

---

## 3.2 Distribution Analysis

The distribution of the RFM variables is visualised using plots such as:

- Histograms
- Pairplots
- Boxplots

The pairplot is used to examine the relationships and distributions between:

- Recency
- Frequency
- Monetary

The analysis indicates that most customers have relatively low purchase frequency and relatively low monetary spending, while a smaller number of customers demonstrate substantially higher purchasing activity and spending.

---

# 4. Correlation Analysis

A correlation matrix and heatmap are used to examine relationships between the RFM variables.

The analysis shows:

- A **moderate negative correlation between Recency and Frequency**, indicating that customers who have not purchased for a longer period tend to purchase less frequently.
- A **weak negative correlation between Recency and Monetary**, indicating a slight relationship between longer periods since purchase and lower spending.
- A **weak positive correlation between Frequency and Monetary**, indicating that customers who purchase more frequently tend to have slightly higher monetary value.

The correlation analysis helps demonstrate that the RFM variables capture different aspects of customer behaviour and are therefore useful for customer segmentation.

---

# 5. Outlier Detection

Outlier analysis is conducted using boxplots and statistical methods.

The purpose of this stage is to identify extreme customer behaviours that may influence clustering results.

Outliers are examined particularly in:

- Frequency
- Amount

The analysis shows that Frequency and Amount contain several extreme observations.

Because clustering algorithms can be sensitive to extreme values, the influence of outliers is considered during preprocessing.

For selected modelling approaches, **Winsorization** is used to reduce the influence of extreme observations while retaining the observations within the dataset.

---

# 6. Feature Scaling

Before applying clustering algorithms, the RFM variables are scaled.

Feature scaling is important because the RFM variables have different numerical ranges.

The project uses:

```python
StandardScaler
```

to standardise the features.

The scaled features are then used as input for the machine learning models.

This prevents variables with larger numerical values from dominating distance-based clustering algorithms.

---

# 7. Unsupervised Machine Learning

Because there is no predefined customer segment label in the dataset, **unsupervised machine learning** is used.

Five clustering algorithms are implemented:

1. DBSCAN
2. K-Means
3. Gaussian Mixture Model (GMM)
4. Hierarchical Agglomerative Clustering (HAC)
5. BIRCH

Each algorithm provides a different approach to identifying customer groups.

---

# 8. DBSCAN Clustering

**DBSCAN (Density-Based Spatial Clustering of Applications with Noise)** is applied to identify groups of customers based on the density of observations.

DBSCAN is useful because it can:

- Detect clusters with arbitrary shapes.
- Identify noise and unusual observations.
- Perform clustering without directly specifying the number of clusters.

The main parameters considered are:

- `eps`
- `min_samples`

The resulting clusters are analysed based on their RFM characteristics.

Customer segments are then interpreted according to Recency, Frequency and Monetary behaviour.

---

# 9. K-Means Clustering

K-Means is a centroid-based clustering algorithm used to divide customers into groups based on similarity.

The number of clusters is investigated using the **Elbow Method**.

Different values of K are tested and the point where the reduction in within-cluster variation becomes less significant is considered when selecting the optimal number of clusters.

The resulting clusters are visualised using scatter plots, including 3D visualisations of the RFM dimensions.

---

# 10. Gaussian Mixture Model (GMM)

Gaussian Mixture Model clustering is applied to identify customers belonging to different probabilistic distributions.

GMM is useful because it can identify clusters with different shapes and sizes.

The number of clusters is evaluated using clustering evaluation methods such as:

- Elbow analysis
- Silhouette Score

The resulting customer groups are then visualised and interpreted according to their RFM characteristics.

---

# 11. Hierarchical Agglomerative Clustering (HAC)

Hierarchical Agglomerative Clustering is applied using a bottom-up clustering approach.

Initially, each observation is treated as an individual cluster. Similar observations are then progressively merged until larger clusters are formed.

The analysis uses:

- Euclidean distance
- Ward linkage
- Dendrogram
- Silhouette Score

The dendrogram provides a visual representation of the hierarchical relationships between customers.

The Silhouette Score is used to help determine an appropriate number of customer segments.

---

# 12. BIRCH Clustering

**BIRCH (Balanced Iterative Reducing and Clustering using Hierarchies)** is also evaluated as a customer segmentation method.

BIRCH is designed to efficiently cluster observations by creating a hierarchical structure of clustering features.

The model is evaluated using the Silhouette Score and cluster visualisations.

The results indicate that BIRCH does not provide as clear a separation between customer segments as some of the other clustering approaches used in this project.

---

# 13. Cluster Evaluation

The clustering algorithms are compared using both quantitative and visual analysis.

The evaluation considers:

- Silhouette Score
- Cluster separation
- Cluster size
- RFM characteristics
- Visualisation of clusters
- Business interpretability

The purpose of the evaluation is to determine which clustering approach produces customer segments that are both statistically meaningful and useful from a business perspective.

---

# 14. KNN Classification

After customer segments are generated using the clustering algorithms, **K-Nearest Neighbours (KNN)** is applied as a classification model.

The cluster labels generated by the unsupervised algorithms are treated as the target classes.

The RFM variables are used as input features.

The purpose of KNN is to determine whether a new customer can be assigned to an existing customer segment based on their RFM characteristics.

Different K values are evaluated, including:

```text
K = 1
K = 3
K = 5
K = 7
```

The KNN models are evaluated for the customer segments generated by the different clustering algorithms.

---

# 15. Model Evaluation

The KNN classification models are evaluated using:

- Precision
- Recall
- F1 Score

The **F1 Score** is used as an important evaluation metric because it provides a balance between Precision and Recall.

The overall modelling workflow can therefore be represented as:

```text
DBSCAN → KNN → Evaluation
K-Means → KNN → Evaluation
GMM → KNN → Evaluation
HAC → KNN → Evaluation
BIRCH → KNN → Evaluation
```

The results are compared to identify which clustering approach produces customer segments that can be most effectively classified by KNN.

---

# 16. Customer Segment Interpretation

The resulting clusters are analysed based on their RFM characteristics.

The main objective is to understand what each cluster represents from a customer behaviour perspective.

Typical customer characteristics considered include:

### High-Value Customers

Customers with:

- Low Recency
- High Frequency
- High Monetary value

These customers represent an important source of revenue and should receive priority in retention strategies.

### Loyal Customers

Customers who purchase frequently and demonstrate relatively strong monetary value.

These customers can be encouraged to remain active through loyalty programmes and personalised rewards.

### At-Risk Customers

Customers with relatively high Recency but previously demonstrated purchasing behaviour.

These customers may require targeted reactivation campaigns.

### Low-Value or Inactive Customers

Customers characterised by:

- High Recency
- Low Frequency
- Low Monetary value

These customers may be managed using lower-cost marketing strategies.

---

# 17. Business Applications

The customer segmentation results can support several business decisions.

## Customer Retention

High-value and loyal customers can be targeted with:

- Loyalty programmes
- Exclusive rewards
- Membership benefits
- Personalised offers

## Customer Reactivation

At-risk customers can be targeted through:

- Limited-time promotions
- Discount campaigns
- Personalised recommendations
- Email notifications

## Targeted Marketing

Instead of applying the same marketing strategy to every customer, businesses can develop different strategies for different customer segments.

This can improve marketing efficiency and allow resources to be allocated to customers with the greatest potential value.

---

# 18. Key Findings

The analysis demonstrates that customer purchasing behaviour is not homogeneous.

The RFM framework allows customers to be differentiated according to:

- How recently they purchased.
- How frequently they purchase.
- How much they spend.

The clustering analysis also demonstrates that different machine learning algorithms can produce different customer segmentation structures.

The project shows that:

- RFM variables provide useful information for customer segmentation.
- Data cleaning is necessary before modelling.
- Correlation analysis helps understand relationships between customer behaviours.
- Outlier detection is important because extreme observations can influence clustering.
- Feature scaling is important before applying distance-based algorithms.
- Different clustering algorithms have different strengths and weaknesses.
- KNN can be used to classify customers into previously identified segments.
- Model comparison is necessary to identify an appropriate segmentation approach.

---

# 19. Business Recommendations

Based on the customer segmentation analysis, businesses can implement differentiated strategies for each customer group.

### High-value customers

Prioritise customer retention through:

- Exclusive rewards
- Premium membership
- Personalised offers
- Early access to products or promotions

### Loyal customers

Encourage continued engagement through:

- Loyalty points
- Regular promotions
- Cross-selling
- Personalised recommendations

### At-risk customers

Focus on reactivation through:

- Targeted discounts
- Time-limited offers
- Reminder campaigns
- Personalised communication

### Low-value customers

Use cost-efficient marketing channels such as:

- Email marketing
- General promotions
- Automated notifications

This approach allows marketing resources to be allocated according to customer value and behaviour.

---

# 20. Project Structure

```text
RFM-Customer-Segmentation/
│
├── RFM-Analysis-Project.ipynb
├── Group_4.txt
└── README.md
```

### RFM-Analysis-Project.ipynb

The main Jupyter Notebook containing the complete analysis:

- Data Understanding
- Data Cleaning
- Exploratory Data Analysis
- Summary Statistics
- Missing Value Analysis
- Distribution Analysis
- Correlation Analysis
- Outlier Detection
- Feature Scaling
- DBSCAN
- K-Means
- GMM
- Hierarchical Agglomerative Clustering
- BIRCH
- KNN Classification
- Model Evaluation
- Model Comparison
- Customer Segment Interpretation
- Business Recommendations

### Group_4.txt

The original RFM customer dataset used for the analysis.

---

# 21. Technologies Used

### Programming Language

- Python

### Development Environment

- Jupyter Notebook
- Anaconda
- TensorFlow Kernel / Python Environment

### Data Analysis

- Pandas
- NumPy

### Data Visualisation

- Matplotlib
- Seaborn

### Machine Learning

- Scikit-learn
- K-Means
- DBSCAN
- Gaussian Mixture Model
- Hierarchical Agglomerative Clustering
- BIRCH
- K-Nearest Neighbours

### Data Preprocessing

- Missing Value Handling
- Data Type Conversion
- Outlier Detection
- Winsorization
- Standard Scaling

---

# 22. Academic Context

**Programme:** MSc Financial Technology  
**Module:** Big Data Management in Finance  
**Assignment:** Assignment 1  
**Group:** Group 4

### Group Members

1. 2511577
2. 2502238
3. 2434544
4. 2402458
5. 2419369

---

# Conclusion

This project presents an end-to-end **RFM customer segmentation framework** using data analysis and machine learning.

The analysis begins with data understanding and cleaning, followed by Exploratory Data Analysis, distribution analysis, correlation analysis and outlier detection.

The cleaned RFM variables are then scaled before applying five unsupervised clustering algorithms: **DBSCAN, K-Means, GMM, Hierarchical Agglomerative Clustering and BIRCH**.

The resulting clusters are evaluated and subsequently used as labels for **KNN classification**. Precision, Recall and F1 Score are used to compare the predictive performance associated with the different clustering approaches.

Overall, the project demonstrates how RFM analysis combined with machine learning can be used to identify customer groups and translate customer behaviour into actionable business strategies for retention, reactivation and targeted marketing.
