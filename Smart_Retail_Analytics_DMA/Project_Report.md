# SMART RETAIL ANALYTICS SYSTEM
## Data Mining and Analytics Mini Project Report

### Abstract
Retail businesses generate transaction data through daily sales. Analysing this data can reveal product performance, customer purchasing patterns and customer groups. This project develops an interactive dashboard that applies exploratory data analysis, K-Means clustering and Apriori association rule mining to a retail transaction dataset. The dashboard presents sales summaries, customer segments and product associations in an accessible form. A synthetic dataset is included so the project can be executed and demonstrated without access to private business data.

### 1. Introduction
Data Mining is the process of discovering useful patterns and knowledge from large datasets. Retail analytics applies these techniques to transaction records to support inventory planning, customer understanding and product placement. This project demonstrates a small end-to-end data mining workflow using Python.

### 2. Problem Statement
Retail transaction records may contain useful information that is difficult to interpret manually. A simple system is needed to summarise sales, identify groups of customers with similar purchasing behaviour and discover products that frequently appear in the same shopping basket.

### 3. Objectives
- Clean and analyse retail transaction data.
- Identify top-selling products and monthly revenue trends.
- Segment customers using K-Means clustering.
- Discover frequent product combinations using Apriori.
- Present findings through an interactive dashboard.

### 4. Proposed System
The user loads the included CSV dataset or uploads a compatible retail CSV. The application preprocesses the data and provides separate dashboard pages for sales analytics, customer segmentation and market basket analysis.

### 5. Tools and Technologies
- Python
- Pandas and NumPy for data handling
- Matplotlib for charts
- Scikit-learn for K-Means and feature scaling
- mlxtend for Apriori and association rules
- Streamlit for the dashboard

### 6. Dataset Description
The included synthetic dataset contains transaction-level product rows. Fields:
- TransactionID: unique shopping transaction
- CustomerID: anonymised customer identifier
- Date: transaction date
- Product: product purchased
- Quantity: number of units
- UnitPrice: price per unit in rupees
- TotalAmount: quantity multiplied by unit price

The dataset is synthetic and intended only for academic demonstration.

### 7. Methodology
**Step 1 — Data loading:** Read the CSV using Pandas.

**Step 2 — Preprocessing:** Convert dates and numeric columns to appropriate types, remove rows with missing required values and calculate TotalAmount.

**Step 3 — Exploratory analysis:** Aggregate quantity and revenue by product and revenue by month.

**Step 4 — Customer segmentation:** Calculate Recency (days since last purchase), Frequency (number of distinct transactions) and Monetary value (total spend) for each customer. Standardise these features and apply K-Means.

**Step 5 — Market basket analysis:** Convert transactions into a transaction-product Boolean matrix. Apply Apriori to find frequent itemsets and generate association rules using confidence. Interpret support, confidence and lift.

**Step 6 — Visualisation:** Display metrics, charts and result tables in Streamlit.

### 8. Algorithms
**K-Means:** An unsupervised clustering algorithm that partitions observations into K groups by minimising within-cluster distances to cluster centroids. In this project, each customer is represented by RFM features.

**Apriori:** An association rule mining algorithm that finds frequent itemsets. It uses the principle that every subset of a frequent itemset must also be frequent. Rules are evaluated using support, confidence and lift.

### 9. Evaluation and Results
The dashboard displays the number of transactions, unique customers, units sold and total revenue for the selected date range. It also displays product rankings, customer cluster summaries and association rules. Exact values depend on the dataset and selected filters. The synthetic data intentionally includes some co-purchase patterns to make the Apriori demonstration meaningful.

### 10. Advantages
- Beginner-friendly and interactive.
- Demonstrates two important data mining algorithms.
- Uses freely available Python libraries.
- Does not require a database server.
- Supports CSV upload and downloadable analysis results.

### 11. Limitations
- Dataset is synthetic, not real commercial data.
- Customer segments depend on the selected date range and K value.
- Association rules indicate co-occurrence, not causation.
- Results may change with a different dataset or parameter settings.

### 12. Future Scope
- Connect to a live point-of-sale database.
- Add forecasting for future sales.
- Compare clustering quality across different K values.
- Add product recommendation features.
- Include inventory and stock-out analysis.

### 13. Conclusion
The Smart Retail Analytics System demonstrates how data mining techniques can convert transaction records into understandable insights. K-Means groups customers based on purchasing behaviour, while Apriori identifies product combinations that frequently occur together. The Streamlit dashboard makes these analyses easy to explore and present.

### References
1. J. Han, M. Kamber and J. Pei, *Data Mining: Concepts and Techniques*, Morgan Kaufmann.
2. Scikit-learn documentation: https://scikit-learn.org/
3. mlxtend documentation: https://rasbt.github.io/mlxtend/
4. Streamlit documentation: https://docs.streamlit.io/
5. Pandas documentation: https://pandas.pydata.org/docs/
