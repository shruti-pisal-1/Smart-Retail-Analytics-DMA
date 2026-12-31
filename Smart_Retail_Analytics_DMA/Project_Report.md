# SMART RETAIL ANALYTICS SYSTEM
## Data Mining and Analytics Mini Project Report

### Abstract
Retail businesses generate transaction data through daily sales. Analysing this data can reveal product performance, customer purchasing patterns, and customer groups. This project develops an interactive Streamlit dashboard that applies data validation and exploratory analysis, RFM-based K-Means clustering (with Elbow and Silhouette evaluation), and Apriori association rule mining (with Lift filtering and network visualization) to retail transaction datasets. A synthetic dataset is included so the project can be executed and demonstrated without access to private business data.

### 1. Introduction
Data Mining is the process of discovering useful patterns and knowledge from structured datasets. Retail analytics applies these techniques to transaction records to support inventory planning, customer understanding, cross-selling, and product placement. This project demonstrates an end-to-end data mining workflow using Python and Streamlit.

### 2. Problem Statement
Retail transaction records contain valuable operational insights that are difficult to interpret manually. A practical, interactive system is needed to validate raw sales data, summarise product and revenue trends, segment customers with similar purchasing behaviour, and discover products that frequently appear in the same shopping basket.

### 3. Objectives
- Validate and clean retail transaction CSV files safely (including missing `TotalAmount`, invalid dates, blanks, and invalid numeric entries).
- Identify top-selling products, monthly revenue trends, average order value, and day-of-week patterns.
- Segment customers using standardized RFM features and K-Means clustering, comparing quality across values of K.
- Discover frequent product combinations and positive associations using Apriori with Support, Confidence, and Lift controls.
- Present insights through an accessible, interactive dashboard supporting CSV upload and result downloads.

### 4. Proposed System
The system loads either the bundled synthetic dataset (`data.csv`) or a user-uploaded compatible CSV. Business logic is modularized in `analytics.py` while `app.py` renders five interactive modules:
1. **Dashboard** — Headline KPIs with monthly sparklines, analytical highlights, top 10 products, monthly trend with zoom/average line, weekday analysis, and filtered dataset preview.
2. **Sales Analytics** — Interactive ranking and Top-N product charts, dual-axis monthly revenue vs. transaction volume chart, and product revenue-share table.
3. **Customer Segmentation** — RFM engineering, K-Means clustering with safe edge-case guards, Elbow (Inertia) & Silhouette comparison chart, multi-shape cluster scatter plot, segment distribution donut, and segment labels.
4. **Market Basket Analysis** — Apriori mining with Support, Confidence, Lift, and max itemset size controls, rule search, Support vs. Confidence scatter plot, circular product association network graph, and frequent itemset explorer.
5. **About the Project** — Workflow diagram, mathematical definitions, CSV schema, run instructions, limitations, and future scope.

### 5. Tools and Technologies
- **Python 3.10+** — Core programming language
- **Pandas and NumPy** — Data loading, cleaning, aggregation, and feature engineering
- **Scikit-learn** — `StandardScaler`, `KMeans`, and `silhouette_score`
- **mlxtend** — `apriori` frequent itemset mining and `association_rules` generation
- **Streamlit & Apache ECharts (`st.echarts_chart`)** — Interactive, theme-aware web dashboard with light/dark mode support

### 6. Dataset Description
The included synthetic dataset (`data.csv`) contains **3,974** transaction line items spanning **2025-01-01 to 2025-12-31**, covering **1,200 unique transactions**, **180 unique customers**, **15 products**, **7,903 total units sold**, and **₹465,843 total revenue** with zero missing values or duplicates.

Fields:
- `TransactionID`: unique shopping transaction identifier (required)
- `CustomerID`: anonymised customer identifier (required)
- `Date`: transaction date (required)
- `Product`: product purchased (required)
- `Quantity`: number of units purchased, must be > 0 (required)
- `UnitPrice`: price per unit in rupees, must be >= 0 (required)
- `TotalAmount`: quantity multiplied by unit price (optional; recalculated automatically when missing or mismatched)

The dataset is synthetic and intended only for academic demonstration.

### 7. Methodology
**Step 1 — Data loading & validation:** Read CSV with UTF-8/BOM/Latin-1 fallback, trim header whitespace, validate required columns, and handle missing optional `TotalAmount`.

**Step 2 — Preprocessing:** Parse dates and numeric values safely, strip text identifiers, drop rows with missing/invalid required fields or non-positive quantities/negative prices, recalculate `TotalAmount`, and record a data quality summary.

**Step 3 — Exploratory analysis:** Compute KPIs (revenue, transactions, customers, units, AOV), product-level aggregations with revenue share, monthly trends, and weekday patterns.

**Step 4 — Customer segmentation:** Compute Recency (days since last purchase), Frequency (distinct transactions), and Monetary value (total spend) per customer. Standardise with `StandardScaler`, evaluate clustering quality across K using Inertia and Silhouette score, run `KMeans(n_init=10, random_state=42)`, and assign human-readable segment labels (*Champions*, *Loyal Customers*, *Regular Buyers*, *At Risk / Dormant*, etc.).

**Step 5 — Market basket analysis:** Transform transactions into a strict Boolean transaction–product matrix, run `apriori` (with `low_memory` mode for wide catalogs), and generate rules using `association_rules` with Support, Confidence, and Lift filtering. Visualize results via scatter plots, a directed circular network graph, and searchable tables.

**Step 6 — Visualisation & Export:** Present responsive, accessible ECharts visualizations and offer UTF-8 CSV exports across all analysis modules.

### 8. Algorithms
**K-Means:** An unsupervised clustering algorithm that partitions observations into K groups by minimising within-cluster sum of squared distances (Inertia). Clustering quality is additionally evaluated using the Silhouette score (range -1 to 1; higher indicates better separation).

**Apriori:** An association rule mining algorithm that discovers frequent itemsets using the downward-closure property (every subset of a frequent itemset must also be frequent). Rules `A -> B` are evaluated using:
- **Support:** `P(A ∪ B)` — frequency of the combination across all transactions.
- **Confidence:** `P(B | A) = Support(A ∪ B) / Support(A)` — reliability of the rule.
- **Lift:** `Confidence(A -> B) / Support(B)` — strength above random chance (`Lift > 1` indicates positive association).

### 9. Evaluation and Results
On the full synthetic dataset (`2025-01-01` to `2025-12-31`):
- **Sales overview:** ₹465,843 revenue across 1,200 transactions, 180 customers, and 7,903 units sold (average order value ₹388.20).
- **K-Means evaluation (K = 2 to 6):** Silhouette scores are K=2: `0.370`, K=3: `0.362`, K=4: `0.372` (highest), K=5: `0.352`, K=6: `0.315`.
- **Apriori (`min_support=0.04`, `min_confidence=0.30`):** 34 frequent itemsets and 47 association rules, highlighting strong co-purchase patterns such as `{Cheese, Tomato Sauce} -> {Pasta}` (lift `3.94`, confidence `0.91`) and `{Bananas, Milk} -> {Cereal}` (lift `3.88`, confidence `0.83`).

Results dynamically update when users filter dates/products, adjust hyperparameters, or upload custom CSV files.

### 10. Advantages
- Interactive, responsive, light/dark-themed dashboard with no database setup required.
- Robust CSV validation and edge-case protection (missing `TotalAmount`, small customer subsets, zero-variance RFM, single-item baskets, high thresholds).
- Compares clustering quality across K values visually using Elbow & Silhouette charts.
- Provides interactive association network visualization and CSV downloads for every analysis.
- Modular architecture (`analytics.py` + `app.py`) with automated unit and UI smoke tests.

### 11. Limitations
- Bundled dataset is synthetic, not real commercial data.
- Customer segments depend on the selected date range, product filters, and value of K.
- Association rules indicate co-occurrence, not causation.

### 12. Future Scope
- Connect to a live point-of-sale (POS) or SQL database.
- Add time-series forecasting for future sales and seasonal demand.
- Add personalized product recommendation features based on association rules.
- Include inventory monitoring and stock-out risk analysis.

### 13. Conclusion
The Smart Retail Analytics System demonstrates an end-to-end, resilient data mining workflow using Python. By combining validated preprocessing, exploratory sales analytics, RFM-based K-Means segmentation with cluster quality diagnostics, and Apriori market basket analysis with interactive visualizations, the system turns raw retail transaction logs into clear, exportable insights.

### References
1. J. Han, M. Kamber and J. Pei, *Data Mining: Concepts and Techniques*, Morgan Kaufmann.
2. Scikit-learn documentation: https://scikit-learn.org/
3. mlxtend documentation: https://rasbt.github.io/mlxtend/
4. Streamlit documentation: https://docs.streamlit.io/
5. Apache ECharts documentation: https://echarts.apache.org/
6. Pandas documentation: https://pandas.pydata.org/docs/
