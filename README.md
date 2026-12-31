# Smart Retail Analytics — Data Mining and Analytics (DMA)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.57%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-K--Means-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![mlxtend](https://img.shields.io/badge/mlxtend-Apriori-2C7FB8)](https://rasbt.github.io/mlxtend/)

An interactive **Data Mining and Analytics (DMA)** dashboard built with **Streamlit** that transforms raw retail transaction CSV files into actionable insights across sales performance, customer segmentation (RFM + K-Means), and market basket analysis (Apriori).

> **Note:** The bundled dataset (`Smart_Retail_Analytics_DMA/data.csv`) is **synthetic** and created strictly for academic demonstration. It does not represent real customer or commercial store data.

---

## Problem Statement

Retail businesses collect large volumes of daily transaction records, making it difficult to manually track sales trends, understand customer value tiers, or identify products frequently bought together. Without automated analytics, retailers miss opportunities for targeted promotions, cross-selling, and inventory planning.

## Objectives

1. **Validate and clean** retail transaction CSV data reliably (handling missing `TotalAmount`, bad dates, blank strings, encoding differences, and invalid numeric values).
2. **Visualize sales performance** across KPIs, top products, monthly trends, and day-of-week demand.
3. **Segment customers** using standardized **RFM (Recency, Frequency, Monetary)** features and **K-Means clustering** with Elbow and Silhouette evaluation.
4. **Discover product associations** using the **Apriori** algorithm with interactive Support, Confidence, Lift, and itemset length controls.
5. **Deliver an accessible, interactive dashboard** with CSV upload, cross-page filtering, and downloadable CSV reports.

---

## Technologies Used

| Layer | Technologies |
| --- | --- |
| Language | Python 3.10+ |
| Web Dashboard | Streamlit (native theming, cards, KPI sparklines, Apache ECharts integration, Mermaid diagrams) |
| Data Processing | Pandas, NumPy |
| Customer Segmentation | Scikit-learn (`StandardScaler`, `KMeans`, `silhouette_score`) |
| Market Basket Analysis | mlxtend (`apriori`, `association_rules`) |
| Visualizations | Apache ECharts (via `st.echarts_chart` with light/dark theme support) |
| Testing | Python `unittest` & `streamlit.testing.v1.AppTest` |

---

## Features & Modules

### 1. Dashboard
- **Headline KPIs** with monthly sparklines: Total Revenue, Transactions, Unique Customers, Units Sold, and Average Order Value (AOV).
- **Analytical highlights:** Top revenue product, peak month, and average basket size.
- **Interactive charts:** Top 10 products by units sold, Monthly revenue trend (with average reference line & zoom slider), and Day-of-week revenue vs. transactions dual-axis chart.
- **Data preview & export:** View and download filtered, cleaned transactions as CSV.

### 2. Sales Analytics
- Interactive product ranking controls (by Revenue, Units, or Transactions) and Top-N slider.
- Revenue and Units Sold comparison bar charts dynamically scaled to product count.
- Dual-axis monthly revenue vs. transaction count chart.
- Full product performance breakdown table with revenue-share progress bars and CSV export (`product_analysis.csv`).

### 3. Customer Segmentation (RFM & K-Means)
- Automatic RFM feature engineering (Recency in days, Frequency of unique orders, Monetary spend).
- Safe edge-case handling for small customer counts (`< 3` customers), `K = 2..6` bounds, and identical/zero-variance RFM profiles.
- **Model selection guide:** Elbow method (Inertia / WCSS) and Silhouette Score chart with automatic suggested **K**.
- **Interactive cluster scatter plot** with selectable X/Y axes and distinct marker shapes + colors per cluster.
- **Segment distribution donut chart** and human-readable segment labels (*Champions*, *Loyal Customers*, *Regular Buyers*, *At Risk / Dormant*, etc.).
- Filterable customer-level table and CSV downloads (`cluster_summary.csv`, `customer_segments.csv`).

### 4. Market Basket Analysis (Apriori)
- Interactive sliders for **Minimum Support**, **Minimum Confidence**, **Minimum Lift**, and **Max Itemset Size**.
- Built-in product name search to inspect rules involving specific items.
- **Support vs. Confidence scatter plot** colored by Lift.
- **Product association network graph** displaying the top 15 rules as a directed circular network.
- Detailed rules table (Support, Confidence, Lift, Leverage, Conviction) and Frequent Itemsets table with CSV exports (`association_rules.csv`, `frequent_itemsets.csv`).
- Graceful handling of single-item baskets, numeric product codes, high thresholds, and empty result sets.

### 5. About the Project
- Problem statement, objectives, Mermaid workflow diagram, algorithm formulas (RFM, K-Means, Support/Confidence/Lift), CSV schema reference, run instructions, limitations, and future scope.

### Global Sidebar Controls
- **CSV Upload** with automatic validation and a collapsible **Data Quality Summary** (raw vs. clean rows, dropped records, missing/recalculated `TotalAmount`, duplicate count).
- **Date Range Filter** (handles single-date, reversed-range, and full-range selections safely).
- **Product Multi-Select Filter** and **Currency Display** switcher (`₹`, `$`, `€`, `£`).
- **One-click Reset Filters** button.

---

## Dataset Description

The included synthetic dataset (`Smart_Retail_Analytics_DMA/data.csv`) contains:

| Metric | Value |
| --- | --- |
| Total rows | 3,974 line items |
| Unique transactions | 1,200 |
| Unique customers | 180 |
| Unique products | 15 (`Apples`, `Bananas`, `Bread`, `Butter`, `Cereal`, `Cheese`, `Chips`, `Coffee`, `Eggs`, `Juice`, `Milk`, `Pasta`, `Rice`, `Tea`, `Tomato Sauce`) |
| Date range | `2025-01-01` to `2025-12-31` |
| Total units sold | 7,903 |
| Total revenue | ₹465,843 |
| Missing values / duplicates | 0 / 0 |

### CSV Upload Format

| Column | Required | Type | Notes |
| --- | --- | --- | --- |
| `TransactionID` | Yes | String | Unique basket/order ID |
| `CustomerID` | Yes | String | Customer identifier |
| `Date` | Yes | Date | Parseable date string (e.g. `YYYY-MM-DD`) |
| `Product` | Yes | String | Item name (numeric codes are converted safely to strings) |
| `Quantity` | Yes | Numeric (`> 0`) | Rows with zero/negative/non-numeric values are dropped |
| `UnitPrice` | Yes | Numeric (`>= 0`) | Rows with negative/non-numeric values are dropped |
| `TotalAmount` | **No** | Numeric | Optional — automatically calculated as `Quantity × UnitPrice` |

---

## Project Structure

```text
Smart-Retail-Analytics-DMA/
├── .gitignore
├── README.md
└── Smart_Retail_Analytics_DMA/
    ├── .streamlit/
    │   └── config.toml                # Light/dark BI dashboard theme
    ├── analytics.py                   # Data cleaning, KPIs, RFM/K-Means, Apriori logic
    ├── app.py                         # Interactive Streamlit dashboard (5 modules)
    ├── data.csv                       # Synthetic retail transaction dataset
    ├── requirements.txt               # Python dependencies
    ├── README.md                      # Module-level quickstart guide
    ├── Project_Report.md              # Project report (Markdown)
    ├── DMA_Project_Report.docx        # Formatted project report (Word)
    ├── DMA_Project_Presentation.pptx  # Project presentation slides
    └── tests/
        └── test_analytics.py          # Automated unit & AppTest checks
```

---

## Installation Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/shruti-pisal-1/Smart-Retail-Analytics-DMA.git
   cd Smart-Retail-Analytics-DMA
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   # Windows (PowerShell)
   python -m venv Smart_Retail_Analytics_DMA/.venv
   Smart_Retail_Analytics_DMA\.venv\Scripts\Activate.ps1

   # macOS / Linux
   python3 -m venv Smart_Retail_Analytics_DMA/.venv
   source Smart_Retail_Analytics_DMA/.venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r Smart_Retail_Analytics_DMA/requirements.txt
   ```

---

## How to Run the Application

From the **repository root**:
```bash
streamlit run Smart_Retail_Analytics_DMA/app.py
```

Or from inside the **`Smart_Retail_Analytics_DMA`** folder:
```bash
cd Smart_Retail_Analytics_DMA
streamlit run app.py
```

Open the local URL printed in the terminal (default: `http://localhost:8501`).

### Running Automated Tests
```bash
python Smart_Retail_Analytics_DMA/tests/test_analytics.py
```

---

## Screenshots

> Add captured screenshots of the running dashboard in a `docs/screenshots/` folder and link them below.

| Module | Preview |
| --- | --- |
| Dashboard | _KPI cards, top 10 products, monthly trend, weekday analysis, and filtered preview_ |
| Sales Analytics | _Product rankings, dual-axis monthly trend, and performance share table_ |
| Customer Segmentation | _RFM scatter plot, segment donut, Elbow/Silhouette guide, and cluster summaries_ |
| Market Basket Analysis | _Support vs. Confidence plot, association network graph, and rules table_ |
| About the Project | _Mermaid workflow diagram, formulas, CSV schema, and setup instructions_ |

---

## Limitations

- The bundled dataset is **synthetic** and intended for academic demonstration only.
- Customer clusters depend on the selected date range, active product filters, and chosen `K`.
- Association rules reflect **co-occurrence**, not causal relationships.

## Future Scope

- Live point-of-sale (POS) or SQL database connectivity with scheduled refreshes.
- Time-series sales forecasting (e.g., Prophet / ARIMA / gradient boosting).
- Personalized next-item recommendation engine using basket rules and collaborative filtering.
- Inventory monitoring, reorder-point calculations, and stock-out risk alerts.
- Multi-store and regional profitability comparison.

---

## License

Developed for academic demonstration as part of the **Data Mining and Analytics (DMA)** mini project.
