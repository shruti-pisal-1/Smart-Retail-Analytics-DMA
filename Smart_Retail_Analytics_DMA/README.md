# Smart Retail Analytics System — DMA Mini Project

An interactive Data Mining and Analytics dashboard built with Streamlit, Pandas, Scikit-learn, mlxtend, and Apache ECharts (`st.echarts_chart`).

> **Important:** `data.csv` is a synthetic dataset generated for academic demonstration. It is not real customer data.

## Quick Start (Windows / macOS / Linux)

1. Navigate to `Smart_Retail_Analytics_DMA`:
   ```bash
   cd Smart_Retail_Analytics_DMA
   ```
2. (Recommended) Create and activate a virtual environment:
   ```bash
   # Windows PowerShell
   python -m venv .venv
   .venv\Scripts\Activate.ps1

   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Launch the dashboard:
   ```bash
   streamlit run app.py
   ```
5. Open `http://localhost:8501` in your browser if it does not open automatically.

You can also run from the repository root:
```bash
streamlit run Smart_Retail_Analytics_DMA/app.py
```

## Modules

- **Dashboard:** KPIs with sparklines, highlights, top 10 products, monthly trend (with zoom & average line), day-of-week chart, dataset preview, and CSV export.
- **Sales Analytics:** Interactive sorting and Top-N charts, dual-axis monthly revenue vs. transactions chart, revenue-share breakdown table, and CSV export.
- **Customer Segmentation:** RFM feature engineering, safe K-Means clustering, Elbow & Silhouette evaluation chart with suggested `K`, multi-shape scatter plot, segment donut, filterable customer table, and CSV exports.
- **Market Basket Analysis:** Apriori mining with Support, Confidence, Lift, and itemset length controls, rule search, Support vs. Confidence plot, circular association network graph, rules & frequent itemsets tables, and CSV exports.
- **About the Project:** Problem statement, objectives, Mermaid workflow diagram, algorithm formulas, CSV schema, limitations, and future scope.

## Compatible CSV Upload Format

Required columns: `TransactionID`, `CustomerID`, `Date`, `Product`, `Quantity`, `UnitPrice`.
Optional column: `TotalAmount` (automatically calculated as `Quantity × UnitPrice` when missing or mismatched).

The loader handles UTF-8/BOM/Latin-1 encodings, extra header whitespace, blank strings, invalid dates, non-positive quantities, negative unit prices, and reports dropped rows in the sidebar **Data quality summary**.

## Automated Tests

```bash
python tests/test_analytics.py
```

## Troubleshooting

- If `streamlit` is not recognized, run `python -m streamlit run app.py`.
- If Apriori returns no rules, lower **Minimum support**, **Minimum confidence**, or **Minimum lift**.
- If K-Means reports insufficient customers, widen the date range or clear product filters.

For the full project documentation, dataset metrics, and future scope, see the repository root [`../README.md`](../README.md) and [`Project_Report.md`](Project_Report.md).
