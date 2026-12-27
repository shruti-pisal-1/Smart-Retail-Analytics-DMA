# Smart Retail Analytics System — DMA Mini Project

## Overview
An interactive Data Mining and Analytics dashboard that analyses retail transactions using:
- Exploratory data analysis and sales visualisation
- K-Means customer segmentation using Recency, Frequency and Monetary (RFM) features
- Apriori frequent itemset mining and association rules

**Important:** `data.csv` is a synthetic dataset generated for academic demonstration. It is not real customer data.

## Requirements
- Python 3.9 or newer
- Internet connection for the first-time package installation

## Run on Windows
1. Extract the ZIP file.
2. Open the extracted `Smart_Retail_Analytics_DMA` folder in VS Code.
3. Open Terminal in VS Code.
4. (Optional but recommended) create a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
5. Install libraries:
   ```bash
   pip install -r requirements.txt
   ```
6. Start the application:
   ```bash
   streamlit run app.py
   ```
7. A browser tab should open automatically. If not, copy the local URL shown in the terminal (usually `http://localhost:8501`).

## Dashboard sections
- **Dashboard:** headline metrics, top products, monthly revenue and data preview.
- **Sales Analytics:** product-level units and revenue.
- **Customer Segmentation:** K-Means clustering of customers based on RFM features.
- **Market Basket Analysis:** Apriori frequent itemsets and association rules.
- **About the Project:** project overview and algorithm explanations.

## Dataset format for optional upload
CSV columns required: `TransactionID`, `CustomerID`, `Date`, `Product`, `Quantity`, `UnitPrice`.
`TotalAmount` is recalculated by the application.

## DMA concepts demonstrated
1. Data cleaning and preprocessing
2. Data aggregation and exploratory analysis
3. Feature engineering (RFM)
4. Unsupervised learning (K-Means clustering)
5. Association rule mining (Apriori)
6. Data visualisation and interpretation

## Troubleshooting
- If `streamlit` is not recognised, run `python -m streamlit run app.py`.
- If installation fails, check that Python 3.9+ is installed and retry `python -m pip install -r requirements.txt`.
- If Apriori reports no rules, lower the minimum support or confidence sliders.

## Academic note
The data is synthetic, and the patterns are for demonstration only. Mention this clearly in your presentation and do not claim that the results represent a real retailer.
