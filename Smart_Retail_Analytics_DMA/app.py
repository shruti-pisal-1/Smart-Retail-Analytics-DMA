"""Smart Retail Analytics System — Data Mining and Analytics (DMA) Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics import (
    DEFAULT_DATA_PATH,
    REQUIRED_COLUMNS,
    compute_rfm,
    compute_sales_summary,
    evaluate_k_range,
    filter_transactions,
    load_and_clean_data,
    run_kmeans_segmentation,
    run_market_basket_analysis,
)

# Page configuration
st.set_page_config(
    page_title="Smart Retail Analytics — DMA",
    page_icon=":material/shopping_bag:",
    layout="wide",
)

CURRENCY_OPTIONS = {
    "INR (₹)": "₹",
    "USD ($)": "$",
    "EUR (€)": "€",
    "GBP (£)": "£",
}

CLUSTER_SYMBOLS = [
    "circle",
    "diamond",
    "triangle",
    "rect",
    "roundRect",
    "pin",
    "arrow",
    "circle",
]

NAV_PAGES = [
    "Dashboard",
    "Sales Analytics",
    "Customer Segmentation",
    "Market Basket Analysis",
    "About the Project",
]


@st.cache_data(show_spinner=False)
def load_default_dataset() -> tuple[pd.DataFrame, dict]:
    """Load and cache the bundled synthetic dataset."""
    return load_and_clean_data(DEFAULT_DATA_PATH)


@st.cache_data(show_spinner=False)
def load_uploaded_dataset(file_bytes: bytes, file_name: str) -> tuple[pd.DataFrame, dict]:
    """Load, validate, and cache an uploaded CSV file by content bytes."""
    _ = file_name  # Part of cache key for clarity
    return load_and_clean_data(file_bytes)


def fmt_currency(value: float, symbol: str, decimals: int = 0) -> str:
    """Format a monetary value with the selected currency symbol."""
    return f"{symbol}{value:,.{decimals}f}"


def fmt_qty(value: float) -> str:
    """Format quantity cleanly as int when whole, else 2 decimals."""
    if abs(value - round(value)) < 1e-6:
        return f"{int(round(value)):,}"
    return f"{value:,.2f}"


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Encode a dataframe as UTF-8 CSV bytes for download."""
    return df.to_csv(index=False).encode("utf-8")


# ---------------------------------------------------------------------------
# Sidebar: Dataset upload, navigation, and shared filters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### :material/shopping_bag: Smart Retail Analytics")
    st.caption("Data Mining & Analytics Dashboard")

    page = st.radio(
        "Navigation",
        NAV_PAGES,
        key="nav_page",
    )

    st.divider()
    st.markdown("**Data source**")
    uploaded = st.file_uploader(
        "Upload a compatible retail CSV",
        type=["csv"],
        key="uploaded_csv",
        help=(
            "Required columns: TransactionID, CustomerID, Date, Product, Quantity, UnitPrice. "
            "TotalAmount is optional and automatically calculated."
        ),
    )

try:
    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        data, quality = load_uploaded_dataset(raw_bytes, uploaded.name)
        source_label = uploaded.name
        is_sample = False
    else:
        data, quality = load_default_dataset()
        source_label = "data.csv (sample dataset)"
        is_sample = True
except Exception as exc:
    st.error(f"Could not load dataset: {exc}", title="Dataset loading failed")
    st.info(
        "Required CSV columns: `TransactionID`, `CustomerID`, `Date`, `Product`, "
        "`Quantity`, `UnitPrice`. `TotalAmount` is optional and recalculated automatically."
    )
    st.stop()

if data.empty:
    st.warning(
        "No usable rows remain after cleaning invalid, missing, or non-positive records.",
        title="Empty dataset",
    )
    st.stop()

min_date = data["Date"].min().date()
max_date = data["Date"].max().date()
all_products = sorted(data["Product"].unique().tolist())

# Reset date/product session values cleanly when the underlying dataset changes.
dataset_sig = f"{source_label}|{len(data)}|{min_date}|{max_date}"
if st.session_state.get("dataset_sig") != dataset_sig:
    st.session_state["dataset_sig"] = dataset_sig
    st.session_state["filter_date_range"] = (min_date, max_date)
    st.session_state["filter_products"] = []


def reset_filters() -> None:
    st.session_state["filter_date_range"] = (min_date, max_date)
    st.session_state["filter_products"] = []


with st.sidebar:
    if is_sample:
        st.info(
            f"Using bundled sample data ({quality['clean_rows']:,} rows). "
            "Synthetic dataset for academic demonstration."
        )
    else:
        st.success(f"Loaded `{source_label}` ({quality['clean_rows']:,} clean rows).")

    if quality["total_amount_was_missing"]:
        st.info("`TotalAmount` was missing and calculated as `Quantity × UnitPrice`.")
    elif quality["recalculated_diff_rows"] > 0:
        st.info(
            f"Recalculated `TotalAmount` for {quality['recalculated_diff_rows']:,} row(s) "
            "where it differed from `Quantity × UnitPrice`."
        )

    with st.expander("Data quality summary", icon=":material/fact_check:"):
        st.caption(f"Raw rows: **{quality['raw_rows']:,}**")
        st.caption(f"Clean rows used: **{quality['clean_rows']:,}**")
        st.caption(f"Dropped rows: **{quality['dropped_total']:,}**")
        if quality["dropped_missing_or_invalid"] > 0:
            st.caption(f"• Missing/invalid values: {quality['dropped_missing_or_invalid']:,}")
        if quality["dropped_invalid_date"] > 0:
            st.caption(f"• Invalid dates: {quality['dropped_invalid_date']:,}")
        if quality["dropped_non_positive"] > 0:
            st.caption(f"• Non-positive qty or negative price: {quality['dropped_non_positive']:,}")
        if quality["duplicate_rows"] > 0:
            st.caption(f"Exact duplicate rows detected: **{quality['duplicate_rows']:,}**")

    st.divider()
    st.markdown("**Filters & display**")

    date_range = st.date_input(
        "Date range",
        min_value=min_date,
        max_value=max_date,
        key="filter_date_range",
    )

    selected_products = st.multiselect(
        "Filter products (empty = all)",
        options=all_products,
        key="filter_products",
        placeholder="All products",
    )

    currency_choice = st.selectbox(
        "Currency display",
        options=list(CURRENCY_OPTIONS.keys()),
        index=0,
        key="currency_choice",
    )
    currency_sym = CURRENCY_OPTIONS[currency_choice]

    st.button(
        "Reset filters",
        icon=":material/restart_alt:",
        on_click=reset_filters,
        width="stretch",
    )

# Apply shared filters
filtered, filter_note = filter_transactions(
    data,
    date_range=date_range,
    products=selected_products if selected_products else None,
)

# Page header
st.title(f":material/analytics: Smart Retail Analytics", anchor=False)
active_scope_parts = [f"Source: {source_label}"]
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    s_d, e_d = sorted((date_range[0], date_range[1]))
    active_scope_parts.append(f"Dates: {s_d} to {e_d}")
elif isinstance(date_range, (tuple, list)) and len(date_range) == 1:
    active_scope_parts.append(f"Date: {date_range[0]}")
active_scope_parts.append(
    f"Products: {len(selected_products)} selected" if selected_products else f"Products: All ({len(all_products)})"
)
st.caption("  •  ".join(active_scope_parts))

if filter_note:
    st.info(filter_note)

if page != "About the Project" and filtered.empty:
    st.warning(
        "No transactions match the selected date range and product filters. "
        "Adjust the filters or click **Reset filters** in the sidebar.",
        title="No matching transactions",
    )
    st.stop()


# ---------------------------------------------------------------------------
# Module 1: Dashboard
# ---------------------------------------------------------------------------
if page == "Dashboard":
    summary = compute_sales_summary(filtered)
    kpis = summary["kpis"]
    monthly = summary["monthly_sales"]
    prod_sales = summary["product_sales"]
    weekday = summary["weekday_sales"]

    monthly_rev_spark = monthly["Revenue"].tolist() if len(monthly) > 1 else None
    monthly_tx_spark = monthly["Transactions"].tolist() if len(monthly) > 1 else None
    monthly_cust_spark = monthly["Customers"].tolist() if len(monthly) > 1 else None
    monthly_unit_spark = monthly["Units"].tolist() if len(monthly) > 1 else None
    monthly_aov_spark = monthly["AvgOrderValue"].tolist() if len(monthly) > 1 else None

    with st.grid(5, gap="small"):
        st.metric(
            "Total revenue",
            fmt_currency(kpis["total_revenue"], currency_sym),
            border=True,
            height="stretch",
            chart_data=monthly_rev_spark,
            chart_type="area",
            help="Sum of Quantity × UnitPrice across filtered transactions.",
        )
        st.metric(
            "Transactions",
            f"{kpis['total_transactions']:,}",
            border=True,
            height="stretch",
            chart_data=monthly_tx_spark,
            chart_type="bar",
            help="Number of distinct TransactionID values.",
        )
        st.metric(
            "Unique customers",
            f"{kpis['unique_customers']:,}",
            border=True,
            height="stretch",
            chart_data=monthly_cust_spark,
            chart_type="line",
            help="Number of distinct CustomerID values.",
        )
        st.metric(
            "Units sold",
            fmt_qty(kpis["total_units"]),
            border=True,
            height="stretch",
            chart_data=monthly_unit_spark,
            chart_type="bar",
            help="Total item quantities sold across all line items.",
        )
        st.metric(
            "Avg order value",
            fmt_currency(kpis["avg_order_value"], currency_sym, decimals=0),
            border=True,
            height="stretch",
            chart_data=monthly_aov_spark,
            chart_type="line",
            help="Total revenue divided by distinct transactions.",
        )

    # Quick analytical highlights
    top_prod = prod_sales.iloc[0]
    peak_month = monthly.sort_values("Revenue", ascending=False).iloc[0]
    with st.container(border=True):
        h1, h2, h3 = st.columns(3)
        h1.markdown(
            f"**Top revenue product:** {top_prod['Product']} "
            f"({fmt_currency(top_prod['Revenue'], currency_sym)} • {top_prod['RevenueSharePct']:.1f}%)"
        )
        h2.markdown(
            f"**Peak month:** {peak_month['Month']} "
            f"({fmt_currency(peak_month['Revenue'], currency_sym)})"
        )
        h3.markdown(
            f"**Avg items per basket:** {kpis['avg_items_per_tx']:.2f} units"
        )

    col_left, col_right = st.columns(2)
    with col_left.card(
        "Top 10 products by units sold",
        icon=":material/inventory_2:",
        caption="Ranked by total quantity sold in the selected window",
    ):
        top10 = prod_sales.sort_values("Units", ascending=False).head(10).sort_values("Units", ascending=True)
        chart_height = max(280, 60 + 26 * len(top10))
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "grid": {"left": "3%", "right": "8%", "top": "6%", "bottom": "8%", "containLabel": True},
                "dataset": {"source": top10[["Product", "Units", "Revenue"]]},
                "xAxis": {"type": "value", "name": "Units"},
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "name": "Units sold",
                        "encode": {"x": "Units", "y": "Product", "tooltip": ["Units", "Revenue"]},
                        "label": {"show": True, "position": "right"},
                    }
                ],
            },
            height=chart_height,
            alt=(
                f"Top 10 products by quantity sold, led by {top10.iloc[-1]['Product']} "
                f"with {fmt_qty(top10.iloc[-1]['Units'])} units"
            ),
        )

    with col_right.card(
        "Monthly revenue trend",
        icon=":material/trending_up:",
        caption="Total sales per month with average reference line",
    ):
        avg_monthly_rev = float(monthly["Revenue"].mean())
        trend_spec = {
            "tooltip": {"trigger": "axis"},
            "grid": {"left": "4%", "right": "5%", "top": "10%", "bottom": "18%", "containLabel": True},
            "dataset": {"source": monthly[["Month", "Revenue", "Transactions"]]},
            "xAxis": {"type": "category", "axisLabel": {"rotate": 30}},
            "yAxis": {"type": "value", "name": f"Revenue ({currency_sym})"},
            "series": [
                {
                    "type": "line",
                    "name": f"Revenue ({currency_sym})",
                    "smooth": True,
                    "symbolSize": 7,
                    "areaStyle": {"opacity": 0.14},
                    "encode": {"x": "Month", "y": "Revenue", "tooltip": ["Revenue", "Transactions"]},
                    "markLine": {
                        "silent": True,
                        "data": [{"yAxis": round(avg_monthly_rev, 2), "name": "Avg"}],
                        "label": {"formatter": "Avg: {c}"},
                    },
                }
            ],
        }
        if len(monthly) > 6:
            trend_spec["dataZoom"] = [{"type": "inside"}, {"type": "slider", "height": 18, "bottom": 4}]
        st.echarts_chart(
            trend_spec,
            height=max(280, 60 + 26 * min(len(top10), 10)),
            alt=f"Monthly revenue trend across {len(monthly)} month(s), peaking in {peak_month['Month']}",
        )

    with st.card(
        "Sales by day of week",
        icon=":material/calendar_month:",
        caption="Aggregated revenue and transaction count across weekdays",
    ):
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "legend": {},
                "grid": {"left": "3%", "right": "5%", "top": "14%", "bottom": "8%", "containLabel": True},
                "dataset": {"source": weekday[["Weekday", "Revenue", "Transactions"]]},
                "xAxis": {"type": "category"},
                "yAxis": [
                    {"type": "value", "name": f"Revenue ({currency_sym})"},
                    {"type": "value", "name": "Transactions"},
                ],
                "series": [
                    {
                        "type": "bar",
                        "name": f"Revenue ({currency_sym})",
                        "yAxisIndex": 0,
                        "encode": {"x": "Weekday", "y": "Revenue"},
                    },
                    {
                        "type": "line",
                        "name": "Transactions",
                        "yAxisIndex": 1,
                        "smooth": True,
                        "symbolSize": 7,
                        "encode": {"x": "Weekday", "y": "Transactions"},
                    },
                ],
            },
            height=290,
            alt="Revenue and transaction counts grouped by day of the week",
        )

    with st.card(
        "Filtered dataset preview",
        icon=":material/table_view:",
        caption=f"Showing first 50 of {len(filtered):,} cleaned transaction rows",
    ) as preview_card:
        preview_card.header_extras.download_button(
            "Download CSV",
            data=to_csv_bytes(filtered),
            file_name="filtered_retail_transactions.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        preview_df = filtered.head(50).copy()
        preview_df["Date"] = preview_df["Date"].dt.strftime("%Y-%m-%d")
        st.dataframe(
            preview_df,
            width="stretch",
            hide_index=True,
            column_config={
                "UnitPrice": st.column_config.NumberColumn("Unit Price", format=f"{currency_sym}%.2f"),
                "TotalAmount": st.column_config.NumberColumn("Total Amount", format=f"{currency_sym}%.2f"),
            },
            alt="Preview table of cleaned retail transactions matching active filters",
        )


# ---------------------------------------------------------------------------
# Module 2: Sales Analytics
# ---------------------------------------------------------------------------
elif page == "Sales Analytics":
    summary = compute_sales_summary(filtered)
    prod_sales = summary["product_sales"].copy()
    monthly = summary["monthly_sales"].copy()
    kpis = summary["kpis"]

    st.subheader("Sales analytics")
    st.caption("Compare product-level revenue, unit volume, pricing, and monthly sales velocity.")

    ctrl1, ctrl2 = st.columns([2, 1])
    with ctrl1:
        sort_by = st.segmented_control(
            "Rank products by",
            options=["Revenue", "Units", "Transactions"],
            default="Revenue",
            required=True,
            key="sales_sort_by",
        )
    with ctrl2:
        max_n = max(1, len(prod_sales))
        default_n = min(15, max_n)
        if max_n == 1:
            top_n = 1
            st.caption("Showing 1 available product.")
        else:
            top_n = st.slider(
                "Products shown in charts",
                min_value=1,
                max_value=max_n,
                value=default_n,
                key="sales_top_n",
            )

    ranked = prod_sales.sort_values(sort_by, ascending=False).head(top_n)
    chart_h = max(290, 60 + 26 * len(ranked))

    col_a, col_b = st.columns(2)
    with col_a.card(
        f"Revenue by product ({currency_sym})",
        icon=":material/payments:",
        caption=f"Top {len(ranked)} products ranked by {sort_by.lower()}",
    ):
        rev_chart_df = ranked.sort_values("Revenue", ascending=True)[["Product", "Revenue", "RevenueSharePct"]]
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "grid": {"left": "3%", "right": "10%", "top": "6%", "bottom": "8%", "containLabel": True},
                "dataset": {"source": rev_chart_df},
                "xAxis": {"type": "value", "name": f"Revenue ({currency_sym})"},
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "name": f"Revenue ({currency_sym})",
                        "encode": {"x": "Revenue", "y": "Product", "tooltip": ["Revenue", "RevenueSharePct"]},
                        "label": {"show": True, "position": "right"},
                    }
                ],
            },
            height=chart_h,
            alt=(
                f"Revenue comparison across top {len(rev_chart_df)} products, "
                f"highest is {rev_chart_df.iloc[-1]['Product']}"
            ),
        )

    with col_b.card(
        "Units sold by product",
        icon=":material/shopping_cart:",
        caption=f"Top {len(ranked)} products ranked by {sort_by.lower()}",
    ):
        unit_chart_df = ranked.sort_values("Units", ascending=True)[["Product", "Units", "Transactions"]]
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "grid": {"left": "3%", "right": "10%", "top": "6%", "bottom": "8%", "containLabel": True},
                "dataset": {"source": unit_chart_df},
                "xAxis": {"type": "value", "name": "Units"},
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "name": "Units sold",
                        "encode": {"x": "Units", "y": "Product", "tooltip": ["Units", "Transactions"]},
                        "label": {"show": True, "position": "right"},
                    }
                ],
            },
            height=chart_h,
            alt=(
                f"Units sold comparison across top {len(unit_chart_df)} products, "
                f"highest is {unit_chart_df.iloc[-1]['Product']}"
            ),
        )

    with st.card(
        "Monthly revenue vs transactions",
        icon=":material/show_chart:",
        caption="Dual-axis view showing order volume alongside total revenue",
    ):
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {},
                "grid": {"left": "4%", "right": "5%", "top": "14%", "bottom": "12%", "containLabel": True},
                "dataset": {"source": monthly[["Month", "Revenue", "Transactions", "AvgOrderValue"]]},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 30}},
                "yAxis": [
                    {"type": "value", "name": f"Revenue ({currency_sym})"},
                    {"type": "value", "name": "Transactions"},
                ],
                "series": [
                    {
                        "type": "bar",
                        "name": f"Revenue ({currency_sym})",
                        "yAxisIndex": 0,
                        "encode": {"x": "Month", "y": "Revenue"},
                    },
                    {
                        "type": "line",
                        "name": "Transactions",
                        "yAxisIndex": 1,
                        "smooth": True,
                        "symbolSize": 7,
                        "encode": {"x": "Month", "y": "Transactions"},
                    },
                ],
            },
            height=320,
            alt="Monthly revenue bars overlaid with transaction count line",
        )

    sorted_table = prod_sales.sort_values(sort_by, ascending=False).reset_index(drop=True)
    with st.card(
        "Product performance breakdown",
        icon=":material/table_chart:",
        caption=f"{len(sorted_table):,} products • Total revenue {fmt_currency(kpis['total_revenue'], currency_sym)}",
    ) as prod_card:
        prod_card.header_extras.download_button(
            "Download product CSV",
            data=to_csv_bytes(sorted_table),
            file_name="product_analysis.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        st.dataframe(
            sorted_table,
            width="stretch",
            hide_index=True,
            column_config={
                "Revenue": st.column_config.NumberColumn("Revenue", format=f"{currency_sym}%,.2f"),
                "AvgUnitPrice": st.column_config.NumberColumn("Avg Unit Price", format=f"{currency_sym}%.2f"),
                "RevenueSharePct": st.column_config.ProgressColumn(
                    "Revenue Share (%)",
                    min_value=0.0,
                    max_value=100.0,
                    format="%.1f%%",
                ),
            },
            alt="Full product performance table with units, revenue, transactions, average unit price, and share",
        )


# ---------------------------------------------------------------------------
# Module 3: Customer Segmentation (RFM + K-Means)
# ---------------------------------------------------------------------------
elif page == "Customer Segmentation":
    st.subheader("Customer segmentation using RFM & K-Means")
    st.caption(
        "Customers are grouped using standardized **Recency** (days since last purchase), "
        "**Frequency** (unique transactions), and **Monetary** (total spend) features."
    )

    rfm = compute_rfm(filtered)
    eval_df, unique_points = evaluate_k_range(rfm, max_k=6)

    if len(rfm) < 3:
        st.warning(
            f"Only {len(rfm)} unique customer(s) found in the current filter selection. "
            "At least 3 unique customers are needed for K-Means clustering.",
            title="Insufficient customers",
        )
        st.dataframe(rfm, width="stretch", hide_index=True, alt="RFM summary for available customers")
        st.stop()

    if unique_points < 2:
        st.warning(
            "All customers have identical Recency, Frequency, and Monetary values in the "
            "selected window, so K-Means cannot form distinct clusters.",
            title="No feature variation",
        )
        st.dataframe(rfm, width="stretch", hide_index=True, alt="RFM values with identical feature profiles")
        st.stop()

    max_k = min(6, len(rfm) - 1, unique_points)
    # Suggest the K with highest silhouette score from evaluation table.
    suggested_k = 3
    if not eval_df.empty and eval_df["Silhouette"].notna().any():
        suggested_k = int(eval_df.loc[eval_df["Silhouette"].idxmax(), "K"])
    default_k = min(suggested_k, max_k)

    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([2, 1, 1])
    with c_ctrl1:
        if max_k == 2:
            k_choice = 2
            st.info("Using **K = 2** (maximum valid clusters for the current distinct RFM profiles).")
        else:
            k_choice = st.slider(
                "Number of customer clusters (K)",
                min_value=2,
                max_value=max_k,
                value=max(2, min(default_k, max_k)),
                key="kmeans_k",
                help=f"Suggested K = {suggested_k} based on silhouette score.",
            )
    with c_ctrl2:
        x_axis_col = st.selectbox(
            "Scatter X-axis",
            options=["Frequency", "Recency", "Monetary"],
            index=0,
            key="rfm_x_axis",
        )
    with c_ctrl3:
        y_options = [c for c in ["Monetary", "Recency", "Frequency"] if c != x_axis_col]
        y_axis_col = st.selectbox(
            "Scatter Y-axis",
            options=y_options,
            index=0,
            key="rfm_y_axis",
        )

    clustered, cluster_summary, silhouette, warn_msg, actual_k = run_kmeans_segmentation(rfm, k_choice)
    if warn_msg:
        st.warning(warn_msg)

    with st.grid(4, gap="small"):
        st.metric("Customers clustered", f"{len(clustered):,}", border=True, height="stretch")
        st.metric("Active clusters", f"{actual_k}", border=True, height="stretch")
        st.metric(
            "Silhouette score",
            f"{silhouette:.3f}" if silhouette is not None else "N/A",
            border=True,
            height="stretch",
            help="Ranges from -1 to 1. Higher values indicate better-separated clusters.",
        )
        st.metric(
            "Suggested K",
            f"{suggested_k}",
            border=True,
            height="stretch",
            help="Value of K with the highest silhouette score across K = 2 to 6.",
        )

    col_scatter, col_dist = st.columns([3, 2])
    with col_scatter.card(
        f"Customer clusters: {x_axis_col} vs {y_axis_col}",
        icon=":material/scatter_plot:",
        caption="Distinct shapes and colors identify each cluster",
    ):
        segment_order = cluster_summary["Segment"].tolist()
        datasets = [{"source": clustered[["CustomerID", "Recency", "Frequency", "Monetary", "Segment", "Cluster"]]}]
        scatter_series = []
        for idx, seg_name in enumerate(segment_order):
            ds_idx = idx + 1
            datasets.append(
                {
                    "transform": {
                        "type": "filter",
                        "config": {"dimension": "Segment", "=": seg_name},
                    }
                }
            )
            scatter_series.append(
                {
                    "type": "scatter",
                    "name": seg_name,
                    "datasetIndex": ds_idx,
                    "symbol": CLUSTER_SYMBOLS[idx % len(CLUSTER_SYMBOLS)],
                    "symbolSize": 10,
                    "encode": {
                        "x": x_axis_col,
                        "y": y_axis_col,
                        "tooltip": ["CustomerID", "Recency", "Frequency", "Monetary", "Segment"],
                    },
                }
            )
        st.echarts_chart(
            {
                "legend": {"top": 0, "type": "scroll"},
                "tooltip": {"trigger": "item"},
                "grid": {"left": "5%", "right": "5%", "top": "14%", "bottom": "12%", "containLabel": True},
                "dataset": datasets,
                "xAxis": {"type": "value", "name": x_axis_col, "nameLocation": "middle", "nameGap": 26},
                "yAxis": {"type": "value", "name": y_axis_col},
                "series": scatter_series,
            },
            height=360,
            alt=f"Scatter plot of {len(clustered)} customers across {actual_k} K-Means segments by {x_axis_col} and {y_axis_col}",
        )

    with col_dist.card(
        "Segment share of customers",
        icon=":material/donut_large:",
        caption="Count and percentage of customers in each cluster",
    ):
        pie_df = cluster_summary[["Segment", "Customers"]].copy()
        st.echarts_chart(
            {
                "tooltip": {"trigger": "item", "formatter": "{b}: {c} customers ({d}%)"},
                "legend": {"bottom": 0, "type": "scroll"},
                "dataset": {"source": pie_df},
                "series": [
                    {
                        "type": "pie",
                        "radius": ["45%", "72%"],
                        "center": ["50%", "44%"],
                        "label": {"formatter": "{b}\n{d}%"},
                        "encode": {"itemName": "Segment", "value": "Customers"},
                    }
                ],
            },
            height=360,
            alt="Distribution of customers across RFM K-Means segments",
        )

    if not eval_df.empty and len(eval_df) >= 2:
        with st.card(
            "Model selection guide: Elbow & silhouette score",
            icon=":material/tune:",
            caption="Lower inertia indicates tighter clusters; higher silhouette indicates cleaner separation",
        ):
            eval_plot = eval_df.copy()
            eval_plot["K"] = eval_plot["K"].astype(str)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "legend": {},
                    "grid": {"left": "5%", "right": "6%", "top": "16%", "bottom": "12%", "containLabel": True},
                    "dataset": {"source": eval_plot[["K", "Inertia", "Silhouette"]]},
                    "xAxis": {"type": "category", "name": "K"},
                    "yAxis": [
                        {"type": "value", "name": "Inertia (WCSS)"},
                        {"type": "value", "name": "Silhouette"},
                    ],
                    "series": [
                        {
                            "type": "line",
                            "name": "Inertia (WCSS)",
                            "yAxisIndex": 0,
                            "symbolSize": 8,
                            "encode": {"x": "K", "y": "Inertia"},
                        },
                        {
                            "type": "line",
                            "name": "Silhouette",
                            "yAxisIndex": 1,
                            "symbolSize": 8,
                            "symbol": "diamond",
                            "encode": {"x": "K", "y": "Silhouette"},
                        },
                    ],
                },
                height=290,
                alt=f"Elbow inertia and silhouette scores across K from 2 to {eval_df['K'].max()}; peak silhouette at K={suggested_k}",
            )

    with st.card(
        "Cluster summary",
        icon=":material/summarize:",
        caption="Average RFM metrics and total revenue contribution per segment",
    ) as sum_card:
        sum_card.header_extras.download_button(
            "Download summary CSV",
            data=to_csv_bytes(cluster_summary),
            file_name="cluster_summary.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        st.dataframe(
            cluster_summary,
            width="stretch",
            hide_index=True,
            column_config={
                "SharePct": st.column_config.ProgressColumn("Share (%)", min_value=0.0, max_value=100.0, format="%.1f%%"),
                "AvgRecency": st.column_config.NumberColumn("Avg Recency (days)", format="%.1f"),
                "AvgFrequency": st.column_config.NumberColumn("Avg Frequency", format="%.2f"),
                "AvgMonetary": st.column_config.NumberColumn("Avg Monetary", format=f"{currency_sym}%,.2f"),
                "TotalMonetary": st.column_config.NumberColumn("Total Revenue", format=f"{currency_sym}%,.2f"),
            },
            alt="Summary statistics for each customer cluster including count, share, average recency, frequency, and monetary value",
        )

    with st.card(
        "Customer-level RFM segments",
        icon=":material/group:",
        caption="Filter by segment to inspect individual customers and export results",
    ) as cust_card:
        seg_filter = cust_card.header_extras.multiselect(
            "Filter segments",
            options=cluster_summary["Segment"].tolist(),
            default=[],
            placeholder="All segments",
            label_visibility="collapsed",
            key="seg_table_filter",
        )
        display_rfm = clustered if not seg_filter else clustered[clustered["Segment"].isin(seg_filter)]
        st.dataframe(
            display_rfm[["CustomerID", "Cluster", "Segment", "Recency", "Frequency", "Monetary", "AvgOrderValue"]],
            width="stretch",
            hide_index=True,
            column_config={
                "Monetary": st.column_config.NumberColumn("Monetary", format=f"{currency_sym}%,.2f"),
                "AvgOrderValue": st.column_config.NumberColumn("Avg Order Value", format=f"{currency_sym}%,.2f"),
            },
            alt="Customer-level RFM metrics with assigned cluster and segment label",
        )
        st.download_button(
            "Download customer segments CSV",
            data=to_csv_bytes(display_rfm),
            file_name="customer_segments.csv",
            mime="text/csv",
            icon=":material/download:",
        )


# ---------------------------------------------------------------------------
# Module 4: Market Basket Analysis (Apriori)
# ---------------------------------------------------------------------------
elif page == "Market Basket Analysis":
    st.subheader("Market basket analysis using Apriori")
    st.caption(
        "Discover products frequently purchased together in the same transaction. "
        "Note: association indicates co-occurrence, not causation."
    )

    p1, p2, p3, p4 = st.columns(4)
    with p1:
        min_support = st.slider(
            "Minimum support",
            min_value=0.01,
            max_value=0.30,
            value=0.04,
            step=0.01,
            key="apriori_support",
            help="Fraction of transactions containing an itemset.",
        )
    with p2:
        min_conf = st.slider(
            "Minimum confidence",
            min_value=0.10,
            max_value=1.00,
            value=0.30,
            step=0.05,
            key="apriori_conf",
            help="Probability of buying consequent given antecedent.",
        )
    with p3:
        min_lift = st.slider(
            "Minimum lift",
            min_value=0.50,
            max_value=5.00,
            value=1.00,
            step=0.10,
            key="apriori_lift",
            help="Lift > 1 indicates positive co-occurrence above random chance.",
        )
    with p4:
        max_len_label = st.selectbox(
            "Max itemset size",
            options=["No limit", "2 items", "3 items", "4 items"],
            index=0,
            key="apriori_max_len",
        )
    max_len = None if max_len_label == "No limit" else int(max_len_label.split()[0])

    result = run_market_basket_analysis(
        filtered,
        min_support=min_support,
        min_confidence=min_conf,
        min_lift=min_lift,
        max_len=max_len,
    )
    bstats = result["basket_stats"]
    freq_df = result["frequent_itemsets"]
    rules_df = result["rules"]

    if bstats:
        with st.grid(5, gap="small"):
            st.metric("Transactions", f"{bstats['transactions']:,}", border=True, height="stretch")
            st.metric("Products", f"{bstats['products']:,}", border=True, height="stretch")
            st.metric("Multi-item baskets", f"{bstats['multi_item_transactions']:,}", border=True, height="stretch")
            st.metric("Frequent itemsets", f"{len(freq_df):,}", border=True, height="stretch")
            st.metric("Rules found", f"{len(rules_df):,}", border=True, height="stretch")

    if result["status"] == "insufficient_data":
        st.warning(result["message"], title="Insufficient basket variety")
        st.stop()
    elif result["status"] == "error":
        st.error(result["message"], title="Apriori execution error")
        st.stop()
    elif result["status"] == "empty":
        st.info(result["message"], title="No matching association rules")
        if not freq_df.empty:
            with st.card("Frequent itemsets found", icon=":material/inventory:"):
                st.dataframe(
                    freq_df.head(25),
                    width="stretch",
                    hide_index=True,
                    column_config={"support": st.column_config.NumberColumn("Support", format="%.4f")},
                    alt="Frequent itemsets discovered above minimum support threshold",
                )
        st.stop()

    # Optional text filter for searching rules by product name.
    rule_search = st.text_input(
        "Search rules by product name",
        value="",
        placeholder="e.g. Bread, Pasta, Milk",
        key="mba_search",
    ).strip()

    if rule_search:
        mask = (
            rules_df["antecedents"].str.contains(rule_search, case=False, na=False)
            | rules_df["consequents"].str.contains(rule_search, case=False, na=False)
        )
        rules_view = rules_df[mask].reset_index(drop=True)
    else:
        rules_view = rules_df

    col_r1, col_r2 = st.columns(2)
    with col_r1.card(
        "Support vs confidence (sized by lift)",
        icon=":material/bubble_chart:",
        caption="Top rules plotted by co-occurrence metrics",
    ):
        if rules_view.empty:
            st.info(f"No rules contain `{rule_search}`.")
        else:
            scatter_rules = rules_view[["rule", "support", "confidence", "lift"]].copy()
            scatter_rules["support"] = scatter_rules["support"].round(4)
            scatter_rules["confidence"] = scatter_rules["confidence"].round(4)
            scatter_rules["lift"] = scatter_rules["lift"].round(3)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "item"},
                    "grid": {"left": "6%", "right": "6%", "top": "10%", "bottom": "14%", "containLabel": True},
                    "dataset": {"source": scatter_rules},
                    "xAxis": {"type": "value", "name": "Support", "nameLocation": "middle", "nameGap": 26},
                    "yAxis": {"type": "value", "name": "Confidence"},
                    "visualMap": {
                        "show": True,
                        "dimension": 3,
                        "min": float(scatter_rules["lift"].min()),
                        "max": max(float(scatter_rules["lift"].max()), float(scatter_rules["lift"].min()) + 0.1),
                        "right": 8,
                        "top": 8,
                        "text": ["High lift", "Low"],
                        "calculable": False,
                    },
                    "series": [
                        {
                            "type": "scatter",
                            "symbolSize": 14,
                            "encode": {
                                "x": "support",
                                "y": "confidence",
                                "tooltip": ["rule", "support", "confidence", "lift"],
                            },
                        }
                    ],
                },
                height=340,
                alt=f"Support versus confidence scatter plot for {len(scatter_rules)} association rules colored by lift",
            )

    with col_r2.card(
        "Top product association network",
        icon=":material/hub:",
        caption="Top 15 pairwise/group rules connected by lift strength",
    ):
        if rules_view.empty:
            st.info(f"No rules contain `{rule_search}`.")
        else:
            top_net = rules_view.head(15)
            nodes_set: set[str] = set()
            links = []
            for row in top_net.itertuples(index=False):
                ant = str(row.antecedents)
                con = str(row.consequents)
                nodes_set.add(ant)
                nodes_set.add(con)
                links.append(
                    {
                        "source": ant,
                        "target": con,
                        "value": round(float(row.lift), 2),
                        "lineStyle": {"width": max(1.5, min(6.0, float(row.lift)))},
                    }
                )
            nodes = [{"name": n, "symbolSize": 24} for n in sorted(nodes_set)]
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "item"},
                    "series": [
                        {
                            "type": "graph",
                            "layout": "circular",
                            "roam": True,
                            "label": {"show": True, "position": "right"},
                            "edgeSymbol": ["none", "arrow"],
                            "edgeSymbolSize": [4, 9],
                            "data": nodes,
                            "links": links,
                            "lineStyle": {"curveness": 0.18, "opacity": 0.75},
                        }
                    ],
                },
                height=340,
                alt=f"Circular network graph showing the top {len(links)} association rules between products",
            )

    with st.card(
        "Association rules table",
        icon=":material/rule:",
        caption=f"Showing {len(rules_view):,} rule(s) sorted by lift and confidence",
    ) as rules_card:
        rules_card.header_extras.download_button(
            "Download rules CSV",
            data=to_csv_bytes(rules_view),
            file_name="association_rules.csv",
            mime="text/csv",
            icon=":material/download:",
            disabled=rules_view.empty,
        )
        if rules_view.empty:
            st.info(f"No rules match `{rule_search}`. Clear the search box to see all rules.")
        else:
            st.dataframe(
                rules_view,
                width="stretch",
                hide_index=True,
                column_config={
                    "support": st.column_config.NumberColumn("Support", format="%.4f"),
                    "confidence": st.column_config.ProgressColumn(
                        "Confidence", min_value=0.0, max_value=1.0, format="%.2f"
                    ),
                    "lift": st.column_config.NumberColumn("Lift", format="%.3f"),
                    "leverage": st.column_config.NumberColumn("Leverage", format="%.4f"),
                    "conviction": st.column_config.NumberColumn("Conviction", format="%.3f"),
                },
                alt="Table of product association rules sorted by lift and confidence",
            )

    with st.card(
        "Top frequent itemsets",
        icon=":material/inventory:",
        caption=f"{len(freq_df):,} frequent itemset(s) meeting support ≥ {min_support:.2f}",
    ) as freq_card:
        freq_card.header_extras.download_button(
            "Download itemsets CSV",
            data=to_csv_bytes(freq_df),
            file_name="frequent_itemsets.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        st.dataframe(
            freq_df.head(30),
            width="stretch",
            hide_index=True,
            column_config={"support": st.column_config.NumberColumn("Support", format="%.4f")},
            alt="Top 30 frequent product itemsets ordered by support",
        )


# ---------------------------------------------------------------------------
# Module 5: About the Project
# ---------------------------------------------------------------------------
else:
    st.subheader("About the project")
    st.caption("Smart Retail Analytics System — Data Mining and Analytics (DMA) Mini Project")

    c1, c2 = st.columns(2)
    with c1.card("Problem statement", icon=":material/help_outline:"):
        st.markdown(
            "Retailers generate high volumes of daily transaction records, making it difficult "
            "to manually identify top-selling products, seasonal trends, distinct customer "
            "groups, or items frequently purchased together."
        )
    with c2.card("Objectives", icon=":material/flag:"):
        st.markdown(
            "- Clean and validate raw retail transaction CSV files safely.\n"
            "- Visualize product revenue, unit volume, and time trends.\n"
            "- Segment customers using RFM feature engineering and K-Means clustering.\n"
            "- Discover co-purchased product bundles using the Apriori algorithm.\n"
            "- Export actionable insights directly as CSV reports."
        )

    with st.card("System workflow", icon=":material/account_tree:"):
        st.mermaid_chart(
            """
            flowchart LR
                A["CSV Dataset / Upload"] --> B["Validation & Cleaning"]
                B --> C["Interactive Filters"]
                C --> D["Dashboard & Sales Analytics"]
                C --> E["RFM + K-Means Clustering"]
                C --> F["Apriori Market Basket"]
                D --> G["Insights & CSV Export"]
                E --> G
                F --> G
            """,
            alt="Data mining workflow from CSV upload and cleaning to sales analytics, K-Means segmentation, Apriori basket analysis, and CSV export",
        )

    with st.card("Algorithms and metrics", icon=":material/functions:"):
        st.markdown(
            "**1. RFM Feature Engineering & K-Means Clustering**\n"
            "- **Recency (R):** Days since a customer's most recent transaction.\n"
            "- **Frequency (F):** Number of unique transactions made by the customer.\n"
            "- **Monetary (M):** Total spend across all filtered transactions.\n"
            "- Features are standardized with `StandardScaler`, clustered via `KMeans`, "
            "and evaluated using **Inertia (Elbow method)** and **Silhouette score**."
        )
        st.markdown("**2. Apriori Association Rule Mining**")
        st.latex(r"\text{Support}(A \rightarrow B) = P(A \cup B)")
        st.latex(r"\text{Confidence}(A \rightarrow B) = \frac{\text{Support}(A \cup B)}{\text{Support}(A)}")
        st.latex(r"\text{Lift}(A \rightarrow B) = \frac{\text{Confidence}(A \rightarrow B)}{\text{Support}(B)}")
        st.caption("Lift > 1 indicates positive co-occurrence above random chance. Association does not imply causation.")

    with st.card("Expected CSV dataset schema", icon=":material/description:"):
        schema_df = pd.DataFrame(
            [
                {"Column": "TransactionID", "Required": "Yes", "Type": "String", "Description": "Unique shopping basket identifier"},
                {"Column": "CustomerID", "Required": "Yes", "Type": "String", "Description": "Anonymized customer identifier"},
                {"Column": "Date", "Required": "Yes", "Type": "Date", "Description": "Transaction date (e.g., YYYY-MM-DD)"},
                {"Column": "Product", "Required": "Yes", "Type": "String", "Description": "Product name"},
                {"Column": "Quantity", "Required": "Yes", "Type": "Numeric (> 0)", "Description": "Number of units purchased"},
                {"Column": "UnitPrice", "Required": "Yes", "Type": "Numeric (≥ 0)", "Description": "Price per unit"},
                {"Column": "TotalAmount", "Required": "No (recalculated)", "Type": "Numeric", "Description": "Quantity × UnitPrice"},
            ]
        )
        st.dataframe(schema_df, width="stretch", hide_index=True, alt="Schema table describing required and optional CSV columns")

    col_run, col_lim = st.columns(2)
    with col_run.card("How to run locally", icon=":material/terminal:"):
        st.code(
            "pip install -r requirements.txt\nstreamlit run app.py",
            language="bash",
        )
        st.caption(
            f"From repository root: `streamlit run Smart_Retail_Analytics_DMA/app.py`. "
            f"Required columns: {', '.join(REQUIRED_COLUMNS)}."
        )
    with col_lim.card("Limitations & future scope", icon=":material/info:"):
        st.markdown(
            "**Limitations:** The bundled `data.csv` is synthetic and intended strictly for "
            "academic demonstration. Customer segments and rules depend on active filters and hyperparameters.\n\n"
            "**Future scope:** Live POS database integration, time-series sales forecasting, "
            "personalized product recommendations, and inventory stock-out alerts."
        )
