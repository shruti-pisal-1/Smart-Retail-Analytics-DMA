"""Core data preprocessing, analytics, clustering, and Apriori helpers.

Separated from the Streamlit UI so business logic can be unit-tested cleanly.
"""

from __future__ import annotations

import inspect
import io
from datetime import date
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

REQUIRED_COLUMNS: tuple[str, ...] = (
    "TransactionID",
    "CustomerID",
    "Date",
    "Product",
    "Quantity",
    "UnitPrice",
)
ID_COLUMNS: tuple[str, ...] = ("TransactionID", "CustomerID", "Product")
DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data.csv"

WEEKDAY_ORDER: tuple[str, ...] = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


def _read_csv_with_fallback(source: str | Path | bytes | BinaryIO) -> pd.DataFrame:
    """Read CSV bytes/path/stream trying UTF-8 (with BOM handling) then Latin-1."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        raw_bytes = path.read_bytes()
    elif isinstance(source, bytes):
        raw_bytes = source
    else:
        raw_bytes = source.read()

    if not raw_bytes or not raw_bytes.strip():
        raise ValueError("The uploaded CSV file is empty.")

    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The CSV file contains no readable rows or headers.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"The CSV file could not be parsed: {exc}") from exc

    raise ValueError(f"Unable to decode CSV file encoding: {last_error}")


def _clean_string_series(series: pd.Series) -> pd.Series:
    """Convert identifier/product values to trimmed strings; blanks become <NA>."""
    cleaned = series.astype("string").str.strip()
    invalid_tokens = {"", "nan", "none", "null", "na", "n/a"}
    mask_invalid = cleaned.isna() | cleaned.str.lower().isin(invalid_tokens)
    return cleaned.mask(mask_invalid, pd.NA)


def load_and_clean_data(
    source: str | Path | bytes | BinaryIO = DEFAULT_DATA_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, validate, and clean retail transaction data.

    Handles missing optional ``TotalAmount`` column, BOM/encoding differences,
    whitespace headers/values, invalid dates, non-numeric or non-positive values,
    and reports detailed data quality metrics.
    """
    raw = _read_csv_with_fallback(source)
    if raw.empty and len(raw.columns) == 0:
        raise ValueError("The CSV file contains no columns or rows.")

    # Strip accidental whitespace around column headers.
    raw = raw.copy()
    raw.columns = [str(col).strip() for col in raw.columns]

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in raw.columns]
    if missing_cols:
        found = ", ".join(raw.columns) if len(raw.columns) else "(none)"
        raise ValueError(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Found columns: {found}."
        )

    raw_rows = len(raw)
    df = raw.copy()

    # Track exact duplicate rows in the raw input (informational).
    duplicate_rows = int(df.duplicated().sum())

    # Normalize identifier and product columns as clean strings.
    for col in ID_COLUMNS:
        df[col] = _clean_string_series(df[col])

    # Parse dates safely.
    raw_date_non_null = df["Date"].notna()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    invalid_date_rows = int((raw_date_non_null & df["Date"].isna()).sum())

    # Parse numeric columns safely (TotalAmount is optional).
    total_amount_was_missing = "TotalAmount" not in df.columns
    for col in ("Quantity", "UnitPrice"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)

    original_total: pd.Series | None = None
    if not total_amount_was_missing:
        original_total = pd.to_numeric(df["TotalAmount"], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )

    # Identify rows missing required fields before numeric positivity checks.
    missing_required_mask = df[list(REQUIRED_COLUMNS)].isna().any(axis=1)
    dropped_missing_or_invalid = int(missing_required_mask.sum())
    df = df.loc[~missing_required_mask].copy()

    # Remove non-positive quantities and negative unit prices.
    bad_numeric_mask = (df["Quantity"] <= 0) | (df["UnitPrice"] < 0)
    dropped_non_positive = int(bad_numeric_mask.sum())
    df = df.loc[~bad_numeric_mask].copy()

    # Cast clean string columns to standard Python str dtype for broad library compatibility.
    for col in ID_COLUMNS:
        df[col] = df[col].astype(str)

    # Recalculate TotalAmount cleanly whether or not it existed in the upload.
    df["TotalAmount"] = (df["Quantity"] * df["UnitPrice"]).round(2)

    recalculated_diff_rows = 0
    if original_total is not None and not df.empty:
        aligned_orig = original_total.loc[df.index]
        diff_mask = aligned_orig.isna() | ((aligned_orig - df["TotalAmount"]).abs() > 0.01)
        recalculated_diff_rows = int(diff_mask.sum())

    # Preserve clean integer formatting when all quantities are whole numbers.
    if not df.empty and np.isclose(df["Quantity"], np.round(df["Quantity"])).all():
        df["Quantity"] = df["Quantity"].round().astype("int64")

    # Sort chronologically for predictable previews and charts.
    df = df.sort_values(["Date", "TransactionID", "Product"]).reset_index(drop=True)

    # Keep canonical columns first, followed by any extra columns from user uploads.
    canonical = [*REQUIRED_COLUMNS, "TotalAmount"]
    extra = [col for col in df.columns if col not in canonical]
    df = df[canonical + extra]

    quality: dict[str, Any] = {
        "raw_rows": raw_rows,
        "clean_rows": len(df),
        "dropped_total": raw_rows - len(df),
        "dropped_missing_or_invalid": dropped_missing_or_invalid,
        "dropped_invalid_date": invalid_date_rows,
        "dropped_non_positive": dropped_non_positive,
        "duplicate_rows": duplicate_rows,
        "total_amount_was_missing": total_amount_was_missing,
        "recalculated_diff_rows": recalculated_diff_rows,
        "date_min": df["Date"].min().date() if not df.empty else None,
        "date_max": df["Date"].max().date() if not df.empty else None,
    }
    return df, quality


def filter_transactions(
    df: pd.DataFrame,
    date_range: tuple[date, ...] | list[date] | date | None,
    products: list[str] | None = None,
) -> tuple[pd.DataFrame, str | None]:
    """Apply date range and optional product filters safely.

    Returns ``(filtered_df, status_note)`` where ``status_note`` explains partial
    or corrected selections (such as selecting a single date or reversed range).
    """
    filtered = df.copy()
    note: str | None = None

    if isinstance(date_range, date):
        filtered = filtered[filtered["Date"].dt.date == date_range]
        note = f"Showing transactions for {date_range.isoformat()}. Pick an end date for a range."
    elif isinstance(date_range, (tuple, list)):
        if len(date_range) == 2:
            start_d, end_d = date_range[0], date_range[1]
            if start_d > end_d:
                start_d, end_d = end_d, start_d
                note = "Date range was reversed and has been adjusted automatically."
            filtered = filtered[
                (filtered["Date"].dt.date >= start_d) & (filtered["Date"].dt.date <= end_d)
            ]
        elif len(date_range) == 1:
            only_d = date_range[0]
            filtered = filtered[filtered["Date"].dt.date == only_d]
            note = f"Showing transactions for {only_d.isoformat()}. Select an end date to expand the range."

    if products:
        filtered = filtered[filtered["Product"].isin(products)]

    return filtered.reset_index(drop=True), note


def compute_sales_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute headline KPIs and aggregated tables for Dashboard and Sales Analytics."""
    total_revenue = float(df["TotalAmount"].sum())
    total_transactions = int(df["TransactionID"].nunique())
    unique_customers = int(df["CustomerID"].nunique())
    total_units = float(df["Quantity"].sum())
    unique_products = int(df["Product"].nunique())
    avg_order_value = total_revenue / total_transactions if total_transactions else 0.0
    avg_items_per_tx = total_units / total_transactions if total_transactions else 0.0

    # Product aggregation
    product_sales = (
        df.groupby("Product", as_index=False)
        .agg(
            Units=("Quantity", "sum"),
            Revenue=("TotalAmount", "sum"),
            Transactions=("TransactionID", "nunique"),
            AvgUnitPrice=("UnitPrice", "mean"),
        )
        .sort_values("Revenue", ascending=False)
        .reset_index(drop=True)
    )
    product_sales["Revenue"] = product_sales["Revenue"].round(2)
    product_sales["AvgUnitPrice"] = product_sales["AvgUnitPrice"].round(2)
    product_sales["RevenueSharePct"] = (
        (product_sales["Revenue"] / total_revenue * 100.0).round(2) if total_revenue > 0 else 0.0
    )

    # Monthly aggregation sorted chronologically
    monthly = (
        df.assign(_period=df["Date"].dt.to_period("M"))
        .groupby("_period", as_index=False)
        .agg(
            Revenue=("TotalAmount", "sum"),
            Transactions=("TransactionID", "nunique"),
            Units=("Quantity", "sum"),
            Customers=("CustomerID", "nunique"),
        )
        .sort_values("_period")
        .reset_index(drop=True)
    )
    monthly["Month"] = monthly["_period"].astype(str)
    monthly["Revenue"] = monthly["Revenue"].round(2)
    monthly["AvgOrderValue"] = np.where(
        monthly["Transactions"] > 0,
        (monthly["Revenue"] / monthly["Transactions"]).round(2),
        0.0,
    )
    monthly = monthly[["Month", "Revenue", "Transactions", "Units", "Customers", "AvgOrderValue"]]

    # Weekday aggregation
    weekday_raw = (
        df.assign(Weekday=df["Date"].dt.day_name())
        .groupby("Weekday", as_index=False)
        .agg(
            Revenue=("TotalAmount", "sum"),
            Transactions=("TransactionID", "nunique"),
            Units=("Quantity", "sum"),
        )
    )
    weekday_raw["Weekday"] = pd.Categorical(
        weekday_raw["Weekday"], categories=list(WEEKDAY_ORDER), ordered=True
    )
    weekday_sales = weekday_raw.sort_values("Weekday").reset_index(drop=True)
    weekday_sales["Weekday"] = weekday_sales["Weekday"].astype(str)
    weekday_sales["Revenue"] = weekday_sales["Revenue"].round(2)

    # Daily revenue (for sparklines)
    daily = (
        df.assign(Day=df["Date"].dt.date.astype(str))
        .groupby("Day", as_index=False)
        .agg(Revenue=("TotalAmount", "sum"), Transactions=("TransactionID", "nunique"))
        .sort_values("Day")
        .reset_index(drop=True)
    )
    daily["Revenue"] = daily["Revenue"].round(2)

    return {
        "kpis": {
            "total_revenue": total_revenue,
            "total_transactions": total_transactions,
            "unique_customers": unique_customers,
            "total_units": total_units,
            "unique_products": unique_products,
            "avg_order_value": avg_order_value,
            "avg_items_per_tx": avg_items_per_tx,
        },
        "product_sales": product_sales,
        "monthly_sales": monthly,
        "weekday_sales": weekday_sales,
        "daily_sales": daily,
    }


def compute_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Recency, Frequency, and Monetary features per customer."""
    if df.empty:
        return pd.DataFrame(columns=["CustomerID", "Recency", "Frequency", "Monetary", "AvgOrderValue"])

    ref_date = df["Date"].max() + pd.Timedelta(days=1)
    rfm = (
        df.groupby("CustomerID", as_index=False)
        .agg(
            Recency=("Date", lambda x: int((ref_date - x.max()).days)),
            Frequency=("TransactionID", "nunique"),
            Monetary=("TotalAmount", "sum"),
            Units=("Quantity", "sum"),
        )
        .sort_values("Monetary", ascending=False)
        .reset_index(drop=True)
    )
    rfm["Monetary"] = rfm["Monetary"].round(2)
    rfm["AvgOrderValue"] = np.where(
        rfm["Frequency"] > 0, (rfm["Monetary"] / rfm["Frequency"]).round(2), 0.0
    )
    return rfm


def _scale_rfm_features(rfm: pd.DataFrame) -> tuple[np.ndarray, int]:
    """Standardize RFM features safely, handling zero-variance columns."""
    features = rfm[["Recency", "Frequency", "Monetary"]].astype(float)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
    unique_points = int(len(np.unique(np.round(scaled, decimals=8), axis=0)))
    return scaled, unique_points


def _assign_segment_names(summary: pd.DataFrame) -> dict[str, str]:
    """Assign intuitive, deterministic business labels to K-Means clusters."""
    if summary.empty:
        return {}

    # Score clusters: lower Recency is better, higher Frequency & Monetary are better.
    def _norm(series: pd.Series, invert: bool = False) -> pd.Series:
        span = series.max() - series.min()
        if span == 0:
            return pd.Series(0.5, index=series.index)
        val = (series - series.min()) / span
        return 1.0 - val if invert else val

    score = (
        _norm(summary["AvgRecency"], invert=True)
        + _norm(summary["AvgFrequency"], invert=False)
        + _norm(summary["AvgMonetary"], invert=False)
    )
    ranked = score.sort_values(ascending=False).index.tolist()
    n = len(ranked)

    name_templates: dict[int, list[str]] = {
        2: ["High-Value Active", "Occasional / At Risk"],
        3: ["Champions", "Regular Buyers", "At Risk / Low Spend"],
        4: ["Champions", "Loyal Customers", "Moderate / Occasional", "At Risk / Dormant"],
        5: [
            "Champions",
            "Loyal Customers",
            "Promising",
            "Needs Attention",
            "At Risk / Dormant",
        ],
        6: [
            "Champions",
            "Loyal Customers",
            "Potential Loyalists",
            "Regular",
            "Needs Attention",
            "At Risk / Dormant",
        ],
    }
    labels = name_templates.get(
        n, [f"Tier {i + 1}" for i in range(n)]
    )
    return {str(summary.loc[idx, "Cluster"]): labels[rank] for rank, idx in enumerate(ranked)}


def evaluate_k_range(
    rfm: pd.DataFrame, max_k: int = 8
) -> tuple[pd.DataFrame, int]:
    """Compute inertia and silhouette score across feasible K values."""
    if len(rfm) < 3:
        return pd.DataFrame(columns=["K", "Inertia", "Silhouette"]), 0

    scaled, unique_points = _scale_rfm_features(rfm)
    upper_k = min(max_k, len(rfm) - 1, unique_points)
    if upper_k < 2:
        return pd.DataFrame(columns=["K", "Inertia", "Silhouette"]), unique_points

    rows = []
    for k in range(2, upper_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(scaled)
        n_labels = len(set(labels))
        sil = (
            float(silhouette_score(scaled, labels))
            if 1 < n_labels < len(scaled)
            else np.nan
        )
        rows.append(
            {
                "K": k,
                "Inertia": round(float(model.inertia_), 2),
                "Silhouette": round(sil, 4) if pd.notna(sil) else np.nan,
            }
        )
    return pd.DataFrame(rows), unique_points


def run_kmeans_segmentation(
    rfm: pd.DataFrame, requested_k: int
) -> tuple[pd.DataFrame, pd.DataFrame, float | None, str | None, int]:
    """Cluster customers with K-Means using safe edge-case handling.

    Returns ``(clustered_rfm, cluster_summary, silhouette, warning_msg, actual_k)``.
    """
    if len(rfm) < 3:
        return (
            rfm.copy(),
            pd.DataFrame(),
            None,
            "At least 3 unique customers are needed for K-Means clustering.",
            0,
        )

    scaled, unique_points = _scale_rfm_features(rfm)
    if unique_points < 2:
        return (
            rfm.copy(),
            pd.DataFrame(),
            None,
            "All customers have identical RFM values in this selection, so distinct clusters cannot be formed.",
            1,
        )

    max_valid_k = min(len(rfm) - 1, unique_points)
    k = max(2, min(int(requested_k), max_valid_k))
    warning_msg: str | None = None
    if k != int(requested_k):
        warning_msg = (
            f"Adjusted K from {requested_k} to {k} because only {unique_points} distinct "
            f"RFM profiles exist across {len(rfm)} customers."
        )

    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(scaled)
    n_labels = len(set(labels))

    if n_labels < k:
        note = (
            f"K-Means formed {n_labels} distinct cluster(s) instead of {k} due to "
            "closely overlapping RFM profiles."
        )
        warning_msg = f"{warning_msg} {note}".strip() if warning_msg else note

    silhouette: float | None = None
    if 1 < n_labels < len(scaled):
        silhouette = float(silhouette_score(scaled, labels))

    clustered = rfm.copy()
    clustered["Cluster"] = labels.astype(str)

    summary = (
        clustered.groupby("Cluster", as_index=False)
        .agg(
            Customers=("CustomerID", "count"),
            AvgRecency=("Recency", "mean"),
            AvgFrequency=("Frequency", "mean"),
            AvgMonetary=("Monetary", "mean"),
            TotalMonetary=("Monetary", "sum"),
        )
    )
    segment_map = _assign_segment_names(summary)
    summary["Segment"] = summary["Cluster"].map(segment_map)
    summary["SharePct"] = (summary["Customers"] / len(clustered) * 100.0).round(2)
    summary["AvgRecency"] = summary["AvgRecency"].round(2)
    summary["AvgFrequency"] = summary["AvgFrequency"].round(2)
    summary["AvgMonetary"] = summary["AvgMonetary"].round(2)
    summary["TotalMonetary"] = summary["TotalMonetary"].round(2)
    summary = summary[
        [
            "Cluster",
            "Segment",
            "Customers",
            "SharePct",
            "AvgRecency",
            "AvgFrequency",
            "AvgMonetary",
            "TotalMonetary",
        ]
    ].sort_values("AvgMonetary", ascending=False).reset_index(drop=True)

    clustered["Segment"] = clustered["Cluster"].map(segment_map)
    return clustered, summary, silhouette, warning_msg, n_labels


def _format_itemset(items: frozenset[Any]) -> str:
    """Format an itemset safely even if items were originally non-strings."""
    return ", ".join(sorted(str(item) for item in items))


def run_market_basket_analysis(
    df: pd.DataFrame,
    min_support: float = 0.04,
    min_confidence: float = 0.30,
    min_lift: float = 1.0,
    max_len: int | None = None,
) -> dict[str, Any]:
    """Run Apriori frequent itemset mining and association rule generation safely."""
    empty_rules = pd.DataFrame(
        columns=[
            "antecedents",
            "consequents",
            "rule",
            "support",
            "confidence",
            "lift",
            "leverage",
            "conviction",
        ]
    )
    empty_itemsets = pd.DataFrame(columns=["itemset", "length", "support"])

    if df.empty:
        return {
            "status": "insufficient_data",
            "message": "No transactions are available for Market Basket Analysis.",
            "basket_stats": {},
            "frequent_itemsets": empty_itemsets,
            "rules": empty_rules,
            "all_rules_count": 0,
        }

    # Ensure Product names are strictly strings and basket matrix is boolean.
    work = df[["TransactionID", "Product", "Quantity"]].copy()
    work["Product"] = work["Product"].astype(str)
    basket = (
        work.groupby(["TransactionID", "Product"])["Quantity"]
        .sum()
        .unstack(fill_value=0)
        .gt(0)
        .astype(bool)
    )

    n_transactions, n_products = basket.shape
    basket_sizes = basket.sum(axis=1)
    multi_item_tx = int((basket_sizes >= 2).sum())
    avg_basket_size = float(basket_sizes.mean()) if n_transactions else 0.0

    basket_stats = {
        "transactions": int(n_transactions),
        "products": int(n_products),
        "multi_item_transactions": multi_item_tx,
        "avg_basket_size": round(avg_basket_size, 2),
        "max_basket_size": int(basket_sizes.max()) if n_transactions else 0,
    }

    if n_transactions < 2 or n_products < 2:
        return {
            "status": "insufficient_data",
            "message": (
                "At least 2 transactions and 2 distinct products are required for "
                "association rule mining."
            ),
            "basket_stats": basket_stats,
            "frequent_itemsets": empty_itemsets,
            "rules": empty_rules,
            "all_rules_count": 0,
        }

    if multi_item_tx == 0:
        return {
            "status": "insufficient_data",
            "message": (
                "Every transaction in the current selection contains only 1 product, "
                "so co-purchase association rules cannot be discovered."
            ),
            "basket_stats": basket_stats,
            "frequent_itemsets": empty_itemsets,
            "rules": empty_rules,
            "all_rules_count": 0,
        }

    # Guard against memory blowups on wide uploaded CSVs using low_memory mode.
    use_low_memory = n_products > 50
    try:
        frequent = apriori(
            basket,
            min_support=float(min_support),
            use_colnames=True,
            max_len=max_len,
            low_memory=use_low_memory,
        )
    except MemoryError:
        return {
            "status": "error",
            "message": (
                "Too many combinations to mine with the current support threshold. "
                "Increase minimum support or set a smaller max itemset length."
            ),
            "basket_stats": basket_stats,
            "frequent_itemsets": empty_itemsets,
            "rules": empty_rules,
            "all_rules_count": 0,
        }

    if frequent.empty:
        return {
            "status": "empty",
            "message": (
                "No frequent itemsets found at this minimum support threshold. "
                "Try lowering minimum support."
            ),
            "basket_stats": basket_stats,
            "frequent_itemsets": empty_itemsets,
            "rules": empty_rules,
            "all_rules_count": 0,
        }

    freq_display = frequent.copy()
    freq_display["itemset"] = freq_display["itemsets"].apply(_format_itemset)
    freq_display["length"] = freq_display["itemsets"].apply(len)
    freq_display = (
        freq_display[["itemset", "length", "support"]]
        .sort_values(["support", "length"], ascending=[False, False])
        .reset_index(drop=True)
    )

    if int(freq_display["length"].max()) < 2:
        return {
            "status": "empty",
            "message": (
                "Only single-item frequent sets were found. Lower minimum support to "
                "discover multi-product combinations and association rules."
            ),
            "basket_stats": basket_stats,
            "frequent_itemsets": freq_display,
            "rules": empty_rules,
            "all_rules_count": 0,
        }

    # Build kwargs dynamically so mlxtend 0.23.0, 0.23.2+, and 0.25+ all work smoothly.
    ar_params = inspect.signature(association_rules).parameters
    ar_kwargs: dict[str, Any] = {
        "metric": "confidence",
        "min_threshold": float(min_confidence),
    }
    if "num_itemsets" in ar_params:
        ar_kwargs["num_itemsets"] = int(n_transactions)

    raw_rules = association_rules(frequent, **ar_kwargs)
    if raw_rules.empty:
        return {
            "status": "empty",
            "message": (
                "Frequent itemsets were found, but no rules met the minimum confidence "
                "threshold. Try lowering minimum confidence."
            ),
            "basket_stats": basket_stats,
            "frequent_itemsets": freq_display,
            "rules": empty_rules,
            "all_rules_count": 0,
        }

    rules = raw_rules.copy()
    rules["antecedents"] = rules["antecedents"].apply(_format_itemset)
    rules["consequents"] = rules["consequents"].apply(_format_itemset)
    rules["rule"] = rules["antecedents"] + " → " + rules["consequents"]

    for col in ("support", "confidence", "lift", "leverage", "conviction"):
        if col in rules.columns:
            rules[col] = pd.to_numeric(rules[col], errors="coerce")
            rules[col] = rules[col].replace([np.inf, -np.inf], np.nan)

    all_rules_count = len(rules)
    if min_lift > 0:
        rules = rules[rules["lift"].fillna(0) >= float(min_lift)].copy()

    if rules.empty:
        return {
            "status": "empty",
            "message": (
                f"{all_rules_count} rule(s) met the confidence threshold, but none met "
                f"lift ≥ {min_lift:.2f}. Lower the minimum lift filter."
            ),
            "basket_stats": basket_stats,
            "frequent_itemsets": freq_display,
            "rules": empty_rules,
            "all_rules_count": all_rules_count,
        }

    keep_cols = [
        c
        for c in ("antecedents", "consequents", "rule", "support", "confidence", "lift", "leverage", "conviction")
        if c in rules.columns
    ]
    rules = (
        rules[keep_cols]
        .sort_values(["lift", "confidence", "support"], ascending=False)
        .reset_index(drop=True)
    )

    return {
        "status": "ok",
        "message": None,
        "basket_stats": basket_stats,
        "frequent_itemsets": freq_display,
        "rules": rules,
        "all_rules_count": all_rules_count,
    }
