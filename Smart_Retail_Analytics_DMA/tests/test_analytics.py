"""Automated unit tests and Streamlit AppTest checks for Smart Retail Analytics."""

from __future__ import annotations

import sys
import unittest
from datetime import date
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from analytics import (  # noqa: E402
    DEFAULT_DATA_PATH,
    compute_rfm,
    compute_sales_summary,
    evaluate_k_range,
    filter_transactions,
    load_and_clean_data,
    run_kmeans_segmentation,
    run_market_basket_analysis,
)


class TestDataLoadingAndCleaning(unittest.TestCase):
    def test_default_dataset_loads_cleanly(self) -> None:
        df, quality = load_and_clean_data(DEFAULT_DATA_PATH)
        self.assertEqual(len(df), 3974)
        self.assertEqual(quality["dropped_total"], 0)
        self.assertFalse(quality["total_amount_was_missing"])
        self.assertEqual(df["TransactionID"].nunique(), 1200)
        self.assertEqual(df["CustomerID"].nunique(), 180)
        self.assertEqual(df["Product"].nunique(), 15)
        self.assertAlmostEqual(float(df["TotalAmount"].sum()), 465843.0, places=2)

    def test_csv_without_total_amount_succeeds(self) -> None:
        csv_bytes = (
            "TransactionID,CustomerID,Date,Product,Quantity,UnitPrice\n"
            "T1,C1,2025-01-01,Milk,2,30\n"
            "T1,C1,2025-01-01,Bread,1,25\n"
            "T2,C2,2025-01-02,Milk,3,30\n"
        ).encode("utf-8")
        df, quality = load_and_clean_data(csv_bytes)
        self.assertTrue(quality["total_amount_was_missing"])
        self.assertEqual(len(df), 3)
        self.assertIn("TotalAmount", df.columns)
        self.assertAlmostEqual(float(df["TotalAmount"].sum()), 175.0, places=2)

    def test_csv_missing_required_column_raises_clear_error(self) -> None:
        csv_bytes = b"TransactionID,Date,Product,Quantity,UnitPrice\nT1,2025-01-01,Milk,1,20\n"
        with self.assertRaises(ValueError) as ctx:
            load_and_clean_data(csv_bytes)
        self.assertIn("CustomerID", str(ctx.exception))

    def test_empty_csv_raises(self) -> None:
        with self.assertRaises(ValueError):
            load_and_clean_data(b"   \n  ")

    def test_bom_whitespace_bad_dates_and_non_positive_rows_cleaned(self) -> None:
        csv_bytes = (
            " TransactionID , CustomerID , Date , Product , Quantity , UnitPrice , TotalAmount \n"
            "T1, C1 ,2025-01-01, Milk ,2,30,999\n"
            "T2,C2,not-a-date,Bread,1,20,20\n"
            "T3,C3,2025-01-03,Eggs,0,50,0\n"
            "T4,C4,2025-01-04,Butter,-1,40,-40\n"
            "T5,C5,2025-01-05,Tea,2,-10,-20\n"
            " ,C6,2025-01-06,Coffee,1,100,100\n"
            "T7,C7,2025-01-07,12345,2,15.5,31\n"
        ).encode("utf-8-sig")
        df, quality = load_and_clean_data(csv_bytes)
        self.assertEqual(len(df), 2)
        self.assertEqual(quality["dropped_total"], 5)
        self.assertEqual(quality["dropped_invalid_date"], 1)
        self.assertEqual(quality["dropped_non_positive"], 3)
        self.assertEqual(quality["recalculated_diff_rows"], 1)
        self.assertIn("Milk", df["Product"].tolist())
        self.assertIn("12345", df["Product"].tolist())


class TestDateAndProductFiltering(unittest.TestCase):
    def setUp(self) -> None:
        self.df, _ = load_and_clean_data(DEFAULT_DATA_PATH)

    def test_two_date_tuple_and_reversed_tuple(self) -> None:
        f1, n1 = filter_transactions(self.df, (date(2025, 1, 1), date(2025, 1, 31)))
        f2, n2 = filter_transactions(self.df, (date(2025, 1, 31), date(2025, 1, 1)))
        self.assertIsNone(n1)
        self.assertIsNotNone(n2)
        self.assertEqual(len(f1), len(f2))
        self.assertGreater(len(f1), 0)

    def test_single_date_and_one_tuple(self) -> None:
        d = self.df["Date"].min().date()
        f1, n1 = filter_transactions(self.df, d)
        f2, n2 = filter_transactions(self.df, (d,))
        self.assertEqual(len(f1), len(f2))
        self.assertTrue((f1["Date"].dt.date == d).all())
        self.assertIsNotNone(n1)
        self.assertIsNotNone(n2)

    def test_product_filter(self) -> None:
        f, _ = filter_transactions(self.df, (), products=["Bread", "Milk"])
        self.assertEqual(set(f["Product"].unique()), {"Bread", "Milk"})


class TestAnalyticsAndClustering(unittest.TestCase):
    def setUp(self) -> None:
        self.df, _ = load_and_clean_data(DEFAULT_DATA_PATH)

    def test_sales_summary_consistency(self) -> None:
        summary = compute_sales_summary(self.df)
        self.assertAlmostEqual(
            summary["product_sales"]["Revenue"].sum(),
            summary["kpis"]["total_revenue"],
            places=1,
        )
        self.assertEqual(len(summary["monthly_sales"]), 12)
        self.assertEqual(len(summary["weekday_sales"]), 7)

    def test_kmeans_normal_and_eval(self) -> None:
        rfm = compute_rfm(self.df)
        eval_df, unique_pts = evaluate_k_range(rfm, max_k=6)
        self.assertEqual(len(eval_df), 5)
        self.assertGreater(unique_pts, 50)
        clustered, summary, sil, warn, actual_k = run_kmeans_segmentation(rfm, requested_k=4)
        self.assertEqual(actual_k, 4)
        self.assertEqual(len(clustered), 180)
        self.assertEqual(summary["Customers"].sum(), 180)
        self.assertIsNotNone(sil)
        self.assertIsNone(warn)

    def test_kmeans_fewer_than_three_customers(self) -> None:
        tiny = pd.DataFrame(
            [
                {"CustomerID": "C1", "Recency": 1, "Frequency": 2, "Monetary": 100},
                {"CustomerID": "C2", "Recency": 3, "Frequency": 1, "Monetary": 50},
            ]
        )
        _, summary, sil, warn, actual_k = run_kmeans_segmentation(tiny, requested_k=3)
        self.assertTrue(summary.empty)
        self.assertIsNone(sil)
        self.assertIsNotNone(warn)
        self.assertEqual(actual_k, 0)

    def test_kmeans_exactly_three_customers_clamps_k(self) -> None:
        rfm3 = pd.DataFrame(
            [
                {"CustomerID": "C1", "Recency": 1, "Frequency": 5, "Monetary": 500},
                {"CustomerID": "C2", "Recency": 10, "Frequency": 2, "Monetary": 200},
                {"CustomerID": "C3", "Recency": 40, "Frequency": 1, "Monetary": 50},
            ]
        )
        _, summary, sil, warn, actual_k = run_kmeans_segmentation(rfm3, requested_k=3)
        self.assertEqual(actual_k, 2)
        self.assertEqual(len(summary), 2)
        self.assertIsNotNone(sil)
        self.assertIsNotNone(warn)

    def test_kmeans_identical_profiles_zero_variance(self) -> None:
        identical = pd.DataFrame(
            [
                {"CustomerID": f"C{i}", "Recency": 5, "Frequency": 1, "Monetary": 100}
                for i in range(5)
            ]
        )
        _, summary, sil, warn, actual_k = run_kmeans_segmentation(identical, requested_k=3)
        self.assertTrue(summary.empty)
        self.assertIsNone(sil)
        self.assertIsNotNone(warn)
        self.assertEqual(actual_k, 1)


class TestAprioriMarketBasket(unittest.TestCase):
    def setUp(self) -> None:
        self.df, _ = load_and_clean_data(DEFAULT_DATA_PATH)

    def test_default_dataset_rules(self) -> None:
        res = run_market_basket_analysis(self.df, min_support=0.04, min_confidence=0.30, min_lift=1.0)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(len(res["frequent_itemsets"]), 34)
        self.assertGreater(len(res["rules"]), 0)
        self.assertTrue((res["rules"]["lift"] >= 1.0).all())

    def test_high_support_returns_empty_gracefully(self) -> None:
        res = run_market_basket_analysis(self.df, min_support=0.95, min_confidence=0.50)
        self.assertEqual(res["status"], "empty")
        self.assertIsNotNone(res["message"])

    def test_high_confidence_returns_empty_gracefully(self) -> None:
        res = run_market_basket_analysis(self.df, min_support=0.04, min_confidence=0.99)
        self.assertEqual(res["status"], "empty")

    def test_single_item_transactions_handled(self) -> None:
        df = pd.DataFrame(
            [
                {"TransactionID": "T1", "CustomerID": "C1", "Date": pd.Timestamp("2025-01-01"), "Product": "Milk", "Quantity": 1, "UnitPrice": 30, "TotalAmount": 30},
                {"TransactionID": "T2", "CustomerID": "C2", "Date": pd.Timestamp("2025-01-02"), "Product": "Bread", "Quantity": 2, "UnitPrice": 25, "TotalAmount": 50},
            ]
        )
        res = run_market_basket_analysis(df, min_support=0.1, min_confidence=0.1)
        self.assertEqual(res["status"], "insufficient_data")

    def test_numeric_product_names_safe(self) -> None:
        df = pd.DataFrame(
            [
                {"TransactionID": "T1", "CustomerID": "C1", "Date": pd.Timestamp("2025-01-01"), "Product": 101, "Quantity": 1, "UnitPrice": 10, "TotalAmount": 10},
                {"TransactionID": "T1", "CustomerID": "C1", "Date": pd.Timestamp("2025-01-01"), "Product": 102, "Quantity": 1, "UnitPrice": 20, "TotalAmount": 20},
                {"TransactionID": "T2", "CustomerID": "C2", "Date": pd.Timestamp("2025-01-02"), "Product": 101, "Quantity": 1, "UnitPrice": 10, "TotalAmount": 10},
                {"TransactionID": "T2", "CustomerID": "C2", "Date": pd.Timestamp("2025-01-02"), "Product": 102, "Quantity": 1, "UnitPrice": 20, "TotalAmount": 20},
            ]
        )
        res = run_market_basket_analysis(df, min_support=0.5, min_confidence=0.5, min_lift=1.0)
        self.assertEqual(res["status"], "ok")
        self.assertIn("101", res["rules"]["antecedents"].tolist())


class TestStreamlitAppSmoke(unittest.TestCase):
    def test_all_five_pages_render_without_exception(self) -> None:
        app_path = str(APP_DIR / "app.py")
        at = AppTest.from_file(app_path, default_timeout=20)
        at.run()
        self.assertFalse(at.exception, f"Dashboard raised: {at.exception}")

        for page_name in (
            "Sales Analytics",
            "Customer Segmentation",
            "Market Basket Analysis",
            "About the Project",
            "Dashboard",
        ):
            at.radio(key="nav_page").set_value(page_name).run()
            self.assertFalse(at.exception, f"Page '{page_name}' raised: {at.exception}")

    def test_single_product_filter_edge_case(self) -> None:
        app_path = str(APP_DIR / "app.py")
        at = AppTest.from_file(app_path, default_timeout=20)
        at.run()
        at.multiselect(key="filter_products").set_value(["Bread"]).run()
        self.assertFalse(at.exception)

        # Sales Analytics with 1 product (slider max_n == 1 edge case)
        at.radio(key="nav_page").set_value("Sales Analytics").run()
        self.assertFalse(at.exception)

        # Market Basket Analysis with 1 product (insufficient basket variety)
        at.radio(key="nav_page").set_value("Market Basket Analysis").run()
        self.assertFalse(at.exception)
        self.assertTrue(len(at.warning) > 0)

        # Customer Segmentation with 1 product filter
        at.radio(key="nav_page").set_value("Customer Segmentation").run()
        self.assertFalse(at.exception)

    def test_empty_search_in_market_basket(self) -> None:
        app_path = str(APP_DIR / "app.py")
        at = AppTest.from_file(app_path, default_timeout=20)
        at.run()
        at.radio(key="nav_page").set_value("Market Basket Analysis").run()
        at.text_input(key="mba_search").set_value("ZZZ_NO_MATCH").run()
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main(verbosity=2)
