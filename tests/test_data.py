import pandas as pd

from conftest import CSV, ROOT
import sys
sys.path.insert(0, str(ROOT / "data"))
from generate_data import generate  # noqa: E402


def test_csv_shape(raw):
    assert len(raw) == 6000
    assert list(raw.columns) == ["order_id", "order_date", "region", "store", "category", "product", "channel",
                                 "customer_type", "units", "unit_price", "discount", "revenue", "cost", "profit"]
    assert raw.order_id.is_unique


def test_generator_is_deterministic_and_matches_committed_csv():
    fresh = generate(6000, 42)
    committed = pd.read_csv(CSV)
    pd.testing.assert_frame_equal(fresh.reset_index(drop=True), committed, check_dtype=False)


def test_different_seed_changes_data():
    assert not generate(200, 1).equals(generate(200, 2))


def test_profit_is_revenue_minus_cost(raw):
    assert ((raw.revenue - raw.cost - raw.profit).abs() < 0.011).all()


def test_date_range(raw):
    assert raw.order_date.min() >= pd.Timestamp("2024-01-01")
    assert raw.order_date.max() <= pd.Timestamp("2025-12-31")


def test_value_domains(raw):
    assert set(raw.region) == {"North", "South", "East", "West", "Central"}
    assert set(raw.channel) == {"Online", "In-Store"}
    assert raw.units.min() >= 1
    assert raw.discount.between(0, 0.25).all()
