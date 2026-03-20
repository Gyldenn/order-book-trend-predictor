"""
Tests for the OrderBook class.

These tests use synthetic events with known expected outputs so that
any regression in the book reconstruction logic is immediately visible.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.orderbook.orderbook import OrderBook, FEATURE_NAMES, N_LEVELS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_event(side, position, price, quantity, timestamp=1_000_000_000):
    return {
        "side": side,
        "position": position,
        "price": price,
        "quantity": quantity,
        "fecha_nano": timestamp,
    }


def make_df(*events):
    return pd.DataFrame(list(events))


# ---------------------------------------------------------------------------
# Basic construction
# ---------------------------------------------------------------------------

def test_init_empty_book():
    df = make_df(make_event("BI", 1, 100.0, 1000.0))
    book = OrderBook(df)
    assert book.best_bid == 0.0
    assert book.best_offer == 0.0
    assert book.bid.shape == (N_LEVELS, 2)
    assert book.offer.shape == (N_LEVELS, 2)


def test_missing_columns_raises():
    df = pd.DataFrame({"side": ["BI"], "fecha_nano": [1]})
    with pytest.raises(ValueError, match="Missing columns"):
        OrderBook(df)


# ---------------------------------------------------------------------------
# Bid / offer update
# ---------------------------------------------------------------------------

def test_bid_update():
    events = [
        make_event("BI", 1, 100.0, 500.0, 1),
        make_event("BI", 2, 99.5,  300.0, 1),
    ]
    book = OrderBook(make_df(*events))
    book.update()
    # best bid should be 100.0 (level 1, highest)
    assert book.best_bid == pytest.approx(100.0)


def test_offer_update():
    events = [
        make_event("OF", 1, 100.1, 200.0, 1),
        make_event("OF", 2, 100.2, 150.0, 1),
    ]
    book = OrderBook(make_df(*events))
    book.update()
    # best offer should be 100.1 (level 1, lowest)
    assert book.best_offer == pytest.approx(100.1)


def test_spread_is_nonnegative():
    events = [
        make_event("BI", 1, 100.0,  500.0, 1),
        make_event("OF", 1, 100.05, 200.0, 1),
    ]
    book = OrderBook(make_df(*events))
    book.update()
    features = book.get_features()
    spread = features[FEATURE_NAMES.index("spread")]
    assert spread >= 0.0


# ---------------------------------------------------------------------------
# TRADE event
# ---------------------------------------------------------------------------

def test_trade_deducts_from_bid():
    events = [
        make_event("BI",    1, 100.0, 1000.0, 1),
        make_event("OF",    1, 100.1,  500.0, 1),
        make_event("TRADE", 0, 100.0,  200.0, 2),  # trade at bid price
    ]
    book = OrderBook(make_df(*events))
    book.update()  # processes ts=1 (BI + OF)
    book.update()  # processes ts=2 (TRADE)
    # bid at 100.0 should now have 1000 - 200 = 800
    bid_qty = book.bid[0, 1]
    assert bid_qty == pytest.approx(800.0)


# ---------------------------------------------------------------------------
# Book sorting
# ---------------------------------------------------------------------------

def test_bids_sorted_descending():
    events = [
        make_event("BI", 1, 99.0, 100.0, 1),
        make_event("BI", 2, 100.0, 200.0, 1),  # higher price at level 2
        make_event("BI", 3, 98.5, 50.0, 1),
    ]
    book = OrderBook(make_df(*events))
    book.update()
    # After sort: level 0 = 100.0, level 1 = 99.0, level 2 = 98.5
    assert book.bid[0, 0] >= book.bid[1, 0]
    assert book.bid[1, 0] >= book.bid[2, 0]


def test_offers_sorted_ascending():
    events = [
        make_event("OF", 1, 101.0, 100.0, 1),
        make_event("OF", 2, 100.1, 200.0, 1),  # lower price at level 2
        make_event("OF", 3, 102.0, 50.0, 1),
    ]
    book = OrderBook(make_df(*events))
    book.update()
    # After sort: level 0 = 100.1, level 1 = 101.0, level 2 = 102.0
    assert book.offer[0, 0] <= book.offer[1, 0]
    assert book.offer[1, 0] <= book.offer[2, 0]


# ---------------------------------------------------------------------------
# Feature correctness
# ---------------------------------------------------------------------------

def test_vwap_bid_correct():
    """
    VWAP = sum(price * qty) / sum(qty)
    With bid at 100.0 (qty=100) and 99.0 (qty=200):
    VWAP = (100*100 + 99*200) / 300 = 29800 / 300 = 99.333...
    """
    events = [
        make_event("BI", 1, 100.0, 100.0, 1),
        make_event("BI", 2,  99.0, 200.0, 1),
        make_event("OF", 1, 101.0, 100.0, 1),
    ]
    book = OrderBook(make_df(*events))
    book.update()
    features = book.get_features()
    vwap_bid = features[FEATURE_NAMES.index("vwap_bid")]
    expected = (100.0 * 100.0 + 99.0 * 200.0) / 300.0
    assert vwap_bid == pytest.approx(expected, rel=1e-5)


def test_vwap_is_not_sum_of_price_plus_qty():
    """
    Regression test for the original bug: sum(price + qty) / sum(qty)
    The correct formula is sum(price * qty) / sum(qty).
    """
    events = [
        make_event("BI", 1, 100.0, 100.0, 1),
        make_event("OF", 1, 101.0, 100.0, 1),
    ]
    book = OrderBook(make_df(*events))
    book.update()
    features = book.get_features()
    vwap_bid = features[FEATURE_NAMES.index("vwap_bid")]
    wrong_vwap = (100.0 + 100.0) / 100.0  # the old buggy formula result
    # Correct VWAP (single level) = price = 100.0
    assert vwap_bid == pytest.approx(100.0)
    assert vwap_bid != pytest.approx(wrong_vwap)


def test_imbalance_range():
    events = [
        make_event("BI", 1, 100.0, 400.0, 1),
        make_event("OF", 1, 100.1, 100.0, 1),
    ]
    book = OrderBook(make_df(*events))
    book.update()
    features = book.get_features()
    imb = features[FEATURE_NAMES.index("imbalance")]
    assert -1.0 <= imb <= 1.0


def test_log_spread_positive():
    events = [
        make_event("BI", 1, 100.0, 100.0, 1),
        make_event("OF", 1, 100.1, 100.0, 1),
    ]
    book = OrderBook(make_df(*events))
    book.update()
    features = book.get_features()
    log_sprd = features[FEATURE_NAMES.index("log_spread")]
    assert log_sprd > 0.0
    assert log_sprd == pytest.approx(math.log(100.1 / 100.0), rel=1e-5)


def test_mid_price():
    events = [
        make_event("BI", 1, 100.0, 100.0, 1),
        make_event("OF", 1, 100.2, 100.0, 1),
    ]
    book = OrderBook(make_df(*events))
    book.update()
    features = book.get_features()
    mid = features[FEATURE_NAMES.index("mid_price")]
    assert mid == pytest.approx(100.1)


def test_feature_vector_length():
    events = [make_event("BI", 1, 100.0, 100.0, 1)]
    book = OrderBook(make_df(*events))
    book.update()
    f = book.get_features()
    assert len(f) == len(FEATURE_NAMES) == 15


# ---------------------------------------------------------------------------
# Timing features
# ---------------------------------------------------------------------------

def test_time_since_last_trade():
    events = [
        make_event("BI",    1, 100.0, 100.0, 1_000_000_000),
        make_event("OF",    1, 100.1, 100.0, 1_000_000_000),
        make_event("TRADE", 0, 100.0,  10.0, 1_000_000_000),
        make_event("BI",    1, 100.0,  90.0, 1_500_000_000),  # 500ms later
    ]
    book = OrderBook(make_df(*events))
    book.update()  # ts = 1_000_000_000 (BI + OF + TRADE)
    book.update()  # ts = 1_500_000_000
    features = book.get_features()
    tlt = features[FEATURE_NAMES.index("time_since_last_trade")]
    assert tlt == pytest.approx(500_000_000.0)  # 500ms in nanoseconds


# ---------------------------------------------------------------------------
# has_next
# ---------------------------------------------------------------------------

def test_has_next_exhaustion():
    df = make_df(
        make_event("BI", 1, 100.0, 100.0, 1),
        make_event("OF", 1, 100.1, 100.0, 2),
    )
    book = OrderBook(df)
    assert book.has_next()
    book.update()
    book.update()
    assert not book.has_next()
