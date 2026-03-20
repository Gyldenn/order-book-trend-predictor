"""
Order book reconstruction from level-2 market data events.

Each event in the CSV represents a single update to the book:
- BI (bid) or OF (offer): update a price level with new price and quantity
- TRADE: a trade occurred at a given price; quantity is deducted from the matching side

The book maintains 5 levels per side and re-sorts after each batch of
updates sharing the same timestamp.
"""

import math
import numpy as np
import pandas as pd


FEATURE_NAMES = [
    "time_since_last_trade",
    "time_since_last_update",
    "mid_price",
    "spread",
    "volumen_bid",
    "volumen_off",
    "imbalance",
    "vwap_bid",
    "vwap_offer",
    "relative_spread",
    "log_spread",
    "price_imbalance",
    "depth_ratio",
    "direccion_bid",
    "direccion_offer",
]

N_LEVELS = 5


class OrderBook:
    """
    Reconstructs a 5-level order book from a stream of market events.

    Parameters
    ----------
    events : pd.DataFrame
        DataFrame with columns: side, fecha_nano, position, price, quantity.
        Rows must be sorted chronologically (as they arrive from the exchange).

    Usage
    -----
        book = OrderBook(df)
        while book.has_next():
            book.update()
            features = book.get_features()  # numpy array, shape (15,)
    """

    def __init__(self, events: pd.DataFrame) -> None:
        required = {"side", "fecha_nano", "position", "price", "quantity"}
        missing = required - set(events.columns)
        if missing:
            raise ValueError(f"Missing columns in input DataFrame: {missing}")

        # Reset index to guarantee .loc[] access by integer position
        self._data = events.reset_index(drop=True)
        self._n = len(self._data)
        self._idx = 0

        # Book state: shape (N_LEVELS, 2) — columns are [price, quantity]
        self.bid = np.zeros((N_LEVELS, 2), dtype=np.float64)
        self.offer = np.zeros((N_LEVELS, 2), dtype=np.float64)
        self.last_trade = np.zeros(2, dtype=np.float64)

        # Timing
        self.time: int = 0
        self.last_time: int = 0
        self.last_trade_time: int = 0

        # Best prices (updated after each re-sort)
        self.best_bid: float = 0.0
        self.last_best_bid: float = 0.0
        self.best_offer: float = 0.0
        self.last_best_offer: float = 0.0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def has_next(self) -> bool:
        return self._idx < self._n

    def update(self) -> None:
        """
        Consume all events sharing the same timestamp and update the book.
        After the call, `get_features()` reflects the new state.
        """
        side, level, price, qty, ts = self._read_row()
        self._update_time(ts, side)
        self._apply_event(side, level, price, qty)
        self._idx += 1

        # Consume remaining events at the same timestamp
        while self._idx < self._n and self._data.loc[self._idx, "fecha_nano"] == self.time:
            side, level, price, qty, ts = self._read_row()
            self._update_time(ts, side)
            self._apply_event(side, level, price, qty)
            self._idx += 1

        self._sort_book()
        self._refresh_best_prices()

    def get_features(self) -> np.ndarray:
        """
        Return a 15-element feature vector describing the current book state.

        Feature list (see FEATURE_NAMES for the ordered names):
          0  time_since_last_trade  — nanoseconds since last TRADE event
          1  time_since_last_update — nanoseconds since previous timestamp
          2  mid_price              — (best_bid + best_offer) / 2
          3  spread                 — best_offer - best_bid
          4  volumen_bid            — total quantity across all bid levels
          5  volumen_off            — total quantity across all offer levels
          6  imbalance              — (bid_vol - off_vol) / (bid_vol + off_vol)
          7  vwap_bid               — volume-weighted average bid price
          8  vwap_offer             — volume-weighted average offer price
          9  relative_spread        — spread / mid_price
          10 log_spread             — log(best_offer / best_bid)
          11 price_imbalance        — (vwap_offer - vwap_bid) / mid_price
          12 depth_ratio            — volumen_bid - volumen_off
          13 direccion_bid          — 1 if best_bid moved up, else 0
          14 direccion_offer        — 1 if best_offer moved up, else 0
        """
        time_since_last_trade = float(self.time - self.last_trade_time)
        time_since_last_update = float(self.time - self.last_time)

        mid_price = (self.best_offer + self.best_bid) / 2.0
        spread = self.best_offer - self.best_bid

        vol_bid = np.sum(self.bid[:, 1])
        vol_off = np.sum(self.offer[:, 1])
        total_vol = vol_bid + vol_off

        imbalance = (vol_bid - vol_off) / total_vol if total_vol > 0 else 0.0

        # VWAP: sum(price * quantity) / sum(quantity)
        vwap_bid = (
            np.sum(self.bid[:, 0] * self.bid[:, 1]) / vol_bid if vol_bid > 0 else 0.0
        )
        vwap_offer = (
            np.sum(self.offer[:, 0] * self.offer[:, 1]) / vol_off if vol_off > 0 else 0.0
        )

        relative_spread = spread / mid_price if mid_price > 0 else 0.0
        log_spread = (
            math.log(self.best_offer / self.best_bid)
            if self.best_bid > 0 and self.best_offer > 0
            else 0.0
        )
        price_imbalance = (
            (vwap_offer - vwap_bid) / mid_price if mid_price > 0 else 0.0
        )
        depth_ratio = vol_bid - vol_off

        direccion_bid = 1.0 if self.best_bid > self.last_best_bid else 0.0
        direccion_offer = 1.0 if self.best_offer > self.last_best_offer else 0.0

        return np.array(
            [
                time_since_last_trade,
                time_since_last_update,
                mid_price,
                spread,
                vol_bid,
                vol_off,
                imbalance,
                vwap_bid,
                vwap_offer,
                relative_spread,
                log_spread,
                price_imbalance,
                depth_ratio,
                direccion_bid,
                direccion_offer,
            ],
            dtype=np.float64,
        )

    def __repr__(self) -> str:  # pragma: no cover
        lines = ["OrderBook state:"]
        lines.append(f"  time={self.time}  idx={self._idx}/{self._n}")
        lines.append(f"  best_bid={self.best_bid:.4f}  best_offer={self.best_offer:.4f}")
        for i in range(N_LEVELS):
            lines.append(
                f"  BID[{i+1}] price={self.bid[i,0]:.4f} qty={self.bid[i,1]:.0f}"
                f"  |  OFR[{i+1}] price={self.offer[i,0]:.4f} qty={self.offer[i,1]:.0f}"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _read_row(self):
        row = self._data.loc[self._idx]
        return (
            row["side"],
            int(row["position"]),
            round(float(row["price"]), 6),
            float(row["quantity"]),
            int(row["fecha_nano"]),
        )

    def _update_time(self, ts: int, side: str) -> None:
        if ts != self.time:
            self.last_time = self.time
            self.time = ts
        if side == "TRADE":
            self.last_trade_time = ts

    def _apply_event(self, side: str, level: int, price: float, qty: float) -> None:
        if side == "BI":
            self.bid[level - 1] = [price, qty]
        elif side == "OF":
            self.offer[level - 1] = [price, qty]
        elif side == "TRADE":
            self.last_trade = [price, qty]
            # Deduct traded quantity from the matching resting order
            for i in range(N_LEVELS):
                if self.bid[i, 0] == price:
                    self.bid[i, 1] = max(0.0, self.bid[i, 1] - qty)
                    break
                if self.offer[i, 0] == price:
                    self.offer[i, 1] = max(0.0, self.offer[i, 1] - qty)
                    break

    def _sort_book(self) -> None:
        """
        Re-sort both sides and deduplicate by price.
        Bids: descending price (best bid at index 0).
        Offers: ascending price (best offer at index 0).
        Levels with zero quantity are treated as empty and sorted to the end.
        """
        bid_map: dict[float, float] = {}
        off_map: dict[float, float] = {}

        for i in range(N_LEVELS):
            p_b, q_b = self.bid[i]
            p_o, q_o = self.offer[i]
            if p_b > 0 and q_b > 0 and p_b not in bid_map:
                bid_map[p_b] = q_b
            if p_o > 0 and q_o > 0 and p_o not in off_map:
                off_map[p_o] = q_o

        sorted_bids = sorted(bid_map.items(), key=lambda x: -x[0])
        sorted_offs = sorted(off_map.items(), key=lambda x: x[0])

        self.bid[:] = 0.0
        self.offer[:] = 0.0
        for i, (p, q) in enumerate(sorted_bids[:N_LEVELS]):
            self.bid[i] = [p, q]
        for i, (p, q) in enumerate(sorted_offs[:N_LEVELS]):
            self.offer[i] = [p, q]

    def _refresh_best_prices(self) -> None:
        new_bid = self.bid[0, 0]
        new_off = self.offer[0, 0]

        if new_bid != 0 and new_bid != self.best_bid:
            self.last_best_bid = self.best_bid
            self.best_bid = new_bid

        if new_off != 0 and new_off != self.best_offer:
            self.last_best_offer = self.best_offer
            self.best_offer = new_off
