"""Unit tests for the INDmoney / INDstocks API client."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from swing_trader.indmoney import INDmoneyClient


def test_missing_token_raises(monkeypatch):
    monkeypatch.delenv("INDMONEY_TOKEN", raising=False)
    monkeypatch.delenv("INDMONEY_ACCESS_TOKEN", raising=False)
    with pytest.raises(ValueError, match="INDMONEY_ACCESS_TOKEN"):
        INDmoneyClient()


def test_get_us_holdings_pagination():
    page1 = {
        "status": "success",
        "data": {
            "holdings": [
                {
                    "security_id": "101",
                    "symbol": "AAPL",
                    "quantity": 2.5,
                    "avg_price": 190.0,
                    "invested_amount": 475.0,
                    "is_active": True,
                    "updated_at": "2026-12-28T00:00:00Z",
                }
            ],
            "limit": 1,
            "offset": 0,
            "next_offset": 1,
            "has_more": True,
        },
    }
    page2 = {
        "status": "success",
        "data": {
            "holdings": [
                {
                    "security_id": "102",
                    "symbol": "NVDA",
                    "quantity": 5.0,
                    "avg_price": 120.0,
                    "invested_amount": 600.0,
                    "is_active": True,
                    "updated_at": "2026-12-28T00:00:00Z",
                }
            ],
            "limit": 1,
            "offset": 1,
            "next_offset": 2,
            "has_more": False,
        },
    }

    client = INDmoneyClient(access_token="test-token")
    with patch.object(client, "_get", side_effect=[page1, page2]) as mock_get:
        df = client.get_us_holdings(is_active=True, page_limit=1)

    assert mock_get.call_count == 2
    assert list(df["symbol"]) == ["AAPL", "NVDA"]
    assert df["invested_amount"].sum() == pytest.approx(1075.0)
