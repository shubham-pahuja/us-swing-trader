"""INDmoney / INDstocks API client for reading US and Indian portfolios.

Uses the official INDmoney API Suite (https://api-docs.indstocks.com/):
- US Stocks Holdings:  GET https://api.indmoney.com/global/v1/portfolio
- US Stocks Wallet:    GET https://api.indmoney.com/global/v1/wallet
- Indian Holdings:     GET https://api.indstocks.com/portfolio/holdings
- Indian Positions:    GET https://api.indstocks.com/portfolio/positions

Authentication:
Set the `INDMONEY_ACCESS_TOKEN` environment variable (generated from
https://indstocks.com/app/api-trading/access-tokens). Tokens expire daily
at 07:00 IST.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd

GLOBAL_BASE_URL = "https://api.indmoney.com/global/v1"
INDIA_BASE_URL = "https://api.indstocks.com"


class INDmoneyAPIError(RuntimeError):
    """Raised when an INDmoney / INDstocks API call fails."""


@dataclass
class INDmoneyClient:
    """Read-only client for INDmoney US Stocks & INDstocks Indian Equity portfolios."""

    access_token: Optional[str] = None
    timeout: int = 15

    def __post_init__(self) -> None:
        if not self.access_token:
            dated_keys = sorted(
                (
                    k
                    for k, v in os.environ.items()
                    if k.startswith("INDMONEY_TOKEN_") and v.strip()
                ),
                reverse=True,
            )
            if dated_keys:
                self.access_token = os.environ.get(dated_keys[0])
            else:
                self.access_token = (
                    os.environ.get("INDMONEY_TOKEN")
                    or os.environ.get("INDMONEY_ACCESS_TOKEN")
                )
        if not self.access_token:
            raise ValueError(
                "Missing INDmoney access token. Set INDMONEY_TOKEN (or "
                "INDMONEY_TOKEN_<YYYYMMDD> / INDMONEY_ACCESS_TOKEN) env var, "
                "or pass access_token explicitly."
            )

    def _get(
        self,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        use_bearer: bool = False,
    ) -> Dict[str, Any]:
        if params:
            query = urllib.parse.urlencode(
                {k: v for k, v in params.items() if v is not None}
            )
            url = f"{url}?{query}"

        raw_token = (self.access_token or "").strip()
        if raw_token.lower().startswith("bearer "):
            raw_token = raw_token[7:].strip()
        auth_header = f"Bearer {raw_token}" if use_bearer else raw_token

        req = urllib.request.Request(
            url,
            headers={
                "Authorization": auth_header,
                "Accept": "application/json",
                "User-Agent": "swing-trader/0.1",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise INDmoneyAPIError(
                f"HTTP {exc.code} calling {url}: {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise INDmoneyAPIError(f"Network error calling {url}: {exc.reason}") from exc

    def get_us_holdings(
        self,
        is_active: bool = True,
        symbol: Optional[str] = None,
        page_limit: int = 10,
    ) -> pd.DataFrame:
        """Fetch all US stock holdings (handles pagination automatically)."""
        holdings: List[Dict[str, Any]] = []
        offset = 0

        while True:
            payload = self._get(
                f"{GLOBAL_BASE_URL}/portfolio",
                params={
                    "is_active": str(is_active).lower(),
                    "symbol": symbol,
                    "limit": min(max(page_limit, 1), 10),
                    "offset": offset,
                },
                use_bearer=True,
            )
            data = payload.get("data", {})
            batch = data.get("holdings", [])
            holdings.extend(batch)

            if not data.get("has_more", False):
                break
            next_offset = data.get("next_offset")
            if next_offset is None or next_offset <= offset:
                break
            offset = int(next_offset)

        if not holdings:
            return pd.DataFrame(
                columns=[
                    "symbol",
                    "security_id",
                    "quantity",
                    "avg_price",
                    "invested_amount",
                    "is_active",
                    "updated_at",
                ]
            )

        df = pd.DataFrame(holdings)
        for col in ("quantity", "avg_price", "invested_amount"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def get_us_wallet(self) -> pd.DataFrame:
        """Fetch USD wallet balances for US stocks."""
        payload = self._get(f"{GLOBAL_BASE_URL}/wallet", use_bearer=True)
        wallets = payload.get("data", {}).get("wallets", [])
        return pd.DataFrame(wallets)

    def get_us_orders(
        self,
        status: str = "all",
        symbol: Optional[str] = None,
        page_limit: int = 10,
    ) -> pd.DataFrame:
        """Fetch US stock orders created today (New York time) with pagination."""
        orders: List[Dict[str, Any]] = []
        offset = 0

        while True:
            payload = self._get(
                f"{GLOBAL_BASE_URL}/orders",
                params={
                    "status": status,
                    "symbol": symbol,
                    "limit": min(max(page_limit, 1), 10),
                    "offset": offset,
                },
                use_bearer=True,
            )
            data = payload.get("data", {})
            batch = data.get("orders", []) if isinstance(data, dict) else (data or [])
            orders.extend(batch)

            if not isinstance(data, dict) or not data.get("has_more", False):
                break
            next_offset = data.get("next_offset")
            if next_offset is None or next_offset <= offset:
                break
            offset = int(next_offset)

        return pd.DataFrame(orders)

    def get_indian_holdings(self) -> pd.DataFrame:
        """Fetch Indian equity Demat holdings."""
        payload = self._get(f"{INDIA_BASE_URL}/portfolio/holdings")
        rows = payload.get("data", [])
        return pd.DataFrame(rows)

    def get_indian_positions(self) -> pd.DataFrame:
        """Fetch open Indian equity/derivative/commodity positions."""
        payload = self._get(f"{INDIA_BASE_URL}/portfolio/positions")
        rows = payload.get("data", [])
        return pd.DataFrame(rows)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read INDmoney US Stocks and Indian Equity holdings via official API."
    )
    parser.add_argument(
        "--market",
        choices=["us", "india", "all"],
        default="us",
        help="Which portfolio to fetch (default: us)",
    )
    parser.add_argument(
        "--export-csv",
        default=None,
        help="Optional path to save US holdings as CSV",
    )
    args = parser.parse_args(argv)

    client = INDmoneyClient()

    if args.market in ("us", "all"):
        us_df = client.get_us_holdings(is_active=True)
        print("=== INDmoney US Stocks Holdings ===")
        if us_df.empty:
            print("No active US stock holdings found.")
        else:
            print(us_df.to_string(index=False))
            total_inv = us_df["invested_amount"].sum(min_count=1)
            if pd.notna(total_inv):
                print(f"\nTotal Invested (USD): ${total_inv:,.2f}")
            if args.export_csv:
                us_df.to_csv(args.export_csv, index=False)
                print(f"Saved CSV to {args.export_csv}")

        wallet_df = client.get_us_wallet()
        if not wallet_df.empty:
            print("\n=== INDmoney USD Wallet ===")
            cols = [
                c
                for c in ["wallet", "currency", "trading_balance", "withdrawable_balance"]
                if c in wallet_df.columns
            ]
            print(wallet_df[cols].to_string(index=False))

    if args.market in ("india", "all"):
        in_df = client.get_indian_holdings()
        print("\n=== INDstocks Indian Equity Holdings ===")
        if in_df.empty:
            print("No Indian equity holdings found.")
        else:
            print(in_df.to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
