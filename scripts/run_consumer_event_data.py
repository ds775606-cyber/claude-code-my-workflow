from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

import baostock as bs  # noqa: E402
import consumer_event_data as ced  # noqa: E402


FIELDS = "date,code,open,high,low,close,preclose,volume,amount,pctChg"


def query_baostock(codes: List[str], adjustflag: str) -> Tuple[pd.DataFrame, dict]:
    errors = []
    for code in codes:
        rs = bs.query_history_k_data_plus(
            code,
            FIELDS,
            start_date=ced.START_DATE,
            end_date=ced.END_DATE,
            frequency="d",
            adjustflag=adjustflag,
        )
        if rs.error_code != "0":
            errors.append(f"{code}: {rs.error_code} {rs.error_msg}")
            continue
        rows = []
        while rs.next():
            rows.append(rs.get_row_data())
        if not rows:
            errors.append(f"{code}: empty")
            continue
        df = pd.DataFrame(rows, columns=rs.fields)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        for c in df.columns:
            if c not in {"date", "code"}:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates("date")
        if len(df) < 20:
            errors.append(f"{code}: only {len(df)} rows")
            continue
        return df, {
            "provider": "Baostock",
            "code": code,
            "adjustflag": adjustflag,
            "fields": FIELDS,
        }
    raise RuntimeError("Baostock query failed: " + " | ".join(errors))


def query_csindex(symbol: str) -> Tuple[pd.DataFrame, dict]:
    url = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
    params = {
        "indexCode": symbol,
        "startDate": ced.START_DATE.replace("-", ""),
        "endDate": ced.END_DATE.replace("-", ""),
    }
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131 Safari/537.36",
        "Accept": "application/json,text/plain,*/*",
        "Referer": "https://www.csindex.com.cn/",
    }
    r = requests.get(url, params=params, headers=headers, timeout=60)
    r.raise_for_status()
    js = r.json()
    rows = js.get("data") or []
    if not rows:
        raise RuntimeError(f"CSI endpoint returned no data for {symbol}: {str(js)[:500]}")
    if isinstance(rows[0], dict):
        raw = pd.DataFrame(rows)
        # Support current API field names by selecting through aliases.
        date_col = next((c for c in raw.columns if c.lower() in {"trade_date", "tradedate", "date"}), raw.columns[0])
        close_col = next((c for c in raw.columns if c.lower() in {"close", "closeprice", "close_price"}), None)
        if close_col is None:
            # Current endpoint often preserves the historical positional order.
            close_col = raw.columns[9] if len(raw.columns) > 9 else raw.columns[-1]
        df = pd.DataFrame({"date": raw[date_col], "close": raw[close_col]})
    else:
        columns = [
            "date",
            "index_code",
            "cn_full_name",
            "cn_short_name",
            "en_full_name",
            "en_short_name",
            "open",
            "high",
            "low",
            "close",
            "change",
            "pct_chg",
            "volume",
            "amount",
            "sample_count",
            "pe_ttm",
        ]
        width = min(len(columns), len(rows[0]))
        raw = pd.DataFrame([list(x)[:width] for x in rows], columns=columns[:width])
        keep = [c for c in ["date", "open", "high", "low", "close", "volume", "amount", "pct_chg"] if c in raw.columns]
        df = raw[keep].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in df.columns:
        if c != "date":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates("date")
    if len(df) < 20:
        raise RuntimeError(f"CSI endpoint returned only {len(df)} rows for {symbol}")
    return df, {
        "provider": "China Securities Index official index-perf API",
        "symbol": symbol,
        "url": url,
        "params": params,
    }


def fetch_stock(code: str):
    prefix = "sh" if code.startswith("6") else "sz"
    return query_baostock([f"{prefix}.{code}"], adjustflag="2")


def fetch_index(index_name: str):
    if index_name == "CSI2000":
        return query_csindex("932000")
    if index_name == "CONSUMER":
        return query_baostock(["sz.399396"], adjustflag="3")
    raise ValueError(index_name)


def main() -> None:
    login = bs.login()
    print(f"Baostock login: code={login.error_code}, message={login.error_msg}", flush=True)
    if login.error_code != "0":
        raise RuntimeError(f"Baostock login failed: {login.error_code} {login.error_msg}")
    try:
        ced.fetch_stock = fetch_stock
        ced.fetch_index = fetch_index
        ced.main()
    finally:
        logout = bs.logout()
        print(f"Baostock logout: code={logout.error_code}, message={logout.error_msg}", flush=True)


if __name__ == "__main__":
    main()
