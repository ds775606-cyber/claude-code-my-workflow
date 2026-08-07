from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import pandas as pd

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


def fetch_stock(code: str):
    prefix = "sh" if code.startswith("6") else "sz"
    return query_baostock([f"{prefix}.{code}"], adjustflag="2")


def fetch_index(index_name: str):
    if index_name == "CSI2000":
        return query_baostock(["sh.932000"], adjustflag="3")
    if index_name == "CONSUMER":
        return query_baostock(["sh.000932", "sz.399932"], adjustflag="3")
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
