from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

import baostock as bs  # noqa: E402
import consumer_event_data as ced  # noqa: E402


# Study coverage and event inventory reconstructed from the prior annual food-sector review.
ced.START_DATE = "2021-05-01"
ced.END_DATE = "2026-08-07"
ced.EVENTS = [
    {"event_id": "F01", "event_label": "2021年四季度食品提价行情", "search_start": "2021-10-12", "search_end": "2021-12-10"},
    {"event_id": "F02", "event_label": "2022年1月预制菜首轮", "search_start": "2022-01-04", "search_end": "2022-01-21"},
    {"event_id": "F03", "event_label": "2022年4月囤货与预制菜二波", "search_start": "2022-04-11", "search_end": "2022-04-21"},
    {"event_id": "F04", "event_label": "2022年6月消费修复行情", "search_start": "2022-06-01", "search_end": "2022-06-30"},
    {"event_id": "F05", "event_label": "2022年8月至9月小盘食品与老字号", "search_start": "2022-08-24", "search_end": "2022-09-07"},
    {"event_id": "F06", "event_label": "2022年10月至11月零添加与餐饮食品", "search_start": "2022-10-10", "search_end": "2022-11-18"},
    {"event_id": "F07", "event_label": "2022年末至2023年初消费复苏与年货", "search_start": "2022-12-01", "search_end": "2023-01-20"},
    {"event_id": "F08", "event_label": "2023年2月预制菜政策脉冲", "search_start": "2023-02-08", "search_end": "2023-02-13"},
    {"event_id": "F09", "event_label": "2023年7月至8月促消费与预制菜反弹", "search_start": "2023-07-21", "search_end": "2023-08-03"},
    {"event_id": "F10", "event_label": "2023年8月核污染水与食品进口替代", "search_start": "2023-08-21", "search_end": "2023-08-28"},
    {"event_id": "F11", "event_label": "2023年10月至11月业绩与成本修复", "search_start": "2023-10-23", "search_end": "2023-11-03"},
    {"event_id": "F12", "event_label": "2023年末惠发食品与小盘预制菜", "search_start": "2023-11-24", "search_end": "2023-12-07"},
    {"event_id": "F13", "event_label": "2024年9月至10月政策驱动消费普涨", "search_start": "2024-09-24", "search_end": "2024-10-08"},
    {"event_id": "F14", "event_label": "2024年末小盘食品与老字号连板潮", "search_start": "2024-11-01", "search_end": "2024-12-16"},
    {"event_id": "F15", "event_label": "2025年1月来伊份高标行情", "search_start": "2025-01-02", "search_end": "2025-01-22"},
    {"event_id": "F16", "event_label": "2025年2月至3月蜜雪集团IPO映射", "search_start": "2025-02-27", "search_end": "2025-03-04"},
    {"event_id": "F17", "event_label": "2025年3月乳业与生育补贴行情", "search_start": "2025-03-14", "search_end": "2025-03-24"},
    {"event_id": "F18", "event_label": "2025年4月小盘食品与安记食品行情", "search_start": "2025-04-08", "search_end": "2025-04-29"},
    {"event_id": "F19", "event_label": "2025年5月至6月低度酒与益生菌", "search_start": "2025-05-15", "search_end": "2025-06-09"},
    {"event_id": "F20", "event_label": "2025年7月至8月育儿补贴消费行情", "search_start": "2025-07-29", "search_end": "2025-08-01"},
    {"event_id": "F21", "event_label": "2025年11月消费普涨", "search_start": "2025-11-07", "search_end": "2025-11-14"},
    {"event_id": "F22", "event_label": "2025年末海欣食品与安记食品抱团", "search_start": "2025-11-26", "search_end": "2025-12-24"},
    {"event_id": "F23", "event_label": "2026年1月春节食品供应链", "search_start": "2026-01-05", "search_end": "2026-01-12"},
    {"event_id": "F24", "event_label": "2026年1月鸣鸣很忙IPO映射", "search_start": "2026-01-13", "search_end": "2026-01-28"},
    {"event_id": "F25", "event_label": "2026年2月春节年货脉冲", "search_start": "2026-02-02", "search_end": "2026-02-06"},
    {"event_id": "F26", "event_label": "2026年3月至4月食品业绩修复", "search_start": "2026-03-23", "search_end": "2026-04-29"},
    {"event_id": "F27", "event_label": "2026年6月世界杯啤酒消费脉冲", "search_start": "2026-06-10", "search_end": "2026-06-12"},
    {"event_id": "F28", "event_label": "2026年6月底至7月消费政策与超跌反弹", "search_start": "2026-06-25", "search_end": "2026-07-22"},
]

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
        return df, {"provider": "Baostock", "code": code, "adjustflag": adjustflag, "fields": FIELDS}
    raise RuntimeError("Baostock query failed: " + " | ".join(errors))


def query_csindex(symbol: str) -> Tuple[pd.DataFrame, dict]:
    url = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
    params = {"indexCode": symbol, "startDate": ced.START_DATE.replace("-", ""), "endDate": ced.END_DATE.replace("-", "")}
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
    columns = [
        "date", "index_code", "cn_full_name", "cn_short_name", "en_full_name", "en_short_name",
        "open", "high", "low", "close", "change", "pct_chg", "volume", "amount", "sample_count", "pe_ttm",
    ]
    if isinstance(rows[0], dict):
        raw = pd.DataFrame(rows)
        if len(raw.columns) == len(columns):
            raw.columns = columns
            df = raw[["date", "open", "high", "low", "close", "pct_chg", "volume", "amount"]].copy()
        else:
            date_col = next((c for c in raw.columns if c.lower() in {"trade_date", "tradedate", "date"}), raw.columns[0])
            close_col = next((c for c in raw.columns if c.lower() in {"close", "closeprice", "close_price"}), None)
            if close_col is None:
                close_col = raw.columns[9] if len(raw.columns) > 9 else raw.columns[-1]
            df = pd.DataFrame({"date": raw[date_col], "close": raw[close_col]})
    else:
        width = min(len(columns), len(rows[0]))
        raw = pd.DataFrame([list(x)[:width] for x in rows], columns=columns[:width])
        df = raw[[c for c in ["date", "open", "high", "low", "close", "pct_chg", "volume", "amount"] if c in raw.columns]].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in df.columns:
        if c != "date":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates("date")
    if len(df) < 20:
        raise RuntimeError(f"CSI endpoint returned only {len(df)} rows for {symbol}")
    return df, {"provider": "China Securities Index official index-perf API", "symbol": symbol, "url": url, "params": params}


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
