from __future__ import annotations

import json
import os
from pathlib import Path

import baostock as bs
import pandas as pd

START_DATE = "2021-05-01"
END_DATE = "2026-08-07"
FIELDS = "date,code,open,high,low,close,preclose,volume,amount,pctChg"
OUT = Path(os.environ.get("OUTPUT_DIR", "event_basket_outputs"))
RAW = OUT / "raw"
RAW.mkdir(parents=True, exist_ok=True)

STOCKS = {
    "002330": "得利斯",
    "300094": "国联水产",
    "605567": "春雪食品",
    "605089": "味知香",
    "002481": "双塔食品",
    "603027": "千禾味业",
    "603288": "海天味业",
    "002650": "加加食品",
    "000721": "西安饮食",
    "001215": "千味央厨",
    "600257": "大湖股份",
    "000798": "中水渔业",
    "600467": "好当家",
    "002696": "百洋股份",
    "600097": "开创国际",
    "605179": "一鸣食品",
    "603719": "良品铺子",
    "300783": "三只松鼠",
    "603345": "安井食品",
    "603777": "来伊份",
    "300915": "海融科技",
    "603711": "香飘飘",
    "605300": "佳禾食品",
    "001318": "阳光乳业",
    "002570": "贝因美",
    "300106": "西部牧业",
    "300898": "熊猫乳品",
    "600429": "三元股份",
    "002495": "佳隆股份",
    "601579": "会稽山",
    "600059": "古越龙山",
    "600616": "金枫酒业",
    "605388": "均瑶健康",
    "300858": "科拓生物",
    "002568": "百润股份",
    "300972": "万辰集团",
    "300892": "品渥食品",
    "603057": "紫燕食品",
    "603317": "天味食品",
    "002216": "三全食品",
    "600573": "惠泉啤酒",
    "000729": "燕京啤酒",
    "002461": "珠江啤酒",
    "600600": "青岛啤酒",
    "600132": "重庆啤酒",
    "605499": "东鹏饮料",
    "002847": "盐津铺子",
}


def fetch(code: str) -> pd.DataFrame:
    prefix = "sh" if code.startswith("6") else "sz"
    bs_code = f"{prefix}.{code}"
    rs = bs.query_history_k_data_plus(
        bs_code,
        FIELDS,
        start_date=START_DATE,
        end_date=END_DATE,
        frequency="d",
        adjustflag="2",
    )
    if rs.error_code != "0":
        raise RuntimeError(f"{bs_code}: {rs.error_code} {rs.error_msg}")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    if not rows:
        raise RuntimeError(f"{bs_code}: empty")
    df = pd.DataFrame(rows, columns=rs.fields)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for col in df.columns:
        if col not in {"date", "code"}:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates("date")


def main() -> None:
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"Baostock login failed: {login.error_code} {login.error_msg}")
    meta = {}
    try:
        for code, name in STOCKS.items():
            print(f"Fetching {code} {name}", flush=True)
            df = fetch(code)
            df["stock_code"] = code
            df["stock_name"] = name
            df.to_csv(RAW / f"stock_{code}.csv", index=False, encoding="utf-8-sig")
            meta[code] = {
                "name": name,
                "provider": "Baostock",
                "adjustflag": "2 (forward adjusted)",
                "start": df["date"].min().date().isoformat(),
                "end": df["date"].max().date().isoformat(),
                "rows": int(len(df)),
            }
            print(f"  {len(df)} rows: {meta[code]['start']} to {meta[code]['end']}", flush=True)
    finally:
        bs.logout()
    (OUT / "metadata.json").write_text(
        json.dumps(
            {
                "requested_start": START_DATE,
                "requested_end": END_DATE,
                "price_basis": "Baostock forward-adjusted daily close, adjustflag=2",
                "stocks": meta,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Outputs: {OUT.resolve()}", flush=True)


if __name__ == "__main__":
    main()
