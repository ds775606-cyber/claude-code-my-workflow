from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import requests


OUT = Path(os.environ.get("OUTPUT_DIR", "outputs"))
RAW = OUT / "raw"
OUT.mkdir(parents=True, exist_ok=True)
RAW.mkdir(parents=True, exist_ok=True)

START_DATE = "2021-07-01"
END_DATE = "2026-02-15"

STOCKS: Dict[str, str] = {
    "603536": "惠发食品",
    "603696": "安记食品",
    "002702": "海欣食品",
    "000716": "黑芝麻",
    "002719": "麦趣尔",
    "002820": "桂发祥",
    "002582": "好想你",
    "002186": "全聚德",
    "300997": "欢乐家",
}

EVENTS: List[Dict[str, str]] = [
    {
        "event_id": "C2021",
        "event_label": "2021年末—2022年初预制菜与食品消费",
        "search_start": "2021-12-15",
        "search_end": "2022-01-21",
    },
    {
        "event_id": "C2022",
        "event_label": "2022年末消费复苏与食品行情",
        "search_start": "2022-11-15",
        "search_end": "2023-01-06",
    },
    {
        "event_id": "C2023",
        "event_label": "2023年末食品消费行情",
        "search_start": "2023-11-20",
        "search_end": "2023-12-15",
    },
    {
        "event_id": "C2024",
        "event_label": "2024年末促消费与食品行情",
        "search_start": "2024-11-18",
        "search_end": "2024-12-31",
    },
    {
        "event_id": "C2025",
        "event_label": "2025年末食品消费行情",
        "search_start": "2025-11-03",
        "search_end": "2025-12-31",
    },
]

SESSION = requests.Session()
SESSION.headers.update(
    {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131 Safari/537.36",
        "Referer": "https://quote.eastmoney.com/",
        "Accept": "application/json,text/plain,*/*",
    }
)


def _request_json(url: str, params: Dict[str, str] | None = None, attempts: int = 5) -> dict:
    last_exc: Exception | None = None
    for k in range(attempts):
        try:
            r = SESSION.get(url, params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(1.5 * (k + 1))
    raise RuntimeError(f"Request failed after {attempts} attempts: {url}; last={last_exc}")


def _parse_kline_strings(klines: Iterable[str]) -> pd.DataFrame:
    cols = [
        "date",
        "open",
        "close",
        "high",
        "low",
        "volume",
        "amount",
        "amplitude",
        "pct_chg",
        "change",
        "turnover",
    ]
    rows = [x.split(",") for x in klines]
    if not rows:
        return pd.DataFrame(columns=cols)
    n = min(len(cols), len(rows[0]))
    df = pd.DataFrame([r[:n] for r in rows], columns=cols[:n])
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in df.columns:
        if c != "date":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates("date")


def fetch_eastmoney(secids: List[str], fqt: int, start: str, end: str) -> Tuple[pd.DataFrame, dict]:
    url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    base = {
        "ut": "fa5fd1943c7b386f172d6893dbfba10b",
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": "101",
        "fqt": str(fqt),
        "beg": start.replace("-", ""),
        "end": end.replace("-", ""),
        "lmt": "1000000",
    }
    errors: List[str] = []
    for secid in secids:
        params = dict(base)
        params["secid"] = secid
        try:
            js = _request_json(url, params=params)
            data = js.get("data")
            if not data or not data.get("klines"):
                errors.append(f"{secid}: empty")
                continue
            df = _parse_kline_strings(data["klines"])
            if len(df) < 20:
                errors.append(f"{secid}: only {len(df)} rows")
                continue
            meta = {
                "provider": "Eastmoney push2his",
                "secid": secid,
                "name": data.get("name"),
                "code": data.get("code"),
                "fqt": fqt,
                "url": url,
            }
            return df, meta
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{secid}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Eastmoney fetch failed: " + " | ".join(errors))


def fetch_tencent(tickers: List[str], start: str, end: str, qfq: bool) -> Tuple[pd.DataFrame, dict]:
    url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
    errors: List[str] = []
    for ticker in tickers:
        adjust = "qfq" if qfq else ""
        param = f"{ticker},day,{start},{end},10000,{adjust}".rstrip(",")
        try:
            js = _request_json(url, params={"param": param})
            data = (js.get("data") or {}).get(ticker)
            if not data:
                errors.append(f"{ticker}: empty")
                continue
            rows = data.get("qfqday") or data.get("day")
            if not rows:
                errors.append(f"{ticker}: no day array")
                continue
            parsed = []
            for r in rows:
                if len(r) < 6:
                    continue
                parsed.append(r[:6])
            df = pd.DataFrame(parsed, columns=["date", "open", "close", "high", "low", "volume"])
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            for c in ["open", "close", "high", "low", "volume"]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            df = df.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates("date")
            if len(df) < 20:
                errors.append(f"{ticker}: only {len(df)} rows")
                continue
            return df, {
                "provider": "Tencent fqkline",
                "ticker": ticker,
                "adjust": adjust or "none",
                "url": url,
            }
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{ticker}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Tencent fetch failed: " + " | ".join(errors))


def fetch_stock(code: str) -> Tuple[pd.DataFrame, dict]:
    market = "1" if code.startswith("6") else "0"
    try:
        return fetch_eastmoney([f"{market}.{code}"], fqt=1, start=START_DATE, end=END_DATE)
    except Exception as em_exc:  # noqa: BLE001
        prefix = "sh" if code.startswith("6") else "sz"
        try:
            return fetch_tencent([f"{prefix}{code}"], START_DATE, END_DATE, qfq=True)
        except Exception as tx_exc:  # noqa: BLE001
            raise RuntimeError(f"Stock {code} failed. Eastmoney={em_exc}; Tencent={tx_exc}") from tx_exc


def fetch_index(index_name: str) -> Tuple[pd.DataFrame, dict]:
    if index_name == "CSI2000":
        em_secids = ["1.932000", "0.932000"]
        tx_tickers = ["sh932000"]
    elif index_name == "CONSUMER":
        em_secids = ["1.000932", "0.399932", "1.399932"]
        tx_tickers = ["sh000932", "sz399932"]
    else:
        raise ValueError(index_name)
    try:
        return fetch_eastmoney(em_secids, fqt=0, start=START_DATE, end=END_DATE)
    except Exception as em_exc:  # noqa: BLE001
        try:
            return fetch_tencent(tx_tickers, START_DATE, END_DATE, qfq=False)
        except Exception as tx_exc:  # noqa: BLE001
            raise RuntimeError(f"Index {index_name} failed. Eastmoney={em_exc}; Tencent={tx_exc}") from tx_exc


def align_close(df: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.Series:
    s = df.set_index("date")["close"].sort_index()
    s = s.reindex(calendar).ffill()
    return s


def ols_market_model(stock_ret: pd.Series, market_ret: pd.Series) -> dict:
    d = pd.concat([stock_ret.rename("ri"), market_ret.rename("rm")], axis=1).dropna()
    n = len(d)
    if n < 20:
        raise RuntimeError(f"Too few OLS observations: {n}")
    y = d["ri"].to_numpy(dtype=float)
    x = d["rm"].to_numpy(dtype=float)
    X = np.column_stack([np.ones(n), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ coef
    resid = y - fitted
    sse = float(np.dot(resid, resid))
    centered = y - y.mean()
    sst = float(np.dot(centered, centered))
    r2 = float(1.0 - sse / sst) if sst > 0 else float("nan")
    k = X.shape[1]
    sigma2 = sse / (n - k) if n > k else float("nan")
    xtx_inv = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(sigma2 * xtx_inv)) if np.isfinite(sigma2) else np.array([np.nan, np.nan])
    alpha_daily = float(coef[0])
    beta = float(coef[1])
    return {
        "n_obs": n,
        "alpha_daily": alpha_daily,
        "alpha_cumulative": alpha_daily * n,
        "alpha_se_daily": float(se[0]),
        "beta": beta,
        "beta_se": float(se[1]),
        "r_squared": r2,
        "stock_window_return": float(np.prod(1.0 + y) - 1.0),
        "market_window_return": float(np.prod(1.0 + x) - 1.0),
    }


def main() -> None:
    source_meta: Dict[str, dict] = {}
    stock_raw: Dict[str, pd.DataFrame] = {}

    for code, name in STOCKS.items():
        print(f"Fetching {code} {name}", flush=True)
        df, meta = fetch_stock(code)
        df["code"] = code
        df["name"] = name
        df.to_csv(RAW / f"stock_{code}.csv", index=False, encoding="utf-8-sig")
        stock_raw[code] = df
        source_meta[code] = meta
        print(f"  {len(df)} rows, {df.date.min().date()} to {df.date.max().date()}, {meta}", flush=True)

    print("Fetching CSI 2000", flush=True)
    market_df, market_meta = fetch_index("CSI2000")
    market_df.to_csv(RAW / "index_csi2000.csv", index=False, encoding="utf-8-sig")
    source_meta["CSI2000"] = market_meta
    print(f"  {len(market_df)} rows, {market_df.date.min().date()} to {market_df.date.max().date()}, {market_meta}", flush=True)

    print("Fetching CSI Major Consumer", flush=True)
    consumer_df, consumer_meta = fetch_index("CONSUMER")
    consumer_df.to_csv(RAW / "index_consumer.csv", index=False, encoding="utf-8-sig")
    source_meta["CONSUMER"] = consumer_meta
    print(f"  {len(consumer_df)} rows, {consumer_df.date.min().date()} to {consumer_df.date.max().date()}, {consumer_meta}", flush=True)

    market_df = market_df.sort_values("date").drop_duplicates("date")
    calendar = pd.DatetimeIndex(market_df["date"])
    market_close = align_close(market_df, calendar)
    consumer_close = align_close(consumer_df, calendar)

    closes = pd.DataFrame(index=calendar)
    for code in STOCKS:
        closes[code] = align_close(stock_raw[code], calendar)

    # Data coverage checks.
    checks: List[dict] = []
    for code, name in STOCKS.items():
        s = closes[code].dropna()
        ret = s.pct_change().dropna()
        checks.append(
            {
                "series": code,
                "name": name,
                "start": s.index.min().date().isoformat(),
                "end": s.index.max().date().isoformat(),
                "n_calendar_points": int(s.size),
                "max_abs_daily_return": float(ret.abs().max()),
                "missing_after_first": int(closes.loc[s.index.min() :, code].isna().sum()),
                "provider": source_meta[code].get("provider"),
            }
        )
    for key, name, s in [
        ("CSI2000", "中证2000", market_close),
        ("CONSUMER", "中证主要消费", consumer_close),
    ]:
        sr = s.dropna()
        rr = sr.pct_change().dropna()
        checks.append(
            {
                "series": key,
                "name": name,
                "start": sr.index.min().date().isoformat(),
                "end": sr.index.max().date().isoformat(),
                "n_calendar_points": int(sr.size),
                "max_abs_daily_return": float(rr.abs().max()),
                "missing_after_first": int(s.loc[sr.index.min() :].isna().sum()),
                "provider": source_meta[key].get("provider"),
            }
        )
    pd.DataFrame(checks).to_csv(OUT / "quality_checks.csv", index=False, encoding="utf-8-sig")

    # Identify each event peak using an initial equal-weight, buy-and-hold basket of the nine stocks.
    event_registry: List[dict] = []
    regression_rows: List[dict] = []
    path_rows: List[dict] = []

    for ev in EVENTS:
        candidate = closes.loc[ev["search_start"] : ev["search_end"], list(STOCKS)]
        candidate = candidate.dropna(how="any")
        if candidate.empty:
            raise RuntimeError(f"No candidate data for {ev['event_id']}")
        normalized = candidate.divide(candidate.iloc[0])
        basket_nav = normalized.mean(axis=1)  # Initial equal-weight, no daily rebalancing.
        peak_date = pd.Timestamp(basket_nav.idxmax())
        peak_pos = int(calendar.get_loc(peak_date))
        start_pos = peak_pos - 90
        end_pos = peak_pos + 5
        if start_pos < 0 or end_pos >= len(calendar):
            raise RuntimeError(f"Window out of range for {ev['event_id']}: peak={peak_date}")
        window_dates = calendar[start_pos : end_pos + 1]
        window_start = pd.Timestamp(window_dates[0])
        window_end = pd.Timestamp(window_dates[-1])

        market_window = market_close.reindex(window_dates)
        consumer_window = consumer_close.reindex(window_dates)
        market_ret = market_window.pct_change(fill_method=None)

        event_registry.append(
            {
                **ev,
                "peak_date": peak_date.date().isoformat(),
                "window_start": window_start.date().isoformat(),
                "window_end": window_end.date().isoformat(),
                "window_price_points": len(window_dates),
                "window_return_observations_max": len(window_dates) - 1,
                "peak_basket_nav": float(basket_nav.loc[peak_date]),
                "peak_rule": "九股在候选区间首个共同交易日初始等权买入、区间内不再平衡；组合净值最高日",
            }
        )

        market_nav = market_window / market_window.iloc[0]
        consumer_nav = consumer_window / consumer_window.iloc[0]

        for code, name in STOCKS.items():
            stock_window = closes[code].reindex(window_dates)
            if stock_window.isna().any():
                raise RuntimeError(f"Missing stock prices in event window: {ev['event_id']} {code}")
            stock_ret = stock_window.pct_change(fill_method=None)
            stats = ols_market_model(stock_ret, market_ret)
            stats.update(
                {
                    "event_id": ev["event_id"],
                    "event_label": ev["event_label"],
                    "peak_date": peak_date.date().isoformat(),
                    "window_start": window_start.date().isoformat(),
                    "window_end": window_end.date().isoformat(),
                    "stock_code": code,
                    "stock_name": name,
                    "consumer_window_return": float(consumer_nav.iloc[-1] - 1.0),
                }
            )
            regression_rows.append(stats)

            stock_nav = stock_window / stock_window.iloc[0]
            for rel_day, dt in enumerate(window_dates):
                path_rows.append(
                    {
                        "event_id": ev["event_id"],
                        "event_label": ev["event_label"],
                        "peak_date": peak_date.date().isoformat(),
                        "date": pd.Timestamp(dt).date().isoformat(),
                        "relative_trading_day": rel_day - 90,
                        "stock_code": code,
                        "stock_name": name,
                        "stock_nav": float(stock_nav.loc[dt]),
                        "csi2000_nav": float(market_nav.loc[dt]),
                        "consumer_nav": float(consumer_nav.loc[dt]),
                    }
                )

    reg = pd.DataFrame(regression_rows)
    event_stats = (
        reg.groupby(["event_id", "event_label", "peak_date", "window_start", "window_end"], as_index=False)[
            "alpha_cumulative"
        ]
        .agg(
            mean_alpha="mean",
            median_alpha="median",
            p25_alpha=lambda s: s.quantile(0.25),
            p75_alpha=lambda s: s.quantile(0.75),
            min_alpha="min",
            max_alpha="max",
            n_stocks="count",
        )
    )
    reg = reg.merge(event_stats[["event_id", "mean_alpha"]], on="event_id", how="left")
    reg["above_event_mean"] = reg["alpha_cumulative"] >= reg["mean_alpha"]
    reg["alpha_minus_event_mean"] = reg["alpha_cumulative"] - reg["mean_alpha"]

    stock_summary = (
        reg.groupby(["stock_code", "stock_name"], as_index=False)
        .agg(
            n_events=("event_id", "count"),
            mean_cumulative_alpha=("alpha_cumulative", "mean"),
            median_cumulative_alpha=("alpha_cumulative", "median"),
            p25_cumulative_alpha=("alpha_cumulative", lambda s: s.quantile(0.25)),
            p75_cumulative_alpha=("alpha_cumulative", lambda s: s.quantile(0.75)),
            positive_alpha_events=("alpha_cumulative", lambda s: int((s > 0).sum())),
            above_event_mean_events=("above_event_mean", "sum"),
            mean_beta=("beta", "mean"),
            mean_r_squared=("r_squared", "mean"),
        )
        .sort_values("mean_cumulative_alpha", ascending=False)
    )

    pd.DataFrame(event_registry).to_csv(OUT / "event_registry.csv", index=False, encoding="utf-8-sig")
    reg.sort_values(["event_id", "alpha_cumulative"], ascending=[True, False]).to_csv(
        OUT / "regression_results.csv", index=False, encoding="utf-8-sig"
    )
    event_stats.to_csv(OUT / "event_alpha_statistics.csv", index=False, encoding="utf-8-sig")
    stock_summary.to_csv(OUT / "stock_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(path_rows).to_csv(OUT / "normalized_paths.csv", index=False, encoding="utf-8-sig")

    metadata = {
        "generated_utc": pd.Timestamp.utcnow().isoformat(),
        "date_range_requested": [START_DATE, END_DATE],
        "stock_adjustment": "前复权（Eastmoney fqt=1；若回退Tencent则qfq）",
        "market_index": "中证2000（932000）",
        "consumer_index": "中证主要消费指数（000932；必要时等价行情代码399932）",
        "return_definition": "前复权收盘价简单日收益率；停牌日按市场交易日历前值填充，因此停牌日收益率为0",
        "regression": "R_i,t = alpha_i + beta_i R_m,t + epsilon_i,t；含截距OLS；不扣无风险利率",
        "cumulative_alpha": "日度截距alpha乘以该窗口有效日收益观测数N，即样本期间日度alpha算术累计加总，不复利",
        "event_peak_rule": "预先给定题材候选区间；九股在候选区间首个共同交易日初始等权买入、区间内不再平衡；组合净值最高日作为题材最高点",
        "event_window": "最高点前90个中证2000交易日（含起始价格点）至最高点后5个交易日（含截止价格点）；通常96个价格点、95个日收益观测",
        "source_meta": source_meta,
        "notes": [
            "事件候选区间基于年末食品消费题材叙事预先设定；精确最高点由价格规则机械确定。",
            "事件最高点为事后识别，结果适合描述性比较，不构成可实时交易的无前视偏误策略回测。",
        ],
    }
    (OUT / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nEvent registry:", flush=True)
    print(pd.DataFrame(event_registry).to_string(index=False), flush=True)
    print("\nEvent alpha statistics:", flush=True)
    print(event_stats.to_string(index=False), flush=True)
    print("\nStock summary:", flush=True)
    print(stock_summary.to_string(index=False), flush=True)
    print(f"\nOutputs written to {OUT.resolve()}", flush=True)


if __name__ == "__main__":
    main()
