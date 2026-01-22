#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
将 Tushare 免费数据转换为 Qlib 所需的 .bin 格式。

流程：
1) 使用 Tushare 拉取日频行情与复权因子；
2) 生成每只股票一个 CSV（字段：date, open, high, low, close, volume, factor）；
3) 调用 scripts/dump_bin.py 生成 Qlib 格式数据。

用法示例：
  python scripts/tushare_to_qlib.py \
    --start 20100101 --end 20240101 \
    --csv_dir ~/.qlib/tushare_csv \
    --qlib_dir ~/.qlib/qlib_data/cn_data

依赖：
  pip install tushare
环境变量：
  export TUSHARE_TOKEN=你的token
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional

import pandas as pd

try:
    import tushare as ts
except Exception as exc:  # pragma: no cover - import guard
    raise SystemExit("请先安装 tushare：pip install tushare") from exc

from scripts.dump_bin import DumpDataAll


def _ts_code_to_qlib_symbol(ts_code: str) -> str:
    """
    Tushare: 000001.SZ / 600000.SH -> Qlib: SZ000001 / SH600000
    """
    code, market = ts_code.split(".")
    return f"{market.upper()}{code}"


def _normalize_with_adj_factor(df: pd.DataFrame) -> pd.DataFrame:
    """
    基于 Tushare adj_factor 计算 Qlib 需要的因子与复权价格。

    Qlib 的约定：第一个交易日的复权价格归一为 1。
    factor = adj_factor / adj_factor_first / close_first
    """
    if df.empty:
        return df

    df = df.sort_values("date").reset_index(drop=True)
    first_close = df.loc[0, "close"]
    first_adj = df.loc[0, "adj_factor"]
    if first_close is None or first_close == 0 or first_adj is None:
        return pd.DataFrame()

    df["factor"] = df["adj_factor"] / first_adj / first_close
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col] * df["factor"]

    # volume 做相反复权，保证价格调整后换手含义一致
    df["volume"] = df["volume"] / df["factor"]
    return df


def _fetch_symbols(pro, include_delisted: bool) -> List[str]:
    status = "L,D" if include_delisted else "L"
    stock_basic = pro.stock_basic(exchange="", list_status=status, fields="ts_code")
    return stock_basic["ts_code"].dropna().tolist()


def _fetch_one_symbol(pro, ts_code: str, start: str, end: str) -> pd.DataFrame:
    daily = pro.daily(ts_code=ts_code, start_date=start, end_date=end)
    if daily is None or daily.empty:
        return pd.DataFrame()
    adj = pro.adj_factor(ts_code=ts_code, start_date=start, end_date=end)
    if adj is None or adj.empty:
        return pd.DataFrame()

    daily = daily.rename(
        columns={
            "trade_date": "date",
            "vol": "volume",
        }
    )
    adj = adj.rename(columns={"trade_date": "date"})

    df = pd.merge(daily, adj, on="date", how="inner")
    if df.empty:
        return pd.DataFrame()

    # Tushare 的 date 格式是 YYYYMMDD
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df = df[["date", "open", "high", "low", "close", "volume", "adj_factor"]]

    # Tushare vol 单位是“手”，转成股
    df["volume"] = df["volume"] * 100.0

    df = _normalize_with_adj_factor(df)
    if df.empty:
        return df

    return df[["date", "open", "high", "low", "close", "volume", "factor"]]


def _ensure_dir(path: Path) -> Path:
    path = path.expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_symbol_csv(df: pd.DataFrame, symbol: str, csv_dir: Path) -> None:
    out_path = csv_dir.joinpath(f"{symbol}.csv")
    df.to_csv(out_path, index=False)


def _dump_to_qlib(csv_dir: Path, qlib_dir: Path) -> None:
    dumper = DumpDataAll(
        data_path=str(csv_dir),
        qlib_dir=str(qlib_dir),
        freq="day",
        date_field_name="date",
        file_suffix=".csv",
        include_fields="open,close,high,low,volume,factor",
    )
    dumper.dump()


def main():
    parser = argparse.ArgumentParser(description="Tushare -> Qlib 数据转换")
    parser.add_argument("--token", default=os.environ.get("TUSHARE_TOKEN", ""), help="Tushare Token")
    parser.add_argument("--start", required=True, help="开始日期 YYYYMMDD")
    parser.add_argument("--end", required=True, help="结束日期 YYYYMMDD（含）")
    parser.add_argument("--csv_dir", required=True, help="中间 CSV 输出目录")
    parser.add_argument("--qlib_dir", required=True, help="Qlib 数据目录（输出 .bin）")
    parser.add_argument("--limit", type=int, default=None, help="仅处理前 N 支股票（调试用）")
    parser.add_argument("--include_delisted", action="store_true", help="是否包含退市股票")
    args = parser.parse_args()

    if not args.token:
        raise SystemExit("未提供 Tushare Token，请设置 TUSHARE_TOKEN 或传入 --token")

    csv_dir = _ensure_dir(Path(args.csv_dir))
    qlib_dir = _ensure_dir(Path(args.qlib_dir))

    pro = ts.pro_api(args.token)
    symbols = _fetch_symbols(pro, include_delisted=args.include_delisted)
    if args.limit:
        symbols = symbols[: args.limit]

    for ts_code in symbols:
        df = _fetch_one_symbol(pro, ts_code, args.start, args.end)
        if df is None or df.empty:
            continue
        symbol = _ts_code_to_qlib_symbol(ts_code)
        _save_symbol_csv(df, symbol, csv_dir)

    _dump_to_qlib(csv_dir, qlib_dir)


if __name__ == "__main__":
    main()
