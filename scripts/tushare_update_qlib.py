#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
使用 Tushare 增量更新 Qlib 数据集。

在已有 Qlib 格式的 cn_data 基础上，从 Tushare 拉取新交易日数据并追加到 bin 文件。
通过与已有数据最后一天对齐，自动计算映射系数，保持数据连续性。

支持字段: open, high, low, close, volume, amount, factor, adjclose, vwap, change

用法示例：
  python scripts/tushare_update_qlib.py \\
    --qlib_dir ~/.qlib/qlib_data/cn_data \\
    --token YOUR_TUSHARE_TOKEN

  或设置环境变量后：
  export TUSHARE_TOKEN=xxx
  python scripts/tushare_update_qlib.py --qlib_dir ~/.qlib/qlib_data/cn_data

依赖：
  pip install tushare
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from loguru import logger

try:
    import tushare as ts
except ImportError:
    raise SystemExit("请先安装 tushare: pip install tushare")

CUR_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CUR_DIR))
from dump_bin import DumpDataUpdate


FIELDS = [
    "open", "high", "low", "close", "volume",
    "amount", "factor", "adjclose", "vwap", "change",
]


# ─── Tushare <-> Qlib 代码转换 ────────────────────────────


def _ts_to_qlib(ts_code: str) -> str:
    """000001.SZ -> SZ000001"""
    code, mkt = ts_code.split(".")
    return f"{mkt.upper()}{code}"


# ─── 读取已有 Qlib 数据 ──────────────────────────────────


def _read_calendar(qlib_dir: Path) -> List[str]:
    return pd.read_csv(qlib_dir / "calendars" / "day.txt", header=None)[0].tolist()


def _read_last_bin_value(bin_path: Path) -> float:
    size = bin_path.stat().st_size
    if size < 8:
        return np.nan
    with open(bin_path, "rb") as f:
        f.seek(-4, 2)
        return np.frombuffer(f.read(4), dtype="<f")[0]


def _read_stock_last_values(features_dir: Path) -> Dict[str, Dict[str, float]]:
    """批量读取所有股票每个字段的最新值（bin 文件末尾）。"""
    result: Dict[str, Dict[str, float]] = {}
    for stock_dir in features_dir.iterdir():
        if not stock_dir.is_dir():
            continue
        symbol = stock_dir.name.upper()
        vals: Dict[str, float] = {}
        for field in FIELDS:
            fp = stock_dir / f"{field}.day.bin"
            if fp.exists():
                v = _read_last_bin_value(fp)
                if np.isfinite(v) and v != 0:
                    vals[field] = float(v)
        if "close" in vals:
            result[symbol] = vals
    return result


# ─── Tushare API 调用 ────────────────────────────────────


def _fetch(func, retry: int = 3, delay: float = 1.0, **kwargs) -> pd.DataFrame:
    for attempt in range(retry):
        try:
            df = func(**kwargs)
            if df is not None and not df.empty:
                return df
            return pd.DataFrame()
        except Exception as e:
            if attempt < retry - 1:
                logger.warning(f"重试 {attempt + 1}: {e}")
                time.sleep(delay * (attempt + 1))
            else:
                logger.error(f"{retry} 次重试均失败: {e}")
                return pd.DataFrame()
    return pd.DataFrame()


def _discover_trade_dates(pro, start_date: str, end_date: str, delay: float) -> List[str]:
    """
    获取日期范围内的交易日列表。
    优先使用 trade_cal 接口；若无权限则用 daily 接口探测。
    """
    # 方式 1: trade_cal（需要较高积分）
    try:
        cal_df = pro.trade_cal(exchange="SSE", start_date=start_date, end_date=end_date)
        if cal_df is not None and not cal_df.empty:
            dates = sorted(cal_df[cal_df["is_open"] == 1]["cal_date"].tolist())
            if dates:
                logger.info("通过 trade_cal 接口获取交易日历")
                return dates
    except Exception:
        pass

    # 方式 2: 用一只流动性好的股票探测哪些日期有数据
    logger.info("trade_cal 不可用，改用 daily 接口探测交易日...")
    probe_stock = "000001.SZ"
    time.sleep(delay)
    df = _fetch(pro.daily, ts_code=probe_stock, start_date=start_date, end_date=end_date)
    if df.empty:
        return []
    return sorted(df["trade_date"].unique().tolist())


# ─── 核心更新逻辑 ────────────────────────────────────────


def update(
    qlib_dir: str = "~/.qlib/qlib_data/cn_data",
    token: str = "",
    end_date: str = "",
    delay: float = 0.5,
):
    """
    增量更新入口。

    Parameters
    ----------
    qlib_dir : 已有 Qlib 数据目录
    token    : Tushare Token
    end_date : 截止日期 YYYYMMDD，默认今天
    delay    : API 调用间隔（秒）
    """
    qlib_path = Path(qlib_dir).expanduser().resolve()
    if not (qlib_path / "calendars" / "day.txt").exists():
        raise FileNotFoundError(f"找不到 Qlib 数据: {qlib_path}")

    token = token or os.environ.get("TUSHARE_TOKEN", "b138f18e2a87a1b6fb5db9315a4e29e0a22ff63b560dbd3e775c52da")
    if not token:
        raise SystemExit(
            "未提供 Tushare Token。\n"
            "  方式 1: export TUSHARE_TOKEN=你的token\n"
            "  方式 2: --token 你的token"
        )

    pro = ts.pro_api(token)

    # ── Step 1: 确定更新日期范围 ──
    calendar = _read_calendar(qlib_path)
    last_date_str = calendar[-1]
    last_ts = pd.Timestamp(last_date_str)
    logger.info(f"现有数据截止: {last_date_str}")

    end_date = end_date or pd.Timestamp.now().strftime("%Y%m%d")
    end_date = end_date.replace("-", "")
    start_date = (last_ts + pd.Timedelta(days=1)).strftime("%Y%m%d")

    if start_date > end_date:
        logger.info("数据已是最新，无需更新")
        return

    trade_dates = _discover_trade_dates(pro, start_date, end_date, delay)
    if not trade_dates:
        logger.info(f"{start_date} ~ {end_date} 之间没有可用的新交易日数据")
        return
    logger.info(f"发现 {len(trade_dates)} 个新交易日: {trade_dates[0]} -> {trade_dates[-1]}")

    # ── Step 2: 读取已有 bin 数据最后一天的值 ──
    logger.info("正在读取现有 bin 文件末尾值...")
    existing_vals = _read_stock_last_values(qlib_path / "features")
    logger.info(f"读取到 {len(existing_vals)} 只股票的现有数据")

    # ── Step 3: 获取参考日(最后交易日)的 Tushare 数据 ──
    ref_date = last_ts.strftime("%Y%m%d")
    logger.info(f"获取参考日 {ref_date} 的 Tushare 原始数据...")

    ref_daily = _fetch(pro.daily, trade_date=ref_date)
    time.sleep(delay)
    ref_adj = _fetch(pro.adj_factor, trade_date=ref_date)
    time.sleep(delay)

    if ref_daily.empty or ref_adj.empty:
        raise RuntimeError(f"无法获取参考日 {ref_date} 的数据，请检查 Token 权限或日期")

    ref_adj_map = dict(zip(ref_adj["ts_code"].map(_ts_to_qlib), ref_adj["adj_factor"]))
    ref_map: Dict[str, dict] = {}
    for _, row in ref_daily.iterrows():
        sym = _ts_to_qlib(row["ts_code"])
        if sym not in ref_adj_map:
            continue
        ref_map[sym] = {
            "close": row["close"],
            "vol": row["vol"],
            "amount": row["amount"],
            "adj_factor": ref_adj_map[sym],
        }

    # ── Step 4: 计算映射系数 ──
    # 已有数据使用某种归一化约定，通过参考日对齐 Tushare 原始数据来推导映射。
    # price_scale = existing_close / (tushare_close * adj_factor)
    # 这使得: new_close = tushare_close_new * adj_factor_new * price_scale
    scales: Dict[str, dict] = {}
    for sym, ev in existing_vals.items():
        if sym not in ref_map:
            continue
        rm = ref_map[sym]
        adj_close_ts = rm["close"] * rm["adj_factor"]
        if adj_close_ts == 0 or rm["vol"] == 0:
            continue

        price_scale = ev["close"] / adj_close_ts
        vol_ref_shares = rm["vol"] * 100.0
        ts_amt = rm["amount"]

        scales[sym] = {
            "price_scale": price_scale,
            "adj_factor_ref": rm["adj_factor"],
            "factor_scale": ev.get("factor", 1.0) / rm["adj_factor"],
            "adjclose_ratio": ev.get("adjclose", ev["close"]) / ev["close"],
            "vol_scale": ev.get("volume", vol_ref_shares) / vol_ref_shares,
            "amt_scale": ev.get("amount", ts_amt) / ts_amt if ts_amt > 0 else 1.0,
        }

    logger.info(f"成功计算 {len(scales)} 只股票的映射系数")

    # ── Step 5: 逐日拉取新数据并转换 ──
    csv_dir = Path(tempfile.mkdtemp(prefix="tushare_update_"))
    stock_records: Dict[str, list] = {}

    for td in trade_dates:
        logger.info(f"拉取 {td} ...")
        daily = _fetch(pro.daily, trade_date=td)
        time.sleep(delay)
        adj = _fetch(pro.adj_factor, trade_date=td)
        time.sleep(delay)

        if daily.empty:
            logger.warning(f"{td} 无数据")
            continue

        adj_map_d: Dict[str, float] = {}
        if not adj.empty:
            adj_map_d = dict(zip(adj["ts_code"].map(_ts_to_qlib), adj["adj_factor"]))

        for _, row in daily.iterrows():
            sym = _ts_to_qlib(row["ts_code"])
            if sym not in scales:
                continue

            sc = scales[sym]
            adj_f = adj_map_d.get(sym, sc["adj_factor_ref"])
            ps = sc["price_scale"]
            ts_vol_shares = row["vol"] * 100.0

            new_close = row["close"] * adj_f * ps
            new_open = row["open"] * adj_f * ps
            new_high = row["high"] * adj_f * ps
            new_low = row["low"] * adj_f * ps
            new_volume = ts_vol_shares * sc["vol_scale"]
            new_amount = row["amount"] * sc["amt_scale"]

            if ts_vol_shares > 0:
                ts_vwap = row["amount"] * 1000.0 / ts_vol_shares
                new_vwap = ts_vwap * adj_f * ps
            else:
                new_vwap = new_close

            new_factor = adj_f * sc["factor_scale"]
            new_adjclose = new_close * sc["adjclose_ratio"]

            pct = row.get("pct_chg", np.nan)
            new_change = pct / 100.0 if pd.notna(pct) else np.nan

            stock_records.setdefault(sym, []).append({
                "date": pd.Timestamp(td),
                "open": new_open,
                "high": new_high,
                "low": new_low,
                "close": new_close,
                "volume": new_volume,
                "amount": new_amount,
                "factor": new_factor,
                "adjclose": new_adjclose,
                "vwap": new_vwap,
                "change": new_change,
            })

    if not stock_records:
        logger.info("没有需要更新的数据")
        shutil.rmtree(csv_dir, ignore_errors=True)
        return

    # ── Step 6: 保存 CSV 并用 DumpDataUpdate 追加 ──
    logger.info(f"正在保存 {len(stock_records)} 只股票的 CSV 到临时目录...")
    for sym, records in stock_records.items():
        df = pd.DataFrame(records).sort_values("date")
        df.to_csv(csv_dir / f"{sym.lower()}.csv", index=False)

    logger.info("正在追加数据到 bin 文件...")
    updater = DumpDataUpdate(
        data_path=str(csv_dir),
        qlib_dir=str(qlib_path),
        freq="day",
        date_field_name="date",
        file_suffix=".csv",
        include_fields=",".join(FIELDS),
    )
    updater.dump()

    shutil.rmtree(csv_dir, ignore_errors=True)

    # ── 验证 ──
    new_calendar = _read_calendar(qlib_path)
    added = len(new_calendar) - len(calendar)
    logger.info(f"✓ 更新完成！数据截止: {new_calendar[-1]}，新增 {added} 个交易日")


def main():
    parser = argparse.ArgumentParser(
        description="使用 Tushare 增量更新 Qlib 数据集",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  python scripts/tushare_update_qlib.py --token YOUR_TOKEN
  python scripts/tushare_update_qlib.py --end_date 20260226
        """,
    )
    parser.add_argument(
        "--qlib_dir",
        default="~/.qlib/qlib_data/cn_data",
        help="Qlib 数据目录 (默认: ~/.qlib/qlib_data/cn_data)",
    )
    parser.add_argument(
        "--token",
        default="",
        help="Tushare Token (或设置 TUSHARE_TOKEN 环境变量)",
    )
    parser.add_argument(
        "--end_date",
        default="",
        help="截止日期 YYYYMMDD (默认: 今天)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="API 调用间隔秒数 (默认: 0.5)",
    )
    args = parser.parse_args()

    update(
        qlib_dir=args.qlib_dir,
        token=args.token,
        end_date=args.end_date,
        delay=args.delay,
    )


if __name__ == "__main__":
    main()
