# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
# -*- coding: utf-8 -*-
"""快照表构建：把每只股票的最新行情/估值/分位/股息率预计算成一张 5554 行小表。

筛选模块（PE/PB 低估、高股息、最新行情）直接查这张表，避免每次扫描 940 万行估值。
构建是一次性（数据同步后刷新一次），可接受数十秒与较大内存。

★ 2026-11-05 两处口径修复
--------------------------
1) `div_yield` 以前存的是**每股分红（元）**，没除以股价，却按「股息率 %」使用：
   条件⑩「股息率≥3%」实际选出的是 13 只高价股（茅台 51.98、吉比特 13.0…），
   真正股息率≥3% 的 516 只全被漏掉；TA 基本面分的股息维度也几乎恒为 0。
   现在按 `每股分红 / 收盘价 × 100` 存**百分比**（与前端口径、ta_ctx 的分段一致）。
2) 估值分位以前只有「全部历史」一档，导致条件筛选页的「估值回看年数」
   「最少估值样本数」两个输入框无论怎么调都不改变结果。
   现在预计算 1/3/5/10 年四档（pe_pct_* / pb_pct_*）与各档样本数 val_n_*，
   由 conditions 按用户选择取用；`pe_pct`/`pb_pct` 保留为 10 年档，向后兼容。
"""
import os
import threading
import time
from typing import Optional

import numpy as np
import pandas as pd

from . import db

# 可选估值回看窗口（年）。10 年档写入 pe_pct/pb_pct 主列（历史兼容）。
VAL_WINDOWS = (1, 3, 5, 10)

# 进程内估值数组缓存：首次构建读 964 万行（~20-30s），之后每日只追加新行
# （~1-2s）。SNAPSHOT_VAL_CACHE=0 可关闭（回退到每次全量读）。
_VAL_CACHE = {"lock": threading.Lock(), "state": None}
_VAL_CACHE_ENABLED = os.environ.get("SNAPSHOT_VAL_CACHE", "1") != "0"

SNAP_COLS = [
    "code", "date", "close", "prev_close", "pct_chg",
    "volume", "amount", "turnover",
    "pe_ttm", "pb", "pe_pct", "pb_pct", "div_yield",
    "pe_pct_1y", "pe_pct_3y", "pe_pct_5y",
    "pb_pct_1y", "pb_pct_3y", "pb_pct_5y",
    "val_n_1y", "val_n_3y", "val_n_5y", "val_n_10y",
]


def ensure_cols(conn) -> None:
    """老库补列：snapshot 是派生表，新增档位只加列不重建，避免丢数据。"""
    have = {r[1] for r in conn.execute("PRAGMA table_info(snapshot)")}
    for c in SNAP_COLS:
        if c not in have:
            conn.execute(f"ALTER TABLE snapshot ADD COLUMN {c} REAL")
    conn.commit()


# 兼容旧名（模块内部调用）
_ensure_cols = ensure_cols


def needs_rebuild(conn) -> bool:
    """老快照需要重算：新增列还没填过（val_n_10y 全空）说明是旧版构建的。

    不重算的话，新列全是 NULL，PE/PB 条件会静默返回 0 只——比报错更难发现。
    """
    try:
        n = conn.execute("SELECT COUNT(*) FROM snapshot").fetchone()[0]
        if n == 0:
            return True
        filled = conn.execute(
            "SELECT COUNT(*) FROM snapshot WHERE val_n_10y IS NOT NULL").fetchone()[0]
        return filled == 0
    except Exception:      # noqa: BLE001
        return True


def _val_window_block(val: pd.DataFrame, latest: pd.Series, years: int) -> pd.DataFrame:
    """单个回看窗口：每只股票「最新估值在其窗口内的分位」+ 窗口内样本数。

    只取每个 code 的最后一行（当前估值），因此不存在未来函数。
    ★ 保留为旧算法参考（单测对照）；生产路径用 _val_latest_all_windows。
    """
    cutoff = latest - pd.DateOffset(years=years)
    sub = val.loc[val["date"] >= cutoff, ["code", "date", "pe_ttm", "pb"]]
    g = sub.groupby("code", observed=True)
    n_pe = g["pe_ttm"].transform("count")
    n_pb = g["pb"].transform("count")
    sub = sub.assign(
        pe_pct=g["pe_ttm"].rank() / n_pe.replace(0, np.nan) * 100.0,
        pb_pct=g["pb"].rank() / n_pb.replace(0, np.nan) * 100.0,
        val_n=n_pe,
    )
    last = sub.groupby("code", observed=True).tail(1)
    suffix = "10y" if years >= 10 else f"{years}y"
    out = last[["code", "pe_pct", "pb_pct", "val_n"]].copy()
    out.columns = ["code", f"pe_pct_{suffix}", f"pb_pct_{suffix}", f"val_n_{suffix}"]
    return out


def invalidate_val_cache() -> None:
    """强制清空估值数组缓存（force 同步/外部改库后调用）。"""
    with _VAL_CACHE["lock"]:
        _VAL_CACHE["state"] = None


def _val_latest_from_arrays(code_ids, codes, dates, pe, pb) -> pd.DataFrame:
    """单遍计算每只股票最新 PE/PB 在 1/3/5/10 年窗口内的分位。

    与旧算法 `_val_window_block`（4 次 groupby.rank() 全量排名）逐值等价：
      rank = 小于最新值的样本数 + (等于最新值的样本数 + 1) / 2
      pct  = rank / 窗口内非空样本数 × 100
    但只计算「最新一行」，实测 4 个窗口合计 13-23s → ~1s。
    数组必须已按 (code_ids, dates) 升序。
    """
    if len(code_ids) == 0:
        return pd.DataFrame(columns=["code", "pe_ttm", "pb"])
    change = np.flatnonzero(code_ids[1:] != code_ids[:-1]) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(code_ids)]
    n = len(starts)
    last_idx = ends - 1
    last_dates = pd.Series(dates[last_idx])
    out = {"code": np.asarray(codes[code_ids[last_idx]], dtype=str)}
    for years in VAL_WINDOWS:
        suffix = "10y" if years >= 10 else f"{years}y"
        cut = (last_dates - pd.DateOffset(years=years)).to_numpy()
        pe_pct = np.full(n, np.nan)
        pb_pct = np.full(n, np.nan)
        vn = np.zeros(n, dtype=np.int64)
        for gi, (s, e) in enumerate(zip(starts, ends)):
            if dates[e - 1] < cut[gi]:          # 最新日期已经落在窗口外
                continue
            m = dates[s:e] >= cut[gi]
            x = pe[s:e][m]
            if len(x):
                cnt = int(np.count_nonzero(~np.isnan(x)))
                vn[gi] = cnt
                lv = x[-1]
                if cnt and not np.isnan(lv):
                    less = np.count_nonzero(x < lv)
                    eq = np.count_nonzero(x == lv)
                    pe_pct[gi] = (less + (eq + 1) / 2.0) / cnt * 100.0
            y = pb[s:e][m]
            if len(y):
                cnt = int(np.count_nonzero(~np.isnan(y)))
                lv = y[-1]
                if cnt and not np.isnan(lv):
                    less = np.count_nonzero(y < lv)
                    eq = np.count_nonzero(y == lv)
                    pb_pct[gi] = (less + (eq + 1) / 2.0) / cnt * 100.0
        out[f"pe_pct_{suffix}"] = pe_pct
        out[f"pb_pct_{suffix}"] = pb_pct
        out[f"val_n_{suffix}"] = vn
    out["pe_ttm"] = pe[last_idx]
    out["pb"] = pb[last_idx]
    df = pd.DataFrame(out)
    return df.rename(columns={"pe_pct_10y": "pe_pct", "pb_pct_10y": "pb_pct"})


def _val_latest_all_windows(val: pd.DataFrame) -> pd.DataFrame:
    """DataFrame 入口（单测对照/小数据用）；生产走 _load_val_arrays 缓存。"""
    if val.empty:
        return pd.DataFrame(columns=["code", "pe_ttm", "pb"])
    v = val.sort_values(["code", "date"])
    cat = v["code"].astype("category")
    codes = np.asarray(cat.cat.categories, dtype=str)
    code_ids = cat.cat.codes.to_numpy(dtype=np.int32)
    dates = v["date"].to_numpy()
    pe = pd.to_numeric(v["pe_ttm"], errors="coerce").astype("float32").to_numpy()
    pb = pd.to_numeric(v["pb"], errors="coerce").astype("float32").to_numpy()
    return _val_latest_from_arrays(code_ids, codes, dates, pe, pb)


def _read_full_val_arrays(conn):
    """全量读取估值表为排序数组。返回 (code_ids, codes, dates, pe, pb,
    count, max_rowid, max_date)。"""
    df = pd.read_sql_query(
        "SELECT rowid AS _rid, code, date, pe_ttm, pb FROM valuation", conn)
    if df.empty:
        return (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=str),
                np.zeros(0, dtype="datetime64[ns]"),
                np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32),
                0, 0, pd.Timestamp("1970-01-01"))
    cat = df["code"].astype("category")
    codes = np.asarray(cat.cat.categories, dtype=str)
    code_ids = cat.cat.codes.to_numpy(dtype=np.int32)
    dates = pd.to_datetime(df["date"], errors="coerce").to_numpy()
    pe = pd.to_numeric(df["pe_ttm"], errors="coerce").astype("float32").to_numpy()
    pb = pd.to_numeric(df["pb"], errors="coerce").astype("float32").to_numpy()
    order = np.lexsort((dates, code_ids))
    code_ids, dates, pe, pb = code_ids[order], dates[order], pe[order], pb[order]
    rids = df["_rid"].to_numpy()
    max_rid = int(rids.max()) if len(rids) else 0
    max_date = pd.Series(dates).max()
    if pd.isna(max_date):
        max_date = pd.Timestamp("1970-01-01")
    return code_ids, codes, dates, pe, pb, len(df), max_rid, max_date


def _load_val_arrays(conn):
    """估值数组缓存：首次全量读，之后只追加 rowid 更大的新行。

    缓存失效条件（任一 → 全量重建）：库路径变化 / 行数减少 / 追加行日期回退 /
    行数与净增不一致。force 同步前由调用方 invalidate_val_cache() 主动清空。
    """
    if not _VAL_CACHE_ENABLED:
        ids, codes, dates, pe, pb, _, _, _ = _read_full_val_arrays(conn)
        return ids, codes, dates, pe, pb
    path = db.db_path()
    with _VAL_CACHE["lock"]:
        st = _VAL_CACHE["state"]
        try:
            db_count = int(conn.execute("SELECT COUNT(*) FROM valuation").fetchone()[0])
        except Exception:  # noqa: BLE001
            db_count = -1
        if st is not None and st["path"] == path and db_count >= st["count"]:
            try:
                new = pd.read_sql_query(
                    "SELECT rowid AS _rid, code, date, pe_ttm, pb FROM valuation "
                    "WHERE rowid > ?", conn, params=(st["max_rowid"],))
            except Exception:  # noqa: BLE001
                new = None
            if new is not None and new.empty and db_count == st["count"]:
                return st["code_ids"], st["codes"], st["dates"], st["pe"], st["pb"]
            if (new is not None and not new.empty
                    and db_count == st["count"] + len(new)):
                dts = pd.to_datetime(new["date"], errors="coerce")
                new_max = pd.Series(dts).max()
                if pd.notna(new_max) and new_max >= st["max_date"]:
                    codes_list = list(st["codes"])
                    mapping = dict(st["code_to_id"])
                    raw = new["code"].astype(str).to_numpy()
                    ids = np.empty(len(raw), dtype=np.int32)
                    for i, c in enumerate(raw):
                        j = mapping.get(c)
                        if j is None:
                            j = len(codes_list)
                            mapping[c] = j
                            codes_list.append(c)
                        ids[i] = j
                    nd = dts.to_numpy()
                    npe = pd.to_numeric(new["pe_ttm"], errors="coerce") \
                        .astype("float32").to_numpy()
                    npb = pd.to_numeric(new["pb"], errors="coerce") \
                        .astype("float32").to_numpy()
                    code_ids = np.concatenate([st["code_ids"], ids])
                    dates = np.concatenate([st["dates"], nd])
                    pe = np.concatenate([st["pe"], npe])
                    pb = np.concatenate([st["pb"], npb])
                    order = np.lexsort((dates, code_ids))
                    code_ids, dates, pe, pb = (code_ids[order], dates[order],
                                               pe[order], pb[order])
                    codes = np.asarray(codes_list, dtype=str)
                    st2 = {
                        "path": path, "count": db_count,
                        "max_rowid": int(new["_rid"].max()),
                        "max_date": max(st["max_date"], new_max),
                        "code_to_id": mapping, "codes": codes,
                        "code_ids": code_ids, "dates": dates, "pe": pe, "pb": pb,
                    }
                    _VAL_CACHE["state"] = st2
                    return code_ids, codes, dates, pe, pb
        # 全量重建
        code_ids, codes, dates, pe, pb, count, max_rid, max_date = \
            _read_full_val_arrays(conn)
        _VAL_CACHE["state"] = {
            "path": path, "count": count, "max_rowid": max_rid,
            "max_date": max_date,
            "code_to_id": {str(c): i for i, c in enumerate(codes)},
            "codes": codes, "code_ids": code_ids, "dates": dates,
            "pe": pe, "pb": pb,
        }
        return code_ids, codes, dates, pe, pb


def build_snapshot(progress_cb=None) -> dict:
    """构建/刷新 snapshot 表。返回统计信息。"""
    t0 = time.time()
    rconn = db.reader()
    # 964 万行估值全表扫描：mmap + 大 page cache 实测 31.7s → 21.3s
    try:
        rconn.execute("PRAGMA mmap_size = 2147483648")
        rconn.execute("PRAGMA cache_size = -262144")
    except Exception:      # noqa: BLE001 —— 只读连接上个别 PRAGMA 不可用时忽略
        pass
    wconn = db.writer()
    db.ensure_schema(wconn)  # 确保 snapshot 表存在
    _ensure_cols(wconn)

    def cb(frac, msg):
        if progress_cb:
            progress_cb(frac, 1.0, msg)

    # ---------- 1. 最新日线 + 前收（纯 SQL，快） ----------
    cb(0.04, "日线最新快照")
    daily = pd.read_sql_query(
        "SELECT d.code, d.date, d.close, d.volume, d.amount, d.turnover, "
        "       (SELECT d2.close FROM daily d2 "
        "        WHERE d2.code=d.code AND d2.date<d.date "
        "        ORDER BY d2.date DESC LIMIT 1) AS prev_close "
        "FROM daily d "
        "WHERE d.date = (SELECT MAX(date) FROM daily WHERE code=d.code)",
        rconn)

    # ---------- 2. 最新估值 + 多窗口 PE/PB 分位 ----------
    cb(0.12, "读取估值历史")
    code_ids, codes, dates, pe, pb = _load_val_arrays(rconn)
    if len(code_ids):
        cb(0.20, "估值分位（单遍）")
        val_latest = _val_latest_from_arrays(code_ids, codes, dates, pe, pb)
        cb(0.60, "估值分位完成")
    else:
        val_latest = pd.DataFrame(columns=["code", "pe_ttm", "pb", "pe_pct", "pb_pct"])

    # ---------- 3. 最近一年股息率（dividend 仅 5 万行，轻） ----------
    cb(0.62, "股息率计算")
    latest_date = daily["date"].max() if not daily.empty else None
    div = pd.read_sql_query(
        "SELECT code, ex_date, cash_per_10 FROM dividend", rconn)
    div_snap = pd.DataFrame(columns=["code", "div_dps"])
    if not div.empty and latest_date:
        import datetime as _dt
        try:
            cutoff = (_dt.datetime.strptime(str(latest_date), "%Y-%m-%d")
                      - _dt.timedelta(days=365)).strftime("%Y-%m-%d")
        except Exception:
            cutoff = None
        if cutoff:
            div_recent = div[div["ex_date"] >= cutoff]
            dps = div_recent.groupby("code")["cash_per_10"].sum() / 10.0
            div_snap = pd.DataFrame({
                "code": dps.index.astype(str),
                "div_dps": dps.values,
            })

    # ---------- 4. 合并 ----------
    cb(0.72, "合并写入")
    snap = daily.merge(val_latest, on="code", how="left")
    snap = snap.merge(div_snap, on="code", how="left")
    snap["code"] = snap["code"].astype(str)
    if "prev_close" in snap.columns:
        snap["pct_chg"] = np.where(
            snap["prev_close"].notna() & (snap["prev_close"] != 0),
            (snap["close"] - snap["prev_close"]) / snap["prev_close"] * 100.0,
            np.nan)
    else:
        snap["pct_chg"] = np.nan

    # ★ 股息率 = 每股分红 / 收盘价 × 100（百分比）。旧版漏了除法。
    if "div_dps" in snap.columns:
        close = pd.to_numeric(snap["close"], errors="coerce")
        snap["div_yield"] = np.where(close > 0,
                                     snap["div_dps"] / close * 100.0, np.nan)
    else:
        snap["div_yield"] = np.nan

    for c in SNAP_COLS:
        if c not in snap.columns:
            snap[c] = np.nan
    snap = snap[SNAP_COLS]

    # ---------- 5. 写入（先清空再批量写；列名显式，兼容 ALTER 追加的列） ----------
    cb(0.85, "写入数据库")
    snap = snap.where(pd.notna(snap), None)
    records = [tuple(None if (isinstance(v, float) and (v != v)) else v
                     for v in r) for r in snap.itertuples(index=False, name=None)]
    placeholders = ",".join("?" * len(SNAP_COLS))
    with db.write_lock():
        wconn.execute("DELETE FROM snapshot")
        wconn.executemany(
            f"INSERT OR REPLACE INTO snapshot ({','.join(SNAP_COLS)}) "
            f"VALUES ({placeholders})", records)
        wconn.commit()

    cb(1.0, "完成")
    return {
        "rows": len(snap),
        "elapsed": round(time.time() - t0, 2),
    }


def latest_rows(limit: int = 500) -> list[dict]:
    """读取快照表（供筛选模块直接查）。"""
    rconn = db.reader()
    df = pd.read_sql_query(
        "SELECT * FROM snapshot ORDER BY code LIMIT ?", rconn,
        params=(int(limit),))
    return df.where(pd.notna(df), None).to_dict(orient="records")


def snapshot_ready() -> bool:
    """快照表是否已构建。"""
    rconn = db.reader()
    try:
        n = rconn.execute("SELECT COUNT(*) FROM snapshot").fetchone()[0]
        return n > 0
    except Exception:
        return False
