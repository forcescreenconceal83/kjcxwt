# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
# -*- coding: utf-8 -*-
"""easy-tdx 快速同步通道（逐股日线主数据源，缺库自动降级）。

为什么单独一个模块
==================
HTTP 链路逐只请求，全 A 约 30 分钟；TDX 走通达信 TCP 协议（7709 端口），
实测快一个数量级。2026-11-09 重新标定（旧「必须单连接」结论已更正）：

    同一最优主机 + 8 个独立连接：800 只随机样本 **零失败**，3.4 ms/只
    → 全市场 5579 只约 **19 秒**（16 连接约 10 秒，仍零失败）
    单连接串行：23.3 ms/只 → 全市场约 2.2 分钟

★ 旧结论为什么错（2026-10-19 写的「单连接」）：当时每个并发线程各自调用
  `MacClient.from_best_host()`，它会 ping 全部主机并**写同一个配置文件**
  （C:\\Users\\...\\.easy_tdx\\config.json），多线程竞争 → 配置写入冲突 +
  主机不一致，才出现 15.7% 异常。正确做法：**只探测一次最优主机**，后续所有
  连接直接 `MacClient(host, port)` 复用，每个连接单线程串行。

★ 三条仍然成立的数据结论（不要"优化"掉）：
1. 复权口径与本地库不完全一致：末日收盘通常一致，但历史比值可能轻微偏离
   （两家对分红的处理不同）。合并时**必须做重叠期比值对齐**，否则历史跳空。
2. 字段单位：`vol` 是「股」、`amount` 是「元」、`float_shares` 是「万股」
   （×10000 才是股）。本地 `outstanding_share` 存的也是股。
3. **盘中 TDX 会返回当天未收盘的 bar**。本模块在 `fetch_kline` 统一按
   `trade_cal.last_finished_trade_date()` 过滤，**绝不写当天未完成 bar**。
   （2026-11-06 主库全市场半截 bar 事故的根因就是这里缺闸门。）

安全边界
--------
· 只 UPSERT 已完成交易日的日期，不删除任何本地行；
· 比值偏离 > 0.5% 时，把**新数据缩放到本地基准**（不动历史），并记录警告；
· 任何异常都只影响单只股票，继续下一只。
"""
from __future__ import annotations

import math
import threading
import time
from datetime import date, timedelta
from typing import Callable, List, Optional

import numpy as np
import pandas as pd

from . import db, trade_cal

# ---------------------------------------------------------------------------
# 可选依赖：没装就降级，不影响主流程
# ---------------------------------------------------------------------------
try:                                            # pragma: no cover
    from easy_tdx import Adjust, MacClient, Market, Period
    _AVAILABLE = True
    _IMPORT_ERR = None
except Exception as e:                          # noqa: BLE001
    _AVAILABLE = False
    _IMPORT_ERR = f"{type(e).__name__}: {e}"
    Adjust = MacClient = Market = Period = None  # type: ignore

# ★ 默认不再自限速（用户明确授权）。仍保留 interval_ms 参数：
#   调大只影响单连接内相邻请求的间隔，不影响 8 个连接之间的并发。
MIN_INTERVAL_MS = 0
DEFAULT_CONNECTIONS = 8
MAX_CONNECTIONS = 16

# 比值偏离超过这个值就认为复权基准不同，需要缩放对齐
RATIO_TOL = 0.005
OVERLAP_DAYS = 20          # 用最近 20 个重叠日算比值中位数
OVERLAP_WRITE_BARS = 5     # 增量每次回写最近 5 根：覆盖盘中半截 bar / 源端修正
DEFAULT_COUNT = 400        # 首次/长期未同步时拉取的 K 线根数（覆盖一年多的交易日）
MIN_INCREMENT = 30         # 增量模式最少拉 30 根（20 根重叠对齐 + 10 根余量）
FLUSH_ROWS = 200           # 手工同步（无 row_sink 时）的批量写阈值

# 最优主机缓存：只探测一次；所有连接复用同一 host/port
_HOST = {"host": None, "port": None, "ts": 0.0}
_HOST_LOCK = threading.Lock()
_HOST_TTL = 600.0


def _host_once() -> tuple[str, int]:
    """返回 (host, port)。进程内只探测一次；失败时退回 easy_tdx 保存的主机。"""
    now = time.time()
    with _HOST_LOCK:
        if _HOST["host"] and now - _HOST["ts"] < _HOST_TTL:
            return _HOST["host"], _HOST["port"]
        probe = None
        try:
            probe = MacClient.from_best_host()      # 会 ping 并保存最优主机
            host, port = probe._host, probe._port
        except Exception:                          # noqa: BLE001
            try:
                probe = MacClient()                # 退回上次保存的主机
                host, port = probe._host, probe._port
            except Exception as e:                 # noqa: BLE001
                raise RuntimeError(f"TDX 主机探测失败: {type(e).__name__}: {e}")
        finally:
            if probe is not None:
                try:
                    probe.close()
                except Exception:                  # noqa: BLE001
                    pass
        _HOST.update(host=host, port=port, ts=now)
        return host, port


def _throttle(interval_ms: int, box: list) -> None:
    """单连接内的节流（每个 worker 一个 box，互不影响）。"""
    gap = max(0, int(interval_ms)) / 1000.0
    if gap <= 0:
        return
    wait = gap - (time.time() - box[0])
    if wait > 0:
        time.sleep(wait)
    box[0] = time.time()


def _default_ready_date() -> str:
    """最近已完成交易日；日历降级时退回快照定格日/昨日，绝不使用 today。"""
    d = trade_cal.last_finished_trade_date()
    if d:
        return str(d)[:10]
    d = trade_cal.spot_ready_date()
    if d:
        return str(d)[:10]
    return (date.today() - timedelta(days=1)).strftime("%Y-%m-%d")


def _filter_ready(df: Optional[pd.DataFrame], ready_date: str) -> Optional[pd.DataFrame]:
    """只保留 <= ready_date 的 bar（纯函数，便于单测）。"""
    if df is None or not len(df) or "date" not in df.columns:
        return df
    rd = str(ready_date)[:10]
    out = df[df["date"].astype(str).str[:10] <= rd]
    return out.reset_index(drop=True) if len(out) else None


def available() -> bool:
    return _AVAILABLE


def status() -> dict:
    return {"available": _AVAILABLE, "error": _IMPORT_ERR,
            "install": "pip install git+https://github.com/clong365/easy_tdx.git",
            "connections": DEFAULT_CONNECTIONS, "interval_ms": MIN_INTERVAL_MS,
            "note": "默认 8 连接、0 节流；盘中自动过滤当天未完成 bar"}


def market_of(code: str):
    """代码 → easy_tdx 的 Market 枚举（与 exchange_of 同一套前缀规则）。"""
    c = str(code or "")
    if c[:2] in ("43", "83", "87", "88", "92"):
        return Market.BJ
    return Market.SH if c[:1] in ("6", "9", "5") else Market.SZ


# ---------------------------------------------------------------------------
# 单只拉取 + 列归一化
# ---------------------------------------------------------------------------
def fetch_kline(client, code: str, count: int = DEFAULT_COUNT,
                ready_date: Optional[str] = None,
                strict: bool = False) -> Optional[pd.DataFrame]:
    """拉一只票的日线（前复权），返回统一列名的 DataFrame。

    ready_date：只保留 <= 该日期的 bar。默认取最近已完成交易日，
    盘中调用绝不会拿到当天半截 bar。
    strict：True 时网络异常向上抛（供连接池区分「无数据/连接故障」）。
    """
    try:
        df = client.get_stock_kline(market_of(code), str(code),
                                    Period.DAILY, count=int(count),
                                    adjust=Adjust.QFQ)
    except Exception:                          # noqa: BLE001
        if strict:
            raise
        return None
    if df is None or not len(df):
        return None
    out = pd.DataFrame({
        "date": pd.to_datetime(df["datetime"]).dt.strftime("%Y-%m-%d"),
        "open": pd.to_numeric(df["open"], errors="coerce"),
        "high": pd.to_numeric(df["high"], errors="coerce"),
        "low": pd.to_numeric(df["low"], errors="coerce"),
        "close": pd.to_numeric(df["close"], errors="coerce"),
        "volume": pd.to_numeric(df["vol"], errors="coerce"),
        "amount": pd.to_numeric(df["amount"], errors="coerce"),
    })
    # float_shares 单位是「万股」→ 股
    if "float_shares" in df.columns:
        out["outstanding_share"] = pd.to_numeric(df["float_shares"], errors="coerce") * 1e4
    else:
        out["outstanding_share"] = np.nan
    out = out.dropna(subset=["close"])
    out = out[(out["close"] > 0) & (out["high"] >= out["low"])]
    # ★TDX 内部是 float32，直接写库会留下 11.640000343322754 这种浮点尾巴。
    #   价格统一保留 3 位（A 股 2 位、部分基金 3 位），量/额取整。
    for col in ("open", "high", "low", "close"):
        out[col] = out[col].astype(float).round(3)
    for col in ("volume", "amount", "outstanding_share"):
        out[col] = out[col].astype(float).round(0)
    # 换手率 = 成交量 / 流通股（与主库口径一致：小数）
    os_ = out["outstanding_share"]
    out["turnover"] = np.where(os_ > 0, out["volume"] / os_, np.nan)
    out = _filter_ready(out, ready_date or _default_ready_date())
    return out.reset_index(drop=True) if out is not None and len(out) else None


# ---------------------------------------------------------------------------
# 复权基准对齐
# ---------------------------------------------------------------------------
def _align_to_local(conn, code: str, new_df: pd.DataFrame) -> tuple:
    """把 TDX 的新数据对齐到本地库的复权基准。

    返回 (对齐后的 df, 比值, 是否缩放)
    · 用最近 20 个重叠日的 close 比值中位数
    · 偏离 > RATIO_TOL 就缩放新数据（**不动历史**），保证拼接处不跳空
    """
    old = pd.read_sql_query(
        "SELECT date, close FROM daily WHERE code=? ORDER BY date DESC LIMIT ?",
        conn, params=(str(code), OVERLAP_DAYS * 3))
    if old.empty:
        return new_df, 1.0, False
    m = new_df.merge(old, on="date", suffixes=("", "_old"), how="inner").tail(OVERLAP_DAYS)
    if len(m) < 3:
        return new_df, 1.0, False
    old_c = pd.to_numeric(m["close_old"], errors="coerce").to_numpy(dtype=float)
    new_c = pd.to_numeric(m["close"], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(old_c) & np.isfinite(new_c) & (new_c > 0)
    if ok.sum() < 3:
        return new_df, 1.0, False
    ratio = float(np.median(old_c[ok] / new_c[ok]))
    if not math.isfinite(ratio) or ratio <= 0:
        return new_df, 1.0, False
    if abs(ratio - 1.0) <= RATIO_TOL:
        return new_df, ratio, False
    out = new_df.copy()
    for col in ("open", "high", "low", "close"):
        out[col] = out[col].astype(float) * ratio
    return out, ratio, True


# ---------------------------------------------------------------------------
# 写库辅助
# ---------------------------------------------------------------------------
_INSERT_DAILY = ("INSERT OR REPLACE INTO daily"
                 "(code,date,open,high,low,close,volume,amount,turnover,outstanding_share)"
                 " VALUES(?,?,?,?,?,?,?,?,?,?)")


def _rows_from_df(code: str, df: pd.DataFrame) -> list:
    """DataFrame → daily 行元组；NaN 转 None。"""
    rows = []
    for r in df.itertuples(index=False):
        d = r.date.strftime("%Y-%m-%d") if hasattr(r.date, "strftime") else str(r.date)[:10]
        os_ = (float(r.outstanding_share)
               if pd.notna(r.outstanding_share) and math.isfinite(float(r.outstanding_share))
               else None)
        vol = float(r.volume) if pd.notna(r.volume) else None
        amt = float(r.amount) if pd.notna(r.amount) else None
        turn = float(r.turnover) if pd.notna(r.turnover) else (
            (vol / os_) if (vol and os_ and os_ > 0) else None)
        rows.append((str(code), d, float(r.open), float(r.high), float(r.low),
                     float(r.close), vol, amt, turn, os_))
    return rows


class _BatchWriter:
    """手工同步专用：线程安全、按 FLUSH_ROWS 批量提交（主同步走 row_sink）。"""

    def __init__(self, conn):
        self.conn = conn
        self.rows: list = []
        self.lock = threading.Lock()
        self.written = 0
        self.errors: list = []

    def put(self, code: str, df: pd.DataFrame) -> None:
        rows = _rows_from_df(code, df)
        if not rows:
            return
        with self.lock:
            self.rows.extend(rows)
            if len(self.rows) >= FLUSH_ROWS:
                self._flush_locked()

    def _flush_locked(self) -> None:
        if not self.rows:
            return
        rows, self.rows = self.rows, []
        try:
            with db.write_lock():
                self.conn.executemany(_INSERT_DAILY, rows)
                self.conn.commit()
            self.written += len(rows)
        except Exception as e:                 # noqa: BLE001
            self.errors.append(f"批量写失败({len(rows)}行): {type(e).__name__}: {str(e)[:80]}")
            with db.write_lock():
                for r in rows:
                    try:
                        self.conn.execute(_INSERT_DAILY, r)
                        self.conn.commit()
                        self.written += 1
                    except Exception as e2:    # noqa: BLE001
                        if len(self.errors) < 10:
                            self.errors.append(f"{r[0]} {r[1]}: {type(e2).__name__}")

    def close(self) -> int:
        with self.lock:
            self._flush_locked()
            return self.written


def _save_progress(last_dates: dict) -> None:
    """手工同步后更新 code_progress.daily_date（只前进，不倒退）。"""
    if not last_dates:
        return
    try:
        conn = db.writer()
        with db.write_lock():
            conn.execute(
                "CREATE TABLE IF NOT EXISTS code_progress("
                "code TEXT PRIMARY KEY, daily_date TEXT, val_date TEXT)")
            conn.executemany(
                "INSERT INTO code_progress(code,daily_date) VALUES(?,?) "
                "ON CONFLICT(code) DO UPDATE SET daily_date=excluded.daily_date "
                "WHERE excluded.daily_date > IFNULL(code_progress.daily_date,'')",
                [(str(c), str(d)[:10]) for c, d in last_dates.items()])
            conn.commit()
    except Exception:                          # noqa: BLE001 —— 进度表失败不影响数据
        pass


# ---------------------------------------------------------------------------
# 批量同步
# ---------------------------------------------------------------------------
def _local_last(conn) -> dict:
    """{code: 本地最新日期}。一次 GROUP BY 拿全量，别逐只查（5500 次查询会很慢）。"""
    try:
        cur = conn.execute("SELECT code, MAX(date) FROM daily GROUP BY code")
        return {str(r[0]): str(r[1])[:10] for r in cur if r[0] and r[1]}
    except Exception:                          # noqa: BLE001
        return {}


def _count_for(last: Optional[str], today=None) -> int:
    """按「本地缺口」算需要拉多少根，而不是每次都拉 400 根。

    ★ 增量拉取的收益不只是省流量：TDX 返回的每一根都要走
      `_align_to_local` + 逐行 UPSERT，400 根 → 30 根能把写入侧开销压掉一个量级。
      自然日 → 交易日按 ×0.72 近似（一年 365 天约 244 个交易日）。
    """
    if not last:
        return DEFAULT_COUNT
    try:
        d0 = date.fromisoformat(str(last)[:10])
    except (TypeError, ValueError):
        return DEFAULT_COUNT
    d1 = today or date.today()
    gap = (d1 - d0).days
    if gap <= 0:
        return MIN_INCREMENT          # 已是最新，仍拉一点做复权比值校验
    need = int(gap * 0.72) + OVERLAP_DAYS + 5
    return max(MIN_INCREMENT, min(DEFAULT_COUNT, need))


def _pick_write_rows(df2: pd.DataFrame, last_d: Optional[str],
                     full: bool) -> pd.DataFrame:
    """选择要写库的行：全量=全部；增量=新日期 + 最近 5 根重叠（用于纠错）。"""
    if full or not last_d:
        return df2
    ld = str(last_d)[:10]
    new = df2[df2["date"] > ld]
    overlap = df2[df2["date"] <= ld].tail(OVERLAP_WRITE_BARS)
    if not len(overlap):
        return new
    if not len(new):
        return overlap
    return (pd.concat([overlap, new], ignore_index=True)
            .drop_duplicates("date").sort_values("date"))


def sync_daily(codes: List[str], count: Optional[int] = None,
               progress_cb=None, dry_run: bool = False,
               interval_ms: int = MIN_INTERVAL_MS, mode: str = "auto",
               connections: int = DEFAULT_CONNECTIONS,
               last_map: Optional[dict] = None,
               ready_date: Optional[str] = None,
               row_sink: Optional[Callable] = None,
               cancel_check: Optional[Callable] = None) -> dict:
    """用 easy-tdx 批量补日线（默认 8 连接、0 节流）。

    mode:
      · "auto"（默认）：**增量**——按本地每只票的最新日期只拉缺口 + 20 根对齐缓冲
      · "full"       ：无视本地进度，统一拉 `count` 根（首次建库/怀疑数据损坏时用）

    last_map：{code: 'YYYY-MM-DD'} 本地最新日期；传了就省一次全表 GROUP BY。
    ready_date：最近已完成交易日；盘中运行会自动过滤当天未完成 bar。
    row_sink：若提供，则由调用方负责写库（主同步的批量写缓冲）；
              不提供则本函数批量写库并更新 code_progress。
    """
    if not available():
        return {"ok": 0, "failed": 0, "skipped": len(codes or []), "rows": 0,
                "aligned": [], "elapsed": 0.0, "last_dates": {},
                "error": "easy-tdx 未安装", "hint": status()["install"]}

    codes = list(dict.fromkeys(str(c) for c in (codes or []) if c))
    if not codes:
        return {"ok": 0, "failed": 0, "skipped": 0, "rows": 0,
                "aligned": [], "elapsed": 0.0, "last_dates": {},
                "error": "股票列表为空"}

    rd = str(ready_date)[:10] if ready_date else _default_ready_date()
    try:
        rd_date = date.fromisoformat(rd)
    except ValueError:
        rd = _default_ready_date()
        rd_date = date.fromisoformat(rd)

    if last_map is None:
        last_map = _local_last(db.reader()) if (mode == "auto" and not count) else {}
    else:
        last_map = {str(k): str(v)[:10] for k, v in last_map.items() if v}

    plan = []
    for code in codes:
        if count:
            cnt = int(count)
        elif mode == "auto":
            cnt = _count_for(last_map.get(code), rd_date)
        else:
            cnt = DEFAULT_COUNT
        plan.append((code, cnt))
    inc_n = sum(1 for _, c in plan if c < DEFAULT_COUNT)
    full_n = len(plan) - inc_n
    cnt_sum = sum(c for _, c in plan)

    nconn = max(1, min(int(connections or DEFAULT_CONNECTIONS), MAX_CONNECTIONS, len(plan)))
    chunks = [plan[i::nconn] for i in range(nconn)]

    try:
        host, port = _host_once()
    except Exception as e:                     # noqa: BLE001
        return {"ok": 0, "failed": len(plan), "skipped": 0, "rows": 0,
                "aligned": [], "elapsed": 0.0, "last_dates": {},
                "error": f"{type(e).__name__}: {str(e)[:160]}", "errors": []}

    writer = None if dry_run or row_sink is not None else _BatchWriter(db.writer())

    lock = threading.Lock()
    stats = {"ok": 0, "failed": 0, "skipped": 0, "rows": 0}
    aligned: list = []
    errors: list = []
    last_dates: dict = {}
    done = [0]
    t0 = time.time()
    tick_every = max(1, len(plan) // 100)

    def _tick():
        with lock:
            done[0] += 1
            n = done[0]
            ok = stats["ok"]
        if progress_cb and (n % tick_every == 0 or n == len(plan)):
            el = time.time() - t0
            eta = int(el / max(n, 1) * (len(plan) - n))
            progress_cb(n, len(plan),
                        f"TDX 同步 {n}/{len(plan)}（成功 {ok}，"
                        f"约剩 {eta // 60} 分 {eta % 60} 秒）")

    def work(chunk):
        box = [0.0]
        client = None
        try:
            client = MacClient(host=host, port=port)
            client.connect()
        except Exception as e:                 # noqa: BLE001
            with lock:
                stats["failed"] += len(chunk)
                if len(errors) < 10:
                    errors.append(f"连接失败: {type(e).__name__}: {str(e)[:100]}")
            for _ in chunk:
                _tick()
            return
        try:
            for code, cnt in chunk:
                if cancel_check is not None and cancel_check():
                    break
                _throttle(interval_ms, box)
                try:
                    df = fetch_kline(client, code, cnt, ready_date=rd, strict=True)
                except Exception as e:         # noqa: BLE001
                    with lock:
                        stats["failed"] += 1
                        if len(errors) < 10:
                            errors.append(f"{code}: {type(e).__name__}: {str(e)[:80]}")
                    _tick()
                    continue
                if df is None or not len(df):
                    with lock:
                        stats["skipped"] += 1
                    _tick()
                    continue
                try:
                    df2, ratio, scaled = _align_to_local(db.reader(), code, df)
                except Exception:              # noqa: BLE001
                    with lock:
                        stats["failed"] += 1
                        if len(errors) < 10:
                            errors.append(f"{code} 对齐失败")
                    _tick()
                    continue
                wdf = _pick_write_rows(df2, last_map.get(code),
                                       full=(bool(count) or mode == "full"))
                if len(wdf):
                    wdf = wdf.copy()
                    wdf["date"] = pd.to_datetime(wdf["date"], errors="coerce")
                    wdf = wdf.dropna(subset=["date"])
                if len(wdf):
                    try:
                        if row_sink is not None:
                            if not dry_run:
                                row_sink(code, wdf)
                        elif writer is not None and not dry_run:
                            writer.put(code, wdf)
                    except Exception as e:     # noqa: BLE001
                        with lock:
                            stats["failed"] += 1
                            if len(errors) < 10:
                                errors.append(f"{code} 写入失败: {type(e).__name__}")
                        _tick()
                        continue
                with lock:
                    stats["ok"] += 1
                    stats["rows"] += len(wdf)
                    last_dates[code] = str(df2["date"].max())[:10]
                    if scaled and len(aligned) < 30:
                        aligned.append({"code": code, "ratio": round(ratio, 5)})
                _tick()
        finally:
            try:
                if client is not None:
                    client.close()
            except Exception:                  # noqa: BLE001
                pass

    from concurrent.futures import ThreadPoolExecutor
    try:
        with ThreadPoolExecutor(max_workers=nconn, thread_name_prefix="tdx") as ex:
            list(ex.map(work, chunks))
    except Exception as e:                     # noqa: BLE001
        with lock:
            if len(errors) < 10:
                errors.append(f"连接池异常: {type(e).__name__}: {str(e)[:100]}")
    finally:
        written = writer.close() if writer is not None else 0
        # 手工同步（无 row_sink）自己更新进度表；主同步由 sync.py 批量提交后统一更新。
        if row_sink is None and not dry_run and last_dates:
            _save_progress(last_dates)

    elapsed = round(time.time() - t0, 1)
    if writer is not None:
        stats["rows"] = written
        if writer.errors:
            errors.extend(writer.errors[:10])
    total_done = stats["ok"] + stats["failed"] + stats["skipped"]
    return {
        "ok": stats["ok"], "failed": stats["failed"], "skipped": stats["skipped"],
        "rows": stats["rows"], "aligned": aligned, "n_aligned": len(aligned),
        "elapsed": elapsed, "mode": mode, "inc_n": inc_n, "full_n": full_n,
        "avg_count": round(cnt_sum / len(plan), 1) if plan else 0,
        "speed": round(total_done / elapsed, 1) if elapsed > 0 else None,
        "dry_run": dry_run, "interval_ms": int(interval_ms), "connections": nconn,
        "ready_date": rd,
        "last_dates": last_dates,
        "written_rows": stats["rows"],
        "role": "primary",
        "note": (f"通达信通道（{'增量' if mode == 'auto' and not count else '全量'}，"
                 f"平均每只拉 {round(cnt_sum / len(plan), 1) if plan else 0} 根，"
                 f"{nconn} 连接，节流 {int(interval_ms)}ms/只，截止 {rd}）；"
                 f"{stats['ok']} 只成功、{stats['skipped']} 只无数据、"
                 f"{stats['failed']} 只失败。"),
        "errors": errors,
    }
