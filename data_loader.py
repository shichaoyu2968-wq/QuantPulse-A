"""Online A-share market data loader powered by AkShare (in-memory cached only)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Sequence

import akshare as ak
import pandas as pd
import streamlit as st

POPULAR_STOCKS: dict[str, str] = {
    "600519": "贵州茅台",
    "300750": "宁德时代",
    "600036": "招商银行",
    "000858": "五粮液",
    "601318": "中国平安",
    "002594": "比亚迪",
    "000001": "平安银行",
    "601899": "紫金矿业",
}

# 18 representative CSI 300 / A-share core constituents across major sectors
DEFAULT_STOCK_POOL: dict[str, str] = {
    "600519": "贵州茅台",
    "300750": "宁德时代",
    "600036": "招商银行",
    "601318": "中国平安",
    "000858": "五粮液",
    "002594": "比亚迪",
    "000333": "美的集团",
    "601899": "紫金矿业",
    "600900": "长江电力",
    "600276": "恒瑞医药",
    "600030": "中信证券",
    "000001": "平安银行",
    "600887": "伊利股份",
    "601857": "中国石油",
    "600028": "中国石化",
    "300059": "东方财富",
    "002415": "海康威视",
    "601012": "隆基绿能",
}

KNOWN_STOCK_NAMES: dict[str, str] = {**DEFAULT_STOCK_POOL, **POPULAR_STOCKS}

def _get_app_runtime_dir() -> Path:
    """Return executable folder when frozen by PyInstaller, or module folder in dev mode."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


DEFAULT_WATCHLIST_CODES: list[str] = ["600519", "300750", "600036", "601318"]
WATCHLIST_CONFIG_PATH: Path = _get_app_runtime_dir() / "watchlist_config.json"

STOCK_LIST_COLUMNS = ["代码", "名称", "搜索标签"]

SNAPSHOT_COLUMNS = [
    "代码",
    "名称",
    "最新价",
    "涨跌幅",
    "涨跌额",
    "成交额",
    "换手率",
    "市盈率",
]

STANDARD_COLUMNS = [
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "pct_chg",
    "turnover_pct",
]

# In-memory cooldown for Eastmoney push2 endpoints when transient TLS/rate-limit errors occur
_EM_COOLDOWN_SECONDS = 300.0
_em_cooldown_until: float = 0.0


def _is_em_available() -> bool:
    return time.monotonic() >= _em_cooldown_until


def _mark_em_cooldown() -> None:
    global _em_cooldown_until
    _em_cooldown_until = time.monotonic() + _EM_COOLDOWN_SECONDS


def _attach_streamlit_ctx(ctx: Any) -> None:
    """Attach Streamlit ScriptRunContext to a worker thread when available."""
    if ctx is None:
        return
    try:
        from streamlit.runtime.scriptrunner import add_script_run_ctx

        add_script_run_ctx(ctx=ctx)
    except Exception:
        try:
            from streamlit.runtime.scriptrunner_utils.script_run_context import add_script_run_ctx  # type: ignore

            add_script_run_ctx(ctx=ctx)
        except Exception:
            pass


def get_current_streamlit_ctx() -> Any:
    """Retrieve current Streamlit ScriptRunContext safely (None outside runtime)."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx()
    except Exception:
        try:
            from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx  # type: ignore

            return get_script_run_ctx()
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Minimal Watchlist JSON Persistence (codes only — zero market data stored)
# ---------------------------------------------------------------------------

def _clean_code_list(codes: Sequence[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in codes:
        try:
            code = normalize_a_share_code(str(item))
        except ValueError:
            continue
        if code not in seen:
            seen.add(code)
            cleaned.append(code)
    return cleaned


def save_watchlist(codes: Sequence[str]) -> list[str]:
    """Persist user watchlist stock codes to watchlist_config.json."""
    cleaned = _clean_code_list(codes)
    try:
        WATCHLIST_CONFIG_PATH.write_text(
            json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError:
        pass
    return cleaned


def load_watchlist() -> list[str]:
    """Load persisted watchlist codes from watchlist_config.json (auto-creates on first run)."""
    if WATCHLIST_CONFIG_PATH.exists():
        try:
            raw = json.loads(WATCHLIST_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return _clean_code_list(raw)
        except (OSError, ValueError, TypeError):
            pass

    defaults = list(DEFAULT_WATCHLIST_CODES)
    save_watchlist(defaults)
    return defaults


def normalize_a_share_code(symbol: str) -> str:
    """Validate and normalize user input into a 6-digit A-share stock code."""
    raw = (symbol or "").strip().upper()
    raw = re.sub(r"^(SH|SZ|BJ)", "", raw)
    raw = re.sub(r"\.(SH|SZ|BJ)$", "", raw)
    if not re.fullmatch(r"\d{6}", raw):
        raise ValueError("请输入有效的 6 位 A 股代码（如 600519、300750、600036）。")
    return raw


def to_market_prefixed_symbol(code: str) -> str:
    """Convert a 6-digit A-share code to lowercase exchange-prefixed format."""
    if code.startswith(("6", "900")):
        return f"sh{code}"
    if code.startswith(("0", "2", "3")):
        return f"sz{code}"
    if code.startswith(("4", "8", "92")):
        return f"bj{code}"
    return f"sh{code}" if code[0] >= "6" else f"sz{code}"


def _standardize_em_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize Eastmoney (stock_zh_a_hist / stock_zh_a_hist_em) output."""
    rename_map = {
        "日期": "date",
        "开盘": "open",
        "最高": "high",
        "最低": "low",
        "收盘": "close",
        "成交量": "volume",  # Eastmoney unit: lots (手)
        "成交额": "amount",
        "涨跌幅": "pct_chg",
        "换手率": "turnover_pct",
    }
    out = df.rename(columns=rename_map).copy()
    return _finalize_ohlcv_df(out)


def _standardize_tx_or_sina_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize AkShare Tencent / Sina daily history output to unified units."""
    out = df.copy()
    if "volume" in out.columns:
        # Tencent / Sina volume unit is shares (股); convert to lots (手) to match Eastmoney
        out["volume"] = pd.to_numeric(out["volume"], errors="coerce") / 100.0
    if "turnover" in out.columns:
        # Tencent / Sina turnover is a decimal ratio; convert to percentage (%)
        out["turnover_pct"] = pd.to_numeric(out["turnover"], errors="coerce") * 100.0
    else:
        out["turnover_pct"] = pd.NA
    if "amount" not in out.columns:
        out["amount"] = pd.NA
    out["pct_chg"] = pd.NA
    return _finalize_ohlcv_df(out)


def _finalize_ohlcv_df(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure consistent types, chronological sorting, and computed pct_chg."""
    if df is None or df.empty:
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    for col in STANDARD_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    out = df[STANDARD_COLUMNS].copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")

    numeric_cols = [c for c in STANDARD_COLUMNS if c != "date"]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = (
        out.dropna(subset=["date", "open", "high", "low", "close"])
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )

    if not out.empty:
        computed_pct = out["close"].pct_change() * 100.0
        out["pct_chg"] = out["pct_chg"].fillna(computed_pct)

    return out


def _get_eastmoney_hist_func() -> Callable[..., pd.DataFrame] | None:
    """Resolve ak.stock_zh_a_hist (or ak.stock_zh_a_hist_em in AkShare >= 1.20.46)."""
    for attr in ("stock_zh_a_hist", "stock_zh_a_hist_em"):
        try:
            fn = getattr(ak, attr)
            if callable(fn):
                return fn
        except AttributeError:
            continue
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_a_share_daily_cached(
    code: str,
    days: int,
    adjust: str,
) -> tuple[pd.DataFrame, str]:
    """Fetch A-share daily adjusted OHLCV data directly from AkShare online endpoints."""
    end_dt = datetime.date.today()
    start_dt = end_dt - datetime.timedelta(days=days)
    start_str = start_dt.strftime("%Y%m%d")
    end_str = end_dt.strftime("%Y%m%d")
    prefixed = to_market_prefixed_symbol(code)

    errors: list[str] = []

    # 1) Primary: akshare.stock_zh_a_hist (or stock_zh_a_hist_em in AkShare >= 1.20.46)
    em_func = _get_eastmoney_hist_func()
    if em_func is not None and _is_em_available():
        ak_cfg = None
        old_timeout = None
        try:
            from akshare.utils.context import config as ak_cfg  # type: ignore

            old_timeout = ak_cfg.timeout
            ak_cfg.timeout = 2.5
        except Exception:
            ak_cfg = None
        try:
            raw_em = em_func(
                symbol=code,
                period="daily",
                start_date=start_str,
                end_date=end_str,
                adjust=adjust,
            )
            df_em = _standardize_em_df(raw_em)
            if not df_em.empty:
                return df_em, "AkShare · 东方财富"
        except Exception as exc:
            _mark_em_cooldown()
            errors.append(f"东方财富接口异常: {type(exc).__name__}")
        finally:
            if ak_cfg is not None and old_timeout is not None:
                ak_cfg.timeout = old_timeout

    # 2) Official AkShare online fallback: Tencent Finance
    if hasattr(ak, "stock_zh_a_hist_tx"):
        try:
            raw_tx = ak.stock_zh_a_hist_tx(
                symbol=prefixed,
                start_date=start_str,
                end_date=end_str,
                adjust=adjust,
            )
            df_tx = _standardize_tx_or_sina_df(raw_tx)
            if not df_tx.empty:
                return df_tx, "AkShare · 腾讯证券"
        except Exception as exc:
            errors.append(f"腾讯证券接口异常: {type(exc).__name__}")

    # 3) Official AkShare online fallback: Sina Finance
    if hasattr(ak, "stock_zh_a_hist_sina"):
        try:
            raw_sina = ak.stock_zh_a_hist_sina(
                symbol=prefixed,
                period="daily",
                start_date=start_str,
                end_date=end_str,
                adjust=adjust,
            )
            df_sina = _standardize_tx_or_sina_df(raw_sina)
            if not df_sina.empty:
                return df_sina, "AkShare · 新浪财经"
        except Exception as exc:
            errors.append(f"新浪财经接口异常: {type(exc).__name__}")

    detail = "；".join(errors) if errors else "接口返回为空"
    raise RuntimeError(
        f"无法在线获取 A 股 {code} 的前复权日线数据（{detail}）。请检查股票代码是否正确或网络连接状态。"
    )


def fetch_stock_daily(
    symbol: str,
    days: int = 365,
    adjust: str = "qfq",
) -> pd.DataFrame:
    """Public entrypoint: fetch recent A-share daily qfq data for any 6-digit code.

    Data is fetched directly online via AkShare and cached in memory for 1 hour.
    """
    code = normalize_a_share_code(symbol)
    df, source = _fetch_a_share_daily_cached(code=code, days=days, adjust=adjust)
    result = df.copy()
    result.attrs["symbol"] = code
    result.attrs["source"] = source
    return result


def fetch_stocks_daily_concurrent(
    symbols: Sequence[str],
    days: int = 365,
    adjust: str = "qfq",
    max_workers: int = 5,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> tuple[dict[str, pd.DataFrame], list[tuple[str, str]]]:
    """Fetch multiple A-share daily histories concurrently via ThreadPoolExecutor."""
    codes = _clean_code_list(symbols)
    total = len(codes)
    if total == 0:
        return {}, []

    ctx = get_current_streamlit_ctx()

    def _worker(stock_code: str) -> tuple[str, pd.DataFrame | None, str | None]:
        _attach_streamlit_ctx(ctx)
        try:
            df = fetch_stock_daily(symbol=stock_code, days=days, adjust=adjust)
            return stock_code, df, None
        except Exception as exc:
            return stock_code, None, str(exc)

    frames: dict[str, pd.DataFrame] = {}
    failed: list[tuple[str, str]] = []
    done_count = 0

    worker_cnt = min(max(1, int(max_workers)), total)
    with ThreadPoolExecutor(max_workers=worker_cnt) as executor:
        futures = [executor.submit(_worker, c) for c in codes]
        for fut in as_completed(futures):
            c_code, df_res, err_msg = fut.result()
            done_count += 1
            if df_res is not None:
                frames[c_code] = df_res
            else:
                failed.append((c_code, err_msg or "未知异常"))
            if on_progress is not None:
                on_progress(done_count, total, c_code)

    # Preserve caller's original symbol ordering
    ordered_frames = {c: frames[c] for c in codes if c in frames}
    return ordered_frames, failed


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_stock_name_online_cached(code: str) -> str:
    """Best-effort online stock name lookup via AkShare (cached in memory)."""
    if code in KNOWN_STOCK_NAMES:
        return KNOWN_STOCK_NAMES[code]
    if hasattr(ak, "stock_individual_info_em") and _is_em_available():
        try:
            info_df = ak.stock_individual_info_em(symbol=code)
            if info_df is not None and not info_df.empty and {"item", "value"}.issubset(info_df.columns):
                matched = info_df.loc[info_df["item"] == "股票简称", "value"]
                if not matched.empty:
                    return str(matched.iloc[0]).strip()
        except Exception:
            _mark_em_cooldown()
            return ""
    return ""


def get_stock_short_name(symbol: str) -> str:
    """Return short Chinese stock name if known/resolvable, else the 6-digit code."""
    code = normalize_a_share_code(symbol)
    return _fetch_stock_name_online_cached(code) or code


def get_stock_display_name(symbol: str) -> str:
    """Return '名称 (代码)' if available, otherwise '代码'."""
    code = normalize_a_share_code(symbol)
    name = _fetch_stock_name_online_cached(code)
    return f"{name} ({code})" if name else code


# ---------------------------------------------------------------------------
# Online Full A-Share Market Snapshot (TTL 5 minutes, pure in-memory cache)
# ---------------------------------------------------------------------------

def _normalize_code_series(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.upper()
        .str.replace(r"^(SH|SZ|BJ)", "", regex=True)
        .str.replace(r"\.(SH|SZ|BJ)$", "", regex=True)
    )


def _finalize_snapshot_df(df: pd.DataFrame, source_label: str) -> pd.DataFrame:
    """Standardize full-market snapshot columns, numeric types, and search labels."""
    if df is None or df.empty:
        return pd.DataFrame(columns=[*SNAPSHOT_COLUMNS, "搜索标签"])

    out = df.copy()
    for col in SNAPSHOT_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA

    out = out[SNAPSHOT_COLUMNS].copy()
    out["代码"] = _normalize_code_series(out["代码"])
    # Strip internal spaces in exchange stock names (e.g. "五 粮 液" -> "五粮液") for smooth fuzzy search
    out["名称"] = out["名称"].astype(str).str.replace(r"\s+", "", regex=True)

    for col in ("最新价", "涨跌幅", "涨跌额", "成交额", "换手率", "市盈率"):
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = (
        out.loc[out["代码"].str.fullmatch(r"\d{6}")]
        .dropna(subset=["代码", "名称"])
        .drop_duplicates(subset=["代码"], keep="first")
        .sort_values(by="成交额", ascending=False, na_position="last")
        .reset_index(drop=True)
    )
    out["搜索标签"] = out["代码"] + " - " + out["名称"]
    out.attrs["source"] = source_label
    out.attrs["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return out


def _standardize_spot_em(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(columns={"市盈率-动态": "市盈率"}).copy()
    return _finalize_snapshot_df(out, "AkShare · 东方财富全市场快照")


def _standardize_spot_tx(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(
        columns={
            "code": "代码",
            "name": "名称",
            "zxj": "最新价",
            "zdf": "涨跌幅",
            "zd": "涨跌额",
            "turnover": "成交额",
            "hsl": "换手率",
            "pe_ttm": "市盈率",
        }
    ).copy()
    # Tencent spot API reports turnover in 10,000 CNY (万元); convert to CNY (元)
    if "成交额" in out.columns:
        out["成交额"] = pd.to_numeric(out["成交额"], errors="coerce") * 10000.0
    return _finalize_snapshot_df(out, "AkShare · 腾讯全市场快照")


def _standardize_spot_sina(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "换手率" not in out.columns:
        out["换手率"] = pd.NA
    if "市盈率" not in out.columns:
        out["市盈率"] = pd.NA
    return _finalize_snapshot_df(out, "AkShare · 新浪全市场快照")


def _fetch_spot_tx_concurrent() -> pd.DataFrame:
    """Fetch all A-share quotes via AkShare's Tencent endpoint using 8 parallel threads (~1.5s)."""
    from akshare.utils import http as ak_http

    url = "https://proxy.finance.qq.com/cgi/cgi-bin/rank/hs/getBoardRankList"
    page_size = 200
    base_params = {
        "_appver": "11.17.0",
        "board_code": "aStock",
        "sort_type": "price",
        "direct": "down",
        "count": str(page_size),
    }
    r0 = ak_http.get(url, params={**base_params, "offset": "0"}, timeout=5)
    j0 = r0.json()
    total = int(j0["data"]["total"])
    total_pages = math.ceil(total / page_size)
    rows: list[dict[str, Any]] = list(j0["data"]["rank_list"])

    def _fetch_page(page_idx: int) -> list[dict[str, Any]]:
        resp = ak_http.get(url, params={**base_params, "offset": str(page_idx * page_size)}, timeout=5)
        return list(resp.json()["data"]["rank_list"])

    if total_pages > 1:
        with ThreadPoolExecutor(max_workers=8) as executor:
            for page_rows in executor.map(_fetch_page, range(1, total_pages)):
                rows.extend(page_rows)

    return pd.DataFrame(rows).drop_duplicates(subset=["code"], ignore_index=True)


def _finalize_stock_list_df(df: pd.DataFrame, source_label: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=STOCK_LIST_COLUMNS)

    out = df.copy()
    rename_map = {"code": "代码", "name": "名称", "证券代码": "代码", "证券简称": "名称"}
    out = out.rename(columns=rename_map)
    if not {"代码", "名称"}.issubset(out.columns):
        return pd.DataFrame(columns=STOCK_LIST_COLUMNS)

    out = out[["代码", "名称"]].copy()
    out["代码"] = _normalize_code_series(out["代码"])
    out["名称"] = out["名称"].astype(str).str.replace(r"\s+", "", regex=True)
    out = (
        out.loc[out["代码"].str.fullmatch(r"\d{6}")]
        .dropna(subset=["代码", "名称"])
        .drop_duplicates(subset=["代码"], keep="first")
        .reset_index(drop=True)
    )
    out["搜索标签"] = out["代码"] + " - " + out["名称"]
    out.attrs["source"] = source_label
    return out


@st.cache_data(ttl=86400, show_spinner=False)
def get_stock_list() -> pd.DataFrame:
    """Fetch lightweight full A-share code & name index (cached 24h in memory).

    Prioritizes `akshare.stock_info_a_code_name()` for minimal overhead; falls back
    cleanly to the fast concurrent Tencent full-market index (~1.5s) if exchange
    endpoints time out. Returns columns: 代码, 名称, 搜索标签.
    """
    errors: list[str] = []

    # 1) Primary: lightweight akshare.stock_info_a_code_name() with short timeout
    if hasattr(ak, "stock_info_a_code_name"):
        ak_cfg = None
        old_timeout = None
        try:
            from akshare.utils.context import config as ak_cfg  # type: ignore

            old_timeout = ak_cfg.timeout
            ak_cfg.timeout = 2.5
        except Exception:
            ak_cfg = None
        try:
            raw_list = ak.stock_info_a_code_name()
            df_list = _finalize_stock_list_df(raw_list, "AkShare · 沪深京A股代码表")
            if not df_list.empty:
                return df_list
        except Exception as exc:
            errors.append(f"交易所代码表异常: {type(exc).__name__}")
        finally:
            if ak_cfg is not None and old_timeout is not None:
                ak_cfg.timeout = old_timeout

    # 2) Fast online fallback: concurrent Tencent A-share index (~1.5s for 5,500+ stocks)
    try:
        raw_tx = _fetch_spot_tx_concurrent()
        df_tx = _finalize_stock_list_df(raw_tx, "AkShare · 腾讯全A股索引")
        if not df_tx.empty:
            return df_tx
    except Exception as exc:
        errors.append(f"腾讯全A股索引异常: {type(exc).__name__}")

    # 3) Secondary fallback: standard AkShare stock_zh_a_spot_tx
    if hasattr(ak, "stock_zh_a_spot_tx"):
        try:
            raw_tx2 = ak.stock_zh_a_spot_tx()
            df_tx2 = _finalize_stock_list_df(raw_tx2, "AkShare · 腾讯全A股索引")
            if not df_tx2.empty:
                return df_tx2
        except Exception as exc:
            errors.append(f"腾讯备用索引异常: {type(exc).__name__}")

    detail = "；".join(errors) if errors else "接口返回为空"
    raise RuntimeError(f"无法在线获取全 A 股代码名称列表（{detail}）。")


@st.cache_data(ttl=300, show_spinner=False)
def get_market_snapshot() -> pd.DataFrame:
    """Fetch full A-share market snapshot online via AkShare with 5-minute memory cache.

    Prioritizes `akshare.stock_zh_a_spot_em()` and falls back cleanly to concurrent
    AkShare online spot sources when Eastmoney push2 experiences rate-limits or timeouts.
    Returns columns: 代码, 名称, 最新价, 涨跌幅, 涨跌额, 成交额, 换手率, 市盈率, 搜索标签.
    """
    errors: list[str] = []

    # 1) Primary: akshare.stock_zh_a_spot_em() with bounded fast timeout
    if hasattr(ak, "stock_zh_a_spot_em") and _is_em_available():
        ak_cfg = None
        old_timeout = None
        try:
            from akshare.utils.context import config as ak_cfg  # type: ignore

            old_timeout = ak_cfg.timeout
            ak_cfg.timeout = 2.5
        except Exception:
            ak_cfg = None

        try:
            raw_em = ak.stock_zh_a_spot_em()
            df_em = _standardize_spot_em(raw_em)
            if not df_em.empty:
                return df_em
        except Exception as exc:
            _mark_em_cooldown()
            errors.append(f"东方财富快照异常: {type(exc).__name__}")
        finally:
            if ak_cfg is not None and old_timeout is not None:
                ak_cfg.timeout = old_timeout

    # 2) Fast online fallback: concurrent Tencent full A-share spot (~1.5s for 5,500+ stocks)
    try:
        raw_tx = _fetch_spot_tx_concurrent()
        df_tx = _standardize_spot_tx(raw_tx)
        if not df_tx.empty:
            return df_tx
    except Exception as exc:
        errors.append(f"腾讯并发快照异常: {type(exc).__name__}")

    # 3) Standard AkShare fallback: stock_zh_a_spot_tx / stock_zh_a_spot_sina
    if hasattr(ak, "stock_zh_a_spot_tx"):
        try:
            raw_tx2 = ak.stock_zh_a_spot_tx()
            df_tx2 = _standardize_spot_tx(raw_tx2)
            if not df_tx2.empty:
                return df_tx2
        except Exception as exc:
            errors.append(f"腾讯快照异常: {type(exc).__name__}")

    if hasattr(ak, "stock_zh_a_spot_sina"):
        try:
            raw_sina = ak.stock_zh_a_spot_sina()
            df_sina = _standardize_spot_sina(raw_sina)
            if not df_sina.empty:
                return df_sina
        except Exception as exc:
            errors.append(f"新浪快照异常: {type(exc).__name__}")

    detail = "；".join(errors) if errors else "接口返回为空"
    raise RuntimeError(f"无法在线拉取全 A 股行情快照（{detail}），请检查网络后点击刷新重试。")


# ---------------------------------------------------------------------------
# Online SSE ETF Option Chain Loader (510050 上证50ETF / 510300 沪深300ETF)
# ---------------------------------------------------------------------------

ETF_OPTION_UNDERLYINGS: dict[str, dict[str, str]] = {
    "510050": {
        "name": "上证50ETF",
        "sina_symbol": "50ETF",
        "spot_symbol": "sh510050",
    },
    "510300": {
        "name": "沪深300ETF",
        "sina_symbol": "300ETF",
        "spot_symbol": "sh510300",
    },
}


def _safe_float(val: Any) -> float:
    try:
        num = float(str(val).strip())
        return num if pd.notna(num) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _kv_df_to_dict(df: pd.DataFrame) -> dict[str, str]:
    if df is None or df.empty or df.shape[1] < 2:
        return {}
    return {str(k).strip(): str(v).strip() for k, v in zip(df.iloc[:, 0], df.iloc[:, 1])}


def _fetch_single_option_quote(contract_code: str, option_type: str) -> dict[str, Any] | None:
    """Fetch one SSE ETF option contract quote via AkShare Sina realtime endpoint."""
    try:
        rt_df = ak.option_sse_realtime_sina(symbol=contract_code)
        kv = _kv_df_to_dict(rt_df)
        if not kv:
            return None

        strike = _safe_float(kv.get("行权价"))
        if not (pd.notna(strike) and strike > 0):
            return None

        bid = _safe_float(kv.get("买价"))
        ask = _safe_float(kv.get("卖价"))
        last_price = _safe_float(kv.get("最新价"))
        prev_close = _safe_float(kv.get("昨收价"))
        volume = _safe_float(kv.get("成交量"))
        open_interest = _safe_float(kv.get("持仓量"))
        contract_name = kv.get("期权合约简称", contract_code)
        quote_time = kv.get("行情时间", "")

        if pd.notna(bid) and pd.notna(ask) and bid > 0 and ask >= bid:
            mid_price = 0.5 * (bid + ask)
        elif pd.notna(last_price) and last_price > 0:
            mid_price = last_price
        else:
            mid_price = prev_close

        is_adjusted = bool(re.search(r"[A-Z]$", contract_name.strip().upper()))

        return {
            "contract_code": contract_code,
            "contract_name": contract_name,
            "option_type": option_type,
            "strike": strike,
            "bid": bid,
            "ask": ask,
            "last_price": last_price,
            "mid_price": mid_price,
            "volume": 0.0 if pd.isna(volume) else volume,
            "open_interest": 0.0 if pd.isna(open_interest) else open_interest,
            "is_adjusted": is_adjusted,
            "quote_time": quote_time,
        }
    except Exception:
        return None


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_etf_option_expiries(underlying_code: str = "510050") -> list[str]:
    """Fetch currently listed SSE option expiry months (YYYYMM) online via AkShare."""
    if underlying_code not in ETF_OPTION_UNDERLYINGS:
        raise ValueError("目前支持上证50ETF (510050) 或沪深300ETF (510300) 期权链。")
    sina_symbol = ETF_OPTION_UNDERLYINGS[underlying_code]["sina_symbol"]
    months_df = ak.option_sse_list_sina(symbol=sina_symbol, exchange="null")
    if isinstance(months_df, pd.DataFrame):
        months = [str(x).strip() for x in months_df.iloc[:, 0].dropna().tolist() if str(x).strip()]
    else:
        months = [str(x).strip() for x in list(months_df) if str(x).strip()]
    if not months:
        raise RuntimeError(f"未能在线获取 {underlying_code} 期权合约到期月份列表。")
    return months


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_etf_option_chain(
    underlying_code: str = "510050",
    expiry_month: str | None = None,
) -> dict[str, Any]:
    """Fetch live SSE 50ETF / 300ETF option chain directly online via AkShare (TTL 30m)."""
    if underlying_code not in ETF_OPTION_UNDERLYINGS:
        raise ValueError("目前支持上证50ETF (510050) 或沪深300ETF (510300) 期权链。")

    cfg = ETF_OPTION_UNDERLYINGS[underlying_code]
    available_months = fetch_etf_option_expiries(underlying_code)
    target_month = expiry_month if expiry_month in available_months else available_months[0]

    # Expiry date & remaining calendar days
    exp_raw = ak.option_sse_expire_day_sina(
        trade_date=target_month,
        symbol=cfg["sina_symbol"],
        exchange="null",
    )
    if isinstance(exp_raw, pd.DataFrame) and not exp_raw.empty:
        expiry_date_str = str(exp_raw.iloc[0]["到期日"])
        days_to_expiry = int(_safe_float(exp_raw.iloc[0]["剩余天数"]))
    elif isinstance(exp_raw, (tuple, list)) and len(exp_raw) >= 2:
        expiry_date_str = str(exp_raw[0])
        days_to_expiry = int(_safe_float(exp_raw[1]))
    else:
        raise RuntimeError(f"无法解析 {underlying_code} ({target_month}) 到期日信息。")

    # Underlying ETF realtime spot quote
    spot_df = ak.option_sse_underlying_realtime_sina(symbol=cfg["spot_symbol"])
    spot_kv = _kv_df_to_dict(spot_df)
    spot_price = _safe_float(spot_kv.get("最近成交价"))
    prev_close = _safe_float(spot_kv.get("昨日收盘价"))
    if pd.isna(spot_price) or spot_price <= 0:
        spot_price = prev_close
    if pd.isna(spot_price) or spot_price <= 0:
        raise RuntimeError(f"无法获取标的 {cfg['name']} ({underlying_code}) 实时现价。")

    spot_pct_chg = (
        (spot_price - prev_close) / prev_close * 100.0
        if pd.notna(prev_close) and prev_close > 0
        else float("nan")
    )

    # Fetch call & put contract lists for target expiry month
    calls_df = ak.option_sse_codes_sina(
        symbol="看涨期权",
        trade_date=target_month,
        underlying=underlying_code,
    )
    puts_df = ak.option_sse_codes_sina(
        symbol="看跌期权",
        trade_date=target_month,
        underlying=underlying_code,
    )

    tasks: list[tuple[str, str]] = []
    if calls_df is not None and not calls_df.empty:
        col_name = "期权代码" if "期权代码" in calls_df.columns else calls_df.columns[-1]
        tasks.extend((str(c).strip(), "call") for c in calls_df[col_name].dropna().tolist())
    if puts_df is not None and not puts_df.empty:
        col_name = "期权代码" if "期权代码" in puts_df.columns else puts_df.columns[-1]
        tasks.extend((str(c).strip(), "put") for c in puts_df[col_name].dropna().tolist())

    if not tasks:
        raise RuntimeError(f"未查询到 {cfg['name']} {target_month} 期权合约列表。")

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(_fetch_single_option_quote, c_code, opt_t) for c_code, opt_t in tasks]
        for fut in futures:
            rec = fut.result()
            if rec is not None:
                rows.append(rec)

    if not rows:
        raise RuntimeError(f"无法在线拉取 {cfg['name']} ({target_month}) 期权链行情，请稍后重试。")

    chain_df = (
        pd.DataFrame(rows)
        .sort_values(["strike", "option_type", "is_adjusted"])
        .reset_index(drop=True)
    )

    return {
        "underlying_code": underlying_code,
        "underlying_name": cfg["name"],
        "spot_price": float(spot_price),
        "spot_prev_close": float(prev_close) if pd.notna(prev_close) else float("nan"),
        "spot_pct_chg": float(spot_pct_chg) if pd.notna(spot_pct_chg) else float("nan"),
        "expiry_month": target_month,
        "expiry_date": expiry_date_str,
        "days_to_expiry": max(days_to_expiry, 1),
        "available_months": available_months,
        "chain_df": chain_df,
        "source": "AkShare · 新浪上交所期权",
    }
