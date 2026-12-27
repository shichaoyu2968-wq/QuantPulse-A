"""Online A-share market data loader powered by AkShare (in-memory cached only)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout, as_completed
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
import requests
from requests.adapters import HTTPAdapter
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
    "市净率",
    "量比",
    "振幅",
    "5日涨跌幅",
    "10日涨跌幅",
    "20日涨跌幅",
    "60日涨跌幅",
    "年初至今涨跌幅",
    "总市值",
]

# 30 standardized major A-share industries (aligned with Shenwan Level-1 system)
STANDARD_INDUSTRIES_30: list[str] = [
    "电子",
    "半导体与通信",
    "计算机",
    "电力设备与新能源",
    "医药生物",
    "食品饮料",
    "银行",
    "非银金融",
    "汽车",
    "机械设备",
    "基础化工",
    "有色金属",
    "公用事业",
    "交通运输",
    "国防军工",
    "传媒",
    "建筑装饰",
    "房地产",
    "家用电器",
    "煤炭",
    "石油石化",
    "钢铁",
    "农林牧渔",
    "商贸零售",
    "社会服务",
    "轻工制造",
    "纺织服饰",
    "建筑材料",
    "环保",
    "综合",
]

# Comprehensive mapping dictionary merging Eastmoney & Shenwan sub-industries into 30 major sectors
INDUSTRY_MERGE_MAP: dict[str, str] = {
    # --- 1. 电子 ---
    "电子": "电子",
    "消费电子": "电子",
    "光学光电子": "电子",
    "电子元件": "电子",
    "电子化学品": "电子",
    "其他电子": "电子",
    "元件": "电子",
    # --- 2. 半导体与通信 ---
    "半导体与通信": "半导体与通信",
    "半导体": "半导体与通信",
    "通信": "半导体与通信",
    "通信设备": "半导体与通信",
    "通信服务": "半导体与通信",
    # --- 3. 计算机 ---
    "计算机": "计算机",
    "计算机设备": "计算机",
    "软件开发": "计算机",
    "互联网服务": "计算机",
    "IT服务": "计算机",
    # --- 4. 电力设备与新能源 ---
    "电力设备与新能源": "电力设备与新能源",
    "电力设备": "电力设备与新能源",
    "电池": "电力设备与新能源",
    "光伏设备": "电力设备与新能源",
    "风电设备": "电力设备与新能源",
    "电网设备": "电力设备与新能源",
    "电源设备": "电力设备与新能源",
    "电机": "电力设备与新能源",
    "其他电源设备": "电力设备与新能源",
    # --- 5. 医药生物 ---
    "医药生物": "医药生物",
    "化学制药": "医药生物",
    "中药": "医药生物",
    "生物制品": "医药生物",
    "医疗器械": "医药生物",
    "医疗服务": "医药生物",
    "医药商业": "医药生物",
    # --- 6. 食品饮料 ---
    "食品饮料": "食品饮料",
    "酿酒行业": "食品饮料",
    "白酒": "食品饮料",
    "饮料乳品": "食品饮料",
    "食品加工": "食品饮料",
    "调味发酵品": "食品饮料",
    "休闲食品": "食品饮料",
    # --- 7. 银行 ---
    "银行": "银行",
    # --- 8. 非银金融 ---
    "非银金融": "非银金融",
    "证券": "非银金融",
    "保险": "非银金融",
    "多元金融": "非银金融",
    # --- 9. 汽车 ---
    "汽车": "汽车",
    "汽车整车": "汽车",
    "汽车零部件": "汽车",
    "汽车服务": "汽车",
    "摩托车及其他": "汽车",
    # --- 10. 机械设备 ---
    "机械设备": "机械设备",
    "通用设备": "机械设备",
    "专用设备": "机械设备",
    "工程机械": "机械设备",
    "仪器仪表": "机械设备",
    "自动化设备": "机械设备",
    "轨交设备": "机械设备",
    "交运设备": "机械设备",
    # --- 11. 基础化工 ---
    "基础化工": "基础化工",
    "化学原料": "基础化工",
    "化学制品": "基础化工",
    "化学纤维": "基础化工",
    "塑料制品": "基础化工",
    "橡胶制品": "基础化工",
    "化肥行业": "基础化工",
    "农化制品": "基础化工",
    "农药兽药": "基础化工",
    "非金属材料": "基础化工",
    # --- 12. 有色金属 ---
    "有色金属": "有色金属",
    "贵金属": "有色金属",
    "小金属": "有色金属",
    "工业金属": "有色金属",
    "能源金属": "有色金属",
    "金属新材料": "有色金属",
    # --- 13. 公用事业 ---
    "公用事业": "公用事业",
    "电力行业": "公用事业",
    "电力": "公用事业",
    "燃气": "公用事业",
    # --- 14. 交通运输 ---
    "交通运输": "交通运输",
    "航运港口": "交通运输",
    "航空机场": "交通运输",
    "物流行业": "交通运输",
    "物流": "交通运输",
    "铁路公路": "交通运输",
    "铁路运输": "交通运输",
    "公路铁路运输": "交通运输",
    # --- 15. 国防军工 ---
    "国防军工": "国防军工",
    "航天航空": "国防军工",
    "航空装备": "国防军工",
    "航天装备": "国防军工",
    "航海装备": "国防军工",
    "船舶制造": "国防军工",
    "地面兵装": "国防军工",
    "军工电子": "国防军工",
    # --- 16. 传媒 ---
    "传媒": "传媒",
    "文化传媒": "传媒",
    "游戏": "传媒",
    "影视院线": "传媒",
    "广告营销": "传媒",
    "出版": "传媒",
    "电视广播": "传媒",
    "数字媒体": "传媒",
    # --- 17. 建筑装饰 ---
    "建筑装饰": "建筑装饰",
    "工程建设": "建筑装饰",
    "工程咨询服务": "建筑装饰",
    "装修装饰": "建筑装饰",
    "专业工程": "建筑装饰",
    "基础建设": "建筑装饰",
    "房屋建设": "建筑装饰",
    # --- 18. 房地产 ---
    "房地产": "房地产",
    "房地产开发": "房地产",
    "房地产服务": "房地产",
    # --- 19. 家用电器 ---
    "家用电器": "家用电器",
    "家电行业": "家用电器",
    "白色家电": "家用电器",
    "黑色家电": "家用电器",
    "小家电": "家用电器",
    "厨卫电器": "家用电器",
    "照明设备": "家用电器",
    "家电零部件": "家用电器",
    # --- 20. 煤炭 ---
    "煤炭": "煤炭",
    "煤炭行业": "煤炭",
    "煤炭开采": "煤炭",
    "焦炭": "煤炭",
    # --- 21. 石油石化 ---
    "石油石化": "石油石化",
    "石油行业": "石油石化",
    "采掘行业": "石油石化",
    "油服工程": "石油石化",
    "油气开采": "石油石化",
    "炼化及贸易": "石油石化",
    # --- 22. 钢铁 ---
    "钢铁": "钢铁",
    "钢铁行业": "钢铁",
    "普钢": "钢铁",
    "特钢": "钢铁",
    "冶钢原料": "钢铁",
    # --- 23. 农林牧渔 ---
    "农林牧渔": "农林牧渔",
    "农牧饲渔": "农林牧渔",
    "种植业": "农林牧渔",
    "种植业与林业": "农林牧渔",
    "养殖业": "农林牧渔",
    "饲料": "农林牧渔",
    "农产品加工": "农林牧渔",
    "渔业": "农林牧渔",
    "动物保健": "农林牧渔",
    # --- 24. 商贸零售 ---
    "商贸零售": "商贸零售",
    "商业百货": "商贸零售",
    "一般零售": "商贸零售",
    "贸易行业": "商贸零售",
    "贸易": "商贸零售",
    "互联网电商": "商贸零售",
    "旅游零售": "商贸零售",
    # --- 25. 社会服务 ---
    "社会服务": "社会服务",
    "美容护理": "社会服务",
    "旅游酒店": "社会服务",
    "旅游及景区": "社会服务",
    "酒店餐饮": "社会服务",
    "教育": "社会服务",
    "专业服务": "社会服务",
    "体育": "社会服务",
    # --- 26. 轻工制造 ---
    "轻工制造": "轻工制造",
    "造纸印刷": "轻工制造",
    "造纸": "轻工制造",
    "包装印刷": "轻工制造",
    "包装材料": "轻工制造",
    "家居用品": "轻工制造",
    "家用轻工": "轻工制造",
    "文娱用品": "轻工制造",
    "珠宝首饰": "轻工制造",
    # --- 27. 纺织服饰 ---
    "纺织服饰": "纺织服饰",
    "纺织服装": "纺织服饰",
    "服装家纺": "纺织服饰",
    "纺织制造": "纺织服饰",
    "饰品": "纺织服饰",
    # --- 28. 建筑材料 ---
    "建筑材料": "建筑材料",
    "水泥建材": "建筑材料",
    "水泥": "建筑材料",
    "玻璃玻纤": "建筑材料",
    "装修建材": "建筑材料",
    # --- 29. 环保 ---
    "环保": "环保",
    "环保行业": "环保",
    "环境治理": "环保",
    "环保设备": "环保",
    # --- 30. 综合 ---
    "综合": "综合",
    "综合行业": "综合",
}

_STANDARD_INDUSTRY_SET: frozenset[str] = frozenset(STANDARD_INDUSTRIES_30)

# Shenwan 2021 Level-1 (31 codes) + Level-2 Semiconductor (801081) for high-availability fallback
_SHENWAN_BOARD_CATALOG: list[tuple[str, str]] = [
    ("801081", "半导体"),  # Priority override before 801080 电子 -> splits cleanly into 半导体与通信 vs 电子
    ("801010", "农林牧渔"),
    ("801030", "基础化工"),
    ("801040", "钢铁"),
    ("801050", "有色金属"),
    ("801080", "电子"),
    ("801880", "汽车"),
    ("801110", "家用电器"),
    ("801120", "食品饮料"),
    ("801130", "纺织服饰"),
    ("801140", "轻工制造"),
    ("801150", "医药生物"),
    ("801160", "公用事业"),
    ("801170", "交通运输"),
    ("801180", "房地产"),
    ("801200", "商贸零售"),
    ("801210", "社会服务"),
    ("801780", "银行"),
    ("801790", "非银金融"),
    ("801230", "综合"),
    ("801710", "建筑材料"),
    ("801720", "建筑装饰"),
    ("801730", "电力设备"),
    ("801890", "机械设备"),
    ("801740", "国防军工"),
    ("801750", "计算机"),
    ("801760", "传媒"),
    ("801770", "通信"),
    ("801950", "煤炭"),
    ("801960", "石油石化"),
    ("801970", "环保"),
    ("801980", "美容护理"),
]

_INDUSTRY_KEYWORD_RULES: list[tuple[tuple[str, ...], str]] = [
    (("半导体", "芯片", "集成电路", "通信", "电信", "光模块"), "半导体与通信"),
    (("电子", "光学", "光电", "面板", "消费电子", "元件"), "电子"),
    (("计算机", "软件", "互联网", "信息服务", "数据"), "计算机"),
    (("光伏", "风电", "电池", "储能", "电网", "电源", "电机", "电力设备", "新能源"), "电力设备与新能源"),
    (("医药", "制药", "中药", "生物", "医疗", "医院", "诊断"), "医药生物"),
    (("食品", "饮料", "白酒", "酿酒", "乳品", "调味"), "食品饮料"),
    (("银行",), "银行"),
    (("证券", "保险", "信托", "期货", "金融"), "非银金融"),
    (("汽车", "整车", "汽配", "摩托"), "汽车"),
    (("机械", "设备", "仪器", "仪表", "机器人", "自动化", "轨交"), "机械设备"),
    (("化工", "化学", "塑料", "橡胶", "化肥", "农药", "化纤", "非金属"), "基础化工"),
    (("有色", "金属", "黄金", "贵金属", "锂", "稀土", "铜", "铝"), "有色金属"),
    (("电力", "水务", "燃气", "供热", "公用"), "公用事业"),
    (("航运", "港口", "航空", "机场", "物流", "快递", "铁路", "公路", "高速", "交通"), "交通运输"),
    (("军工", "航天", "船舶", "兵装", "国防"), "国防军工"),
    (("传媒", "游戏", "影视", "出版", "广告", "广电", "院线"), "传媒"),
    (("建筑", "工程", "装饰", "基建", "园林"), "建筑装饰"),
    (("地产", "物业", "园区"), "房地产"),
    (("家电", "电器", "照明", "厨卫"), "家用电器"),
    (("煤炭", "焦炭", "煤化工"), "煤炭"),
    (("石油", "石化", "油气", "油服", "采掘", "炼化"), "石油石化"),
    (("钢铁", "特钢", "普钢", "冶金"), "钢铁"),
    (("农", "林", "牧", "渔", "养殖", "种植", "饲料", "种业"), "农林牧渔"),
    (("商贸", "零售", "百货", "超市", "贸易", "电商"), "商贸零售"),
    (("旅游", "酒店", "餐饮", "教育", "美容", "护理", "体育", "服务"), "社会服务"),
    (("轻工", "造纸", "印刷", "包装", "家居", "家具", "文娱", "珠宝"), "轻工制造"),
    (("纺织", "服装", "服饰", "家纺", "鞋", "饰品"), "纺织服饰"),
    (("建材", "水泥", "玻璃", "玻纤", "管材", "耐火"), "建筑材料"),
    (("环保", "环境", "固废", "污水"), "环保"),
]


def map_sub_industry_to_major(raw_name: str) -> str:
    """Map any Eastmoney / Shenwan sub-industry name to one of the 30 standard major industries."""
    cleaned = re.sub(r"[ⅠⅡⅢⅣ]+$", "", str(raw_name or "").strip())
    if not cleaned:
        return "综合"
    if cleaned in INDUSTRY_MERGE_MAP:
        return INDUSTRY_MERGE_MAP[cleaned]
    if cleaned in _STANDARD_INDUSTRY_SET:
        return cleaned
    for keywords, target in _INDUSTRY_KEYWORD_RULES:
        if any(kw in cleaned for kw in keywords):
            return target
    return "综合"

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
            raw_em = _run_with_bounded_timeout(
                lambda: em_func(
                    symbol=code,
                    period="daily",
                    start_date=start_str,
                    end_date=end_str,
                    adjust=adjust,
                ),
                timeout_sec=3.5,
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


def create_fast_http_session(pool_size: int = 16) -> requests.Session:
    """Create a pooled HTTP Keep-Alive session to avoid repeated TLS handshakes in batch scans."""
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            )
        }
    )
    return session


_KLINE_SOURCE_LABELS: dict[str, str] = {
    "tencent": "腾讯急速K线",
    "eastmoney": "东方财富K线",
    "sina": "新浪财经K线",
}


def _fetch_kline_tx_session(
    code: str,
    session: requests.Session,
    bars: int = 95,
    adjust: str = "qfq",
    timeout: float = 3.5,
) -> pd.DataFrame:
    prefixed = to_market_prefixed_symbol(code)
    adj_flag = adjust if adjust in ("qfq", "hfq") else ""
    url = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
    resp = session.get(
        url,
        params={"param": f"{prefixed},day,,,{int(bars)},{adj_flag}", "type": "rtjson"},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    stock_node = (payload.get("data") or {}).get(prefixed) or {}
    raw_bars = stock_node.get(f"{adj_flag}day") or stock_node.get("day") or []
    if not raw_bars:
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    trimmed = [bar[:6] for bar in raw_bars if isinstance(bar, (list, tuple)) and len(bar) >= 6]
    if not trimmed:
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    raw_df = pd.DataFrame(trimmed, columns=["date", "open", "close", "high", "low", "volume"])
    raw_df["amount"] = pd.NA
    raw_df["pct_chg"] = pd.NA
    raw_df["turnover_pct"] = pd.NA
    out = _finalize_ohlcv_df(raw_df)
    out.attrs["symbol"] = code
    out.attrs["source"] = "AkShare · 腾讯急速K线"
    return out


def _fetch_kline_em_session(
    code: str,
    session: requests.Session,
    bars: int = 95,
    adjust: str = "qfq",
    timeout: float = 3.5,
) -> pd.DataFrame:
    secid = f"1.{code}" if code.startswith(("6", "900")) else f"0.{code}"
    fqt = "1" if adjust == "qfq" else ("2" if adjust == "hfq" else "0")
    url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    resp = session.get(
        url,
        params={
            "secid": secid,
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56",
            "klt": "101",
            "fqt": fqt,
            "end": "20500101",
            "lmt": str(int(bars)),
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    klines = ((payload.get("data") or {}).get("klines")) or []
    if not klines:
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    rows = [line.split(",")[:6] for line in klines if isinstance(line, str) and line.count(",") >= 5]
    if not rows:
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    raw_df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume"])
    raw_df["amount"] = pd.NA
    raw_df["pct_chg"] = pd.NA
    raw_df["turnover_pct"] = pd.NA
    out = _finalize_ohlcv_df(raw_df)
    out.attrs["symbol"] = code
    out.attrs["source"] = "AkShare · 东方财富K线"
    return out


def _fetch_kline_sina_session(
    code: str,
    session: requests.Session,
    bars: int = 95,
    timeout: float = 3.5,
) -> pd.DataFrame:
    prefixed = to_market_prefixed_symbol(code)
    url = "https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData"
    resp = session.get(
        url,
        params={"symbol": prefixed, "scale": "240", "ma": "no", "datalen": str(int(bars))},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, list) or not payload:
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    raw_df = pd.DataFrame(payload).rename(columns={"day": "date"})
    if "volume" in raw_df.columns:
        # Sina volume unit is shares (股); convert to lots (手)
        raw_df["volume"] = pd.to_numeric(raw_df["volume"], errors="coerce") / 100.0
    raw_df["amount"] = pd.NA
    raw_df["pct_chg"] = pd.NA
    raw_df["turnover_pct"] = pd.NA
    out = _finalize_ohlcv_df(raw_df)
    out.attrs["symbol"] = code
    out.attrs["source"] = "AkShare · 新浪财经K线"
    return out


def probe_fast_kline_sources(
    session: requests.Session,
    probe_code: str = "600519",
    timeout: float = 2.8,
) -> tuple[list[str], dict[str, str]]:
    """Concurrently probe Tencent, Eastmoney, and Sina K-line endpoints; return fastest healthy order."""
    probes = [
        ("tencent", lambda: _fetch_kline_tx_session(probe_code, session, bars=5, timeout=timeout)),
        ("eastmoney", lambda: _fetch_kline_em_session(probe_code, session, bars=5, timeout=timeout)),
        ("sina", lambda: _fetch_kline_sina_session(probe_code, session, bars=5, timeout=timeout)),
    ]
    timings: list[tuple[float, str]] = []
    status_map: dict[str, str] = {}

    def _run_probe(name: str, fn: Callable[[], pd.DataFrame]) -> tuple[str, bool, float, str]:
        t0 = time.monotonic()
        try:
            df = fn()
            dt = time.monotonic() - t0
            if df is not None and not df.empty:
                return name, True, dt, f"OK ({dt * 1000:.0f}ms)"
            return name, False, dt, "返回为空"
        except Exception as exc:
            dt = time.monotonic() - t0
            return name, False, dt, f"{type(exc).__name__}"

    executor = ThreadPoolExecutor(max_workers=3)
    try:
        futures = [executor.submit(_run_probe, name, fn) for name, fn in probes]
        probe_deadline = time.monotonic() + float(timeout)
        for fut in as_completed(futures, timeout=float(timeout)):
            name, ok, dt, msg = fut.result()
            status_map[name] = msg
            if ok:
                timings.append((dt, name))
                # Once we already have a healthy fast source, cap remaining wait to 0.7s
                if len(timings) >= 2 or (time.monotonic() + 0.7 > probe_deadline):
                    break
                probe_deadline = min(probe_deadline, time.monotonic() + 0.7)
            if time.monotonic() >= probe_deadline:
                break
    except FutureTimeout:
        pass
    finally:
        executor.shutdown(wait=False)

    timings.sort(key=lambda x: x[0])
    ordered = [name for _, name in timings]
    for name, _ in probes:
        status_map.setdefault(name, "Timeout")
    return ordered, status_map


def fetch_stock_kline_fast_session(
    symbol: str,
    session: requests.Session,
    bars: int = 95,
    adjust: str = "qfq",
    timeout: float = 3.5,
    sources: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Multi-source pooled Keep-Alive online daily K-line fetcher with automatic failover.

    Tries `sources` (default: tencent -> eastmoney -> sina) in order until a valid non-empty
    OHLCV DataFrame is returned. Works seamlessly across both residential PCs and cloud containers.
    """
    code = normalize_a_share_code(symbol)
    source_order = list(sources) if sources else ["tencent", "eastmoney", "sina"]
    last_exc: Exception | None = None

    for src in source_order:
        try:
            if src == "tencent":
                df = _fetch_kline_tx_session(code, session, bars=bars, adjust=adjust, timeout=timeout)
            elif src == "eastmoney":
                df = _fetch_kline_em_session(code, session, bars=bars, adjust=adjust, timeout=timeout)
            elif src == "sina":
                df = _fetch_kline_sina_session(code, session, bars=bars, timeout=timeout)
            else:
                continue
            if df is not None and not df.empty:
                df.attrs["fast_source_key"] = src
                return df
        except Exception as exc:
            last_exc = exc
            continue

    if last_exc is not None:
        raise last_exc
    return pd.DataFrame(columns=STANDARD_COLUMNS)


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

    for col in (
        "最新价",
        "涨跌幅",
        "涨跌额",
        "成交额",
        "换手率",
        "市盈率",
        "市净率",
        "量比",
        "振幅",
        "5日涨跌幅",
        "10日涨跌幅",
        "20日涨跌幅",
        "60日涨跌幅",
        "年初至今涨跌幅",
        "总市值",
    ):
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
            "pn": "市净率",
            "lb": "量比",
            "zf": "振幅",
            "zdf_d5": "5日涨跌幅",
            "zdf_d10": "10日涨跌幅",
            "zdf_d20": "20日涨跌幅",
            "zdf_d60": "60日涨跌幅",
            "zdf_y": "年初至今涨跌幅",
            "zsz": "总市值",
        }
    ).copy()
    # Tencent spot API reports turnover in 10,000 CNY (万元) and total market cap in 100M CNY (亿元);
    # normalize both to CNY (元) to align strictly with Eastmoney stock_zh_a_spot_em units.
    if "成交额" in out.columns:
        out["成交额"] = pd.to_numeric(out["成交额"], errors="coerce") * 10000.0
    if "总市值" in out.columns:
        out["总市值"] = pd.to_numeric(out["总市值"], errors="coerce") * 1e8
    return _finalize_snapshot_df(out, "AkShare · 腾讯全市场快照")


def _standardize_spot_sina(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "换手率" not in out.columns:
        out["换手率"] = pd.NA
    if "市盈率" not in out.columns:
        out["市盈率"] = pd.NA
    return _finalize_snapshot_df(out, "AkShare · 新浪全市场快照")


def _fetch_spot_tx_concurrent() -> pd.DataFrame:
    """Fetch all A-share quotes via Tencent endpoint using pooled Keep-Alive HTTP (~1.0s)."""
    url = "https://proxy.finance.qq.com/cgi/cgi-bin/rank/hs/getBoardRankList"
    page_size = 200
    base_params = {
        "_appver": "11.17.0",
        "board_code": "aStock",
        "sort_type": "price",
        "direct": "down",
        "count": str(page_size),
    }
    session = create_fast_http_session(pool_size=12)
    try:
        r0 = session.get(url, params={**base_params, "offset": "0"}, timeout=4.0)
        j0 = r0.json()
        total = int(j0["data"]["total"])
        total_pages = math.ceil(total / page_size)
        rows: list[dict[str, Any]] = list(j0["data"]["rank_list"])

        def _fetch_page(page_idx: int) -> list[dict[str, Any]]:
            resp = session.get(url, params={**base_params, "offset": str(page_idx * page_size)}, timeout=4.0)
            return list(resp.json()["data"]["rank_list"])

        if total_pages > 1:
            with ThreadPoolExecutor(max_workers=10) as executor:
                for page_rows in executor.map(_fetch_page, range(1, total_pages)):
                    rows.extend(page_rows)
    finally:
        session.close()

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


def _run_with_bounded_timeout(fn: Callable[[], Any], timeout_sec: float) -> Any:
    """Execute a blocking network probe with a hard wall-clock ceiling so slow TLS retries never stall UI."""
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=timeout_sec)
    finally:
        executor.shutdown(wait=False)


@st.cache_data(ttl=300, show_spinner=False)
def get_market_snapshot() -> pd.DataFrame:
    """Fetch full A-share market snapshot online with 5-minute memory cache (~1.0s).

    Prioritizes pooled Keep-Alive Tencent full A-share rank API (single-second load for 5,585+
    stocks including 5D/10D/20D/60D/YTD returns, volume ratio, PB, and total market cap without
    spawning zombie Eastmoney pagination threads on cloud containers), with seamless fallback to
    `akshare.stock_zh_a_spot_em()`, `stock_zh_a_spot_tx()`, and `stock_zh_a_spot_sina()`.
    """
    errors: list[str] = []

    # 1) Primary fast & cloud-safe: pooled Keep-Alive Tencent full A-share spot (~1.0s for 5,585+ stocks)
    try:
        raw_tx = _fetch_spot_tx_concurrent()
        df_tx = _standardize_spot_tx(raw_tx)
        if not df_tx.empty:
            return df_tx
    except Exception as exc:
        errors.append(f"腾讯并发快照异常: {type(exc).__name__}")

    # 2) Online fallback: akshare.stock_zh_a_spot_em() with hard 6s timeout ceiling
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
            raw_em = _run_with_bounded_timeout(ak.stock_zh_a_spot_em, timeout_sec=6.0)
            df_em = _standardize_spot_em(raw_em)
            if not df_em.empty:
                return df_em
        except Exception as exc:
            _mark_em_cooldown()
            errors.append(f"东方财富快照异常: {type(exc).__name__}")
        finally:
            if ak_cfg is not None and old_timeout is not None:
                ak_cfg.timeout = old_timeout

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
# Online 30-Major-Industry Classification Mapping (TTL 24h, pure memory cache)
# ---------------------------------------------------------------------------

def _fetch_industry_mapping_em(max_workers: int = 8, max_seconds: float = 6.0) -> tuple[pd.DataFrame, int]:
    """Primary: fetch Eastmoney industry boards & constituents concurrently with hard cloud deadline."""
    deadline = time.monotonic() + float(max_seconds)
    boards_df = _run_with_bounded_timeout(ak.stock_board_industry_name_em, timeout_sec=3.0)
    if boards_df is None or boards_df.empty:
        return pd.DataFrame(), 0

    name_col = "板块名称" if "板块名称" in boards_df.columns else boards_df.columns[1]
    code_col = "板块代码" if "板块代码" in boards_df.columns else name_col
    board_items: list[tuple[str, str]] = [
        (str(b_code).strip(), str(b_name).strip())
        for b_code, b_name in zip(boards_df[code_col], boards_df[name_col])
        if str(b_name).strip()
    ]
    if not board_items:
        return pd.DataFrame(), 0

    def _fetch_one_em_board(b_code: str, b_name: str) -> list[dict[str, str]]:
        if time.monotonic() >= deadline:
            return []
        try:
            cons = ak.stock_board_industry_cons_em(symbol=b_code)
            if cons is None or cons.empty or "代码" not in cons.columns:
                return []
            major = map_sub_industry_to_major(b_name)
            codes = _normalize_code_series(cons["代码"])
            return [
                {"代码": c, "大类行业": major, "细分行业": b_name}
                for c in codes.tolist()
                if re.fullmatch(r"\d{6}", c)
            ]
        except Exception:
            return []

    records: list[dict[str, str]] = []
    ok_boards = 0
    executor = ThreadPoolExecutor(max_workers=max_workers)
    try:
        futures = [executor.submit(_fetch_one_em_board, c, n) for c, n in board_items]
        remaining = max(0.5, deadline - time.monotonic())
        try:
            for fut in as_completed(futures, timeout=remaining):
                rows = fut.result()
                if rows:
                    ok_boards += 1
                    records.extend(rows)
                if time.monotonic() >= deadline:
                    break
        except FutureTimeout:
            pass
        finally:
            for fut in futures:
                fut.cancel()
    finally:
        executor.shutdown(wait=False)

    if not records:
        return pd.DataFrame(), 0
    df = pd.DataFrame(records).drop_duplicates(subset=["代码"], keep="first").reset_index(drop=True)
    return df, ok_boards


def _fetch_industry_mapping_sw_concurrent(max_workers: int = 10) -> tuple[pd.DataFrame, int]:
    """High-availability online fallback: fetch all 31 Shenwan L1 + Semiconductor L2 boards via pooled HTTP (~1.0s)."""
    url = "https://proxy.finance.qq.com/cgi/cgi-bin/rank/hs/getBoardRankList"
    page_size = 200

    # Ordered board catalog; index preserves priority so 801081 半导体 takes precedence over 801080 电子
    catalog = list(_SHENWAN_BOARD_CATALOG)
    session = create_fast_http_session(pool_size=max(12, max_workers + 2))

    def _fetch_one_sw_board(priority_idx: int, sw_code: str, sw_name: str) -> tuple[int, str, list[str]]:
        board_code = f"pt01{sw_code}"
        base_params = {
            "_appver": "11.17.0",
            "board_code": board_code,
            "sort_type": "price",
            "direct": "down",
            "count": str(page_size),
        }
        try:
            r0 = session.get(url, params={**base_params, "offset": "0"}, timeout=4.0)
            j0 = r0.json()
            data0 = j0.get("data") or {}
            total = int(data0.get("total", 0))
            items = list(data0.get("rank_list") or [])
            total_pages = math.ceil(total / page_size)
            for page_idx in range(1, total_pages):
                rp = session.get(
                    url,
                    params={**base_params, "offset": str(page_idx * page_size)},
                    timeout=4.0,
                )
                items.extend(((rp.json().get("data") or {}).get("rank_list")) or [])
            codes: list[str] = []
            for row in items:
                raw_c = str(row.get("code", "")).strip().upper()
                c6 = re.sub(r"^(SH|SZ|BJ)", "", raw_c)
                if re.fullmatch(r"\d{6}", c6):
                    codes.append(c6)
            return priority_idx, sw_name, codes
        except Exception:
            return priority_idx, sw_name, []

    fetched_batches: list[tuple[int, str, list[str]]] = []
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(_fetch_one_sw_board, idx, sw_code, sw_name)
                for idx, (sw_code, sw_name) in enumerate(catalog)
            ]
            for fut in as_completed(futures):
                fetched_batches.append(fut.result())
    finally:
        session.close()

    # Sort strictly by priority_idx so 801081 (半导体 -> 半导体与通信) applies before 801080 (电子)
    fetched_batches.sort(key=lambda item: item[0])

    records: list[dict[str, str]] = []
    ok_boards = 0
    for _, sw_name, codes in fetched_batches:
        if not codes:
            continue
        ok_boards += 1
        major = map_sub_industry_to_major(sw_name)
        for c6 in codes:
            records.append({"代码": c6, "大类行业": major, "细分行业": sw_name})

    if not records:
        return pd.DataFrame(), 0
    df = pd.DataFrame(records).drop_duplicates(subset=["代码"], keep="first").reset_index(drop=True)
    return df, ok_boards


@st.cache_data(ttl=86400, show_spinner=False)
def get_industry_mapping() -> pd.DataFrame:
    """Fetch online A-share -> 30-major-industry mapping table (24-hour memory cache).

    - Primary: pooled Keep-Alive Shenwan 31 Level-1 + Semiconductor Level-2 concurrent
      constituent loader (~0.8-1.5s for 5,220+ stocks, immune to Eastmoney 86-board rate-limits
      on cloud containers).
    - Online fallback: AkShare Eastmoney `stock_board_industry_name_em` +
      `stock_board_industry_cons_em` via `ThreadPoolExecutor(max_workers=8)` with 6s deadline.
    - Guarantees strictly one primary major industry (within `STANDARD_INDUSTRIES_30`) per stock.
      Unmatched or newly listed stocks are left-joined into `"综合"` when merged with
      `get_market_snapshot()`.

    Returns DataFrame with columns: 代码, 大类行业, 细分行业.
    """
    errors: list[str] = []

    # 1) Primary fast & cloud-safe: Shenwan 31 L1 + Semiconductor L2 pooled concurrent fetch (~1.0s)
    try:
        sw_df, sw_boards = _fetch_industry_mapping_sw_concurrent(max_workers=8)
        if len(sw_df) >= 2000:
            sw_df.attrs["source"] = f"AkShare · 申万行业体系 ({sw_boards} 个板块合并至 30 大类)"
            sw_df.attrs["board_count"] = sw_boards
            sw_df.attrs["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            return sw_df
        errors.append(f"申万行业成分覆盖不足 ({len(sw_df)} 只)")
    except Exception as exc:
        errors.append(f"申万在线行业接口异常: {type(exc).__name__}")

    # 2) Online fallback: Eastmoney AkShare industry boards (with hard 6s deadline)
    if (
        hasattr(ak, "stock_board_industry_name_em")
        and hasattr(ak, "stock_board_industry_cons_em")
        and _is_em_available()
    ):
        ak_cfg = None
        old_timeout = None
        try:
            from akshare.utils.context import config as ak_cfg  # type: ignore

            old_timeout = ak_cfg.timeout
            ak_cfg.timeout = 2.5
        except Exception:
            ak_cfg = None
        try:
            em_df, em_boards = _fetch_industry_mapping_em(max_workers=8, max_seconds=6.0)
            if len(em_df) >= 2000:
                em_df.attrs["source"] = f"AkShare · 东方财富行业板块 ({em_boards} 个细分合并至 30 大类)"
                em_df.attrs["board_count"] = em_boards
                em_df.attrs["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                return em_df
            errors.append(f"东方财富行业成分覆盖不足 ({len(em_df)} 只)")
        except Exception as exc:
            _mark_em_cooldown()
            errors.append(f"东方财富行业接口异常: {type(exc).__name__}")
        finally:
            if ak_cfg is not None and old_timeout is not None:
                ak_cfg.timeout = old_timeout

    # 3) Ultimate safe empty frame (Left Join in sector_engine will place all stocks cleanly into 综合)
    empty_df = pd.DataFrame(columns=["代码", "大类行业", "细分行业"])
    empty_df.attrs["source"] = "在线行业映射降级（全部归入综合）"
    empty_df.attrs["board_count"] = 0
    empty_df.attrs["error"] = "；".join(errors)
    empty_df.attrs["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return empty_df


def attach_industry_to_snapshot(
    snapshot_df: pd.DataFrame,
    industry_map_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Left-join full A-share snapshot with 30-industry mapping ensuring 100% single-sector coverage.

    Guarantees:
    - Exact 1-to-1 preservation of all stocks in `snapshot_df` (no duplicates, no drops).
    - Every unmatched, newly listed, or BSE stock automatically falls back to `"综合"`.
    - Sum of constituent counts across the 30 major industries strictly equals `len(snapshot_df)`.
    """
    if snapshot_df is None or snapshot_df.empty:
        out = pd.DataFrame(columns=[*SNAPSHOT_COLUMNS, "搜索标签", "大类行业", "细分行业"])
        out.attrs["matched_count"] = 0
        out.attrs["fallback_count"] = 0
        return out

    base = snapshot_df.drop_duplicates(subset=["代码"], keep="first").copy()
    map_df = industry_map_df if industry_map_df is not None else get_industry_mapping()

    if map_df is not None and not map_df.empty and {"代码", "大类行业"}.issubset(map_df.columns):
        clean_map = map_df[["代码", "大类行业", *( ["细分行业"] if "细分行业" in map_df.columns else [] )]].copy()
        clean_map["代码"] = _normalize_code_series(clean_map["代码"])
        clean_map = clean_map.drop_duplicates(subset=["代码"], keep="first")
        if "细分行业" not in clean_map.columns:
            clean_map["细分行业"] = clean_map["大类行业"]
        merged = base.merge(clean_map, on="代码", how="left")
    else:
        merged = base.copy()
        merged["大类行业"] = pd.NA
        merged["细分行业"] = pd.NA

    matched_mask = merged["大类行业"].notna() & merged["大类行业"].isin(_STANDARD_INDUSTRY_SET)
    matched_count = int(matched_mask.sum())
    fallback_count = int(len(merged) - matched_count)

    merged["大类行业"] = merged["大类行业"].where(matched_mask, "综合").astype(str)
    merged["细分行业"] = merged["细分行业"].where(matched_mask, "综合/未分类新股").astype(str)

    merged.attrs.update(snapshot_df.attrs)
    merged.attrs["industry_source"] = (
        map_df.attrs.get("source", "AkShare 行业映射") if map_df is not None else "综合兜底"
    )
    merged.attrs["matched_count"] = matched_count
    merged.attrs["fallback_count"] = fallback_count
    return merged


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
